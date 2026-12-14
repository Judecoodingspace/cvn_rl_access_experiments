"""Shared H1 Attention-LSTM trained on both declared Markov regimes."""
from __future__ import annotations

from pathlib import Path
import time
import numpy as np

from cvn_rl.simulation.traffic import generate_occupancy
from . import protocol
from .data import _inside
from .predictors import FrozenOccupancy, checked_device, parameter_hash


def idle_trace(entry, regime, seed, slots, channels):
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(12)[9])
    traffic = dict(entry["regimes"][regime], family="fixed_markov")
    return (~generate_occupancy(slots, channels, traffic, rng)).astype(np.float32)


def architecture(recipe):
    from cvn_rl.predictors.attention_lstm import AttentionLSTMIdlePredictor
    return AttentionLSTMIdlePredictor(input_size=1, output_size=1,
        **{k: recipe[k] for k in ("hidden_size", "attention_size", "num_layers", "dropout")})


def data_identity(entry, stage):
    return {"kind": "r5c5_markov_occupancy_data_v1", "stage": stage,
        "recipe": entry["occupancy_training"], "regimes": entry["regimes"],
        "input_source": "bs_true_idle_history", "target": "idle_at_origin", "cutoff": "origin_minus_one",
        "generator_hashes": {rel: protocol.file_hash(protocol.ROOT / rel) for rel in (
            "src/cvn_rl/simulation/traffic.py", "src/cvn_rl/experiments/r5c5_v1/matched_occupancy.py")}}


class Windows:
    def __init__(self, traces, stride):
        self.traces = traces
        self.items = [(i, origin, ch) for i, trace in enumerate(traces)
                      for origin in range(50, len(trace) - 1, stride) for ch in range(trace.shape[1])]
        if not self.items:
            raise ValueError("empty occupancy split")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, item):
        import torch
        i, origin, ch = self.items[item]
        return torch.from_numpy(self.traces[i][origin - 50:origin, ch:ch + 1].copy()), torch.tensor([self.traces[i][origin, ch]])


def metrics(model, loader, device):
    import torch
    model.eval()
    n = 0
    squared = correct = 0.
    with torch.inference_mode():
        for x, y in loader:
            p, y = model(x.to(device)), y.to(device)
            if not torch.isfinite(p).all():
                raise ValueError("nonfinite occupancy output")
            squared += float(((p - y) ** 2).sum().item())
            correct += int(((p >= .5) == (y >= .5)).sum().item())
            n += y.numel()
    return {"brier": squared / n, "accuracy": correct / n, "cells": n}


class MatchedOccupancy(FrozenOccupancy):
    def __init__(self, directory, entry, *, device="cpu", allow_pilot=False):
        import torch
        folder = Path(directory)
        meta = protocol.read_json(folder / "model_meta.json")
        if meta.get("identity_hash") != protocol.digest({k: v for k, v in meta.items() if k != "identity_hash"}):
            raise ValueError("matched occupancy metadata identity mismatch")
        for key, expected in {"kind": "r5c5_matched_markov_h1_v1", "recipe": entry["occupancy_training"],
                              "regimes": entry["regimes"], "input_source": "bs_true_idle_history",
                              "history_slots": 50, "horizon_slots": 1}.items():
            if meta.get(key) != expected:
                raise ValueError(f"matched occupancy compatibility: {key}")
        if meta.get("stage") not in {"pilot", "formal"} or meta.get("research_evidence") != (meta["stage"] == "formal"):
            raise ValueError("invalid matched occupancy evidence/stage")
        if meta["stage"] == "pilot" and not allow_pilot:
            raise ValueError("pilot occupancy cannot be used as formal model")
        if protocol.file_hash(folder / "model.pt") != meta["weights_sha256"]:
            raise ValueError("matched occupancy weights hash mismatch")
        self.device = checked_device(device)
        self.model = architecture(entry["occupancy_training"]).to(self.device)
        self.model.load_state_dict(torch.load(folder / "model.pt", map_location=self.device, weights_only=True), strict=True)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        if parameter_hash(self.model) != meta["parameter_hash"]:
            raise ValueError("matched occupancy parameter hash mismatch")
        self.meta = meta


def train(value, *, stage="pilot", resume=False):
    if stage != "pilot":
        raise ValueError("formal occupancy training disabled until scientific preflight/design freeze")
    entry = value["entry"]
    if entry["execution_scope"] != "pilot":
        raise ValueError("occupancy pilot requires isolated pilot root")
    import torch
    from torch.utils.data import DataLoader
    root = protocol.output_root(entry)
    recipe = entry["occupancy_training"]
    identity = data_identity(entry, stage)
    task = {"protocol_hash": value["protocol_hash"], "data_spec_hash": protocol.digest(identity),
            "device": value["devices"]["training"], "epochs": recipe["pilot_epochs"]}
    task_hash = protocol.digest(task)
    parent = root / "models/pilot/occupancy_markov"
    marker = parent / "completed.json"
    if marker.exists():
        record = protocol.read_json(marker)
        if not resume or record["task_hash"] != task_hash:
            raise ValueError("occupancy identity mismatch or --resume required")
        folder = _inside(parent / record["attempt"], root)
        manifest = protocol.read_json(folder / "training_manifest.json")
        if protocol.file_hash(folder / "training_manifest.json") != record["manifest_sha256"]:
            raise ValueError("occupancy completion manifest changed")
        from .data import _validate_manifest
        _validate_manifest(folder, manifest)
        MatchedOccupancy(folder, entry, device=value["devices"]["server"], allow_pilot=True)
        return {"root": str(folder), "resumed": True, "stage": stage, "research_evidence": False}
    number = 1
    while (parent / f"attempt_{number:04}").exists():
        number += 1
    folder = _inside(parent / f"attempt_{number:04}", root)
    folder.mkdir(parents=True)
    protocol.write_json(folder / "task.json", dict(task_hash=task_hash, spec=task, status="running"), root)
    device = checked_device(value["devices"]["training"])
    torch.set_num_threads(entry["execution"]["cpu_threads"]["training"])
    torch.manual_seed(recipe["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(recipe["seed"])
    torch.backends.cudnn.benchmark = False
    traces = {split: [] for split in recipe["split_seeds"]}
    data_records = []
    for split, seeds in recipe["split_seeds"].items():
        for regime in recipe["regimes"]:
            for seed in seeds[:recipe["pilot_seed_counts"][split]]:
                trace = idle_trace(entry, regime, seed, recipe["pilot_slots"] + 1, recipe["training_channels"])
                path = folder / "data" / f"{regime}_{split}_{seed}.npy"
                path.parent.mkdir(exist_ok=True)
                np.save(path, trace, allow_pickle=False)
                data_records.append({"regime": regime, "split": split, "seed": seed,
                    "file": path.relative_to(folder).as_posix(), "sha256": protocol.file_hash(path)})
                traces[split].append(trace)
    generator = torch.Generator().manual_seed(recipe["seed"])
    loaders = {split: DataLoader(Windows(group, recipe["stride"]), batch_size=recipe["batch_size"],
        shuffle=split == "train", num_workers=0, generator=generator if split == "train" else None)
        for split, group in traces.items()}
    model = architecture(recipe).to(device)
    initial = parameter_hash(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=recipe["learning_rate"], weight_decay=recipe["weight_decay"])
    best, best_state, best_epoch, stale, updates, history = float("inf"), None, 0, 0, 0, []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    try:
        for epoch in range(1, recipe["pilot_epochs"] + 1):
            model.train()
            loss_total = 0.
            cells = 0
            for x, y in loaders["train"]:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.binary_cross_entropy(model(x), y)
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite occupancy loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), recipe["gradient_clip"])
                if not torch.isfinite(norm):
                    raise ValueError("nonfinite occupancy gradient")
                optimizer.step()
                updates += 1
                loss_total += float(loss.item()) * y.numel()
                cells += y.numel()
            val = metrics(model, loaders["val"], device)
            history.append({"epoch": epoch, "train_bce": loss_total / cells, "val_brier": val["brier"], "updates": updates})
            protocol.write_csv(folder / "training_log.csv", history, root)
            print(f"Matched occupancy pilot epoch={epoch}/{recipe['pilot_epochs']} val_brier={val['brier']:.6f}", flush=True)
            if val["brier"] < best:
                best, best_epoch, stale = val["brier"], epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
            if stale >= recipe["patience"]:
                break
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall = time.perf_counter() - started
        if best_state is None:
            raise ValueError("no finite occupancy validation checkpoint")
        model.load_state_dict(best_state, strict=True)
        final_metrics = {split: metrics(model, loader, device) for split, loader in loaders.items()}
        per_regime = {regime: metrics(model, DataLoader(Windows([idle_trace(entry, regime, seed,
            recipe["pilot_slots"] + 1, recipe["training_channels"]) for seed in recipe["split_seeds"]["test"][:recipe["pilot_seed_counts"]["test"]]],
            recipe["stride"]), batch_size=recipe["batch_size"], num_workers=0), device) for regime in recipe["regimes"]}
        torch.save(best_state, folder / "model.partial.pt")
        (folder / "model.partial.pt").replace(folder / "model.pt")
        meta = {"kind": "r5c5_matched_markov_h1_v1", "stage": stage, "research_evidence": False,
            "recipe": recipe, "regimes": entry["regimes"], "history_slots": 50, "horizon_slots": 1,
            "input_source": "bs_true_idle_history", "data_spec_hash": task["data_spec_hash"], "data_identity": identity,
            "data": data_records, "task_hash": task_hash, "protocol_hash": value["protocol_hash"],
            "weights_sha256": protocol.file_hash(folder / "model.pt"), "parameter_hash": parameter_hash(model),
            "initial_parameter_hash": initial, "parameter_count": sum(p.numel() for p in model.parameters()),
            "epochs_run": len(history), "best_epoch": best_epoch, "optimizer_updates": updates,
            "metrics": final_metrics, "test_per_regime": per_regime, "train_loop_wall_seconds": wall,
            "training_clock_enters_simulated_e2e": False}
        meta["identity_hash"] = protocol.digest(meta)
        protocol.write_json(folder / "model_meta.json", meta, root)
        files = {p.relative_to(folder).as_posix(): protocol.file_hash(p) for p in folder.rglob("*")
                 if p.is_file() and p.name != "task.json"}
        protocol.write_json(folder / "training_manifest.json", {"files": files, "task_hash": task_hash}, root)
        protocol.write_json(folder / "task.json", dict(task_hash=task_hash, spec=task, status="completed"), root)
        protocol.write_json(marker, {"task_hash": task_hash, "attempt": folder.name,
            "manifest_sha256": protocol.file_hash(folder / "training_manifest.json")}, root)
        return {"root": str(folder), "stage": stage, "research_evidence": False, "metrics": final_metrics}
    except Exception as error:
        protocol.write_json(folder / "task.json", dict(task_hash=task_hash, status="failed", error=str(error)), root)
        raise
