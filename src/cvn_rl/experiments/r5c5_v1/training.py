"""Memory-bounded real pilot training; formal tasks remain gated until W7."""
from __future__ import annotations

from pathlib import Path
import random
import time
import numpy as np

from . import data, protocol
from .history import history_semantics
from .predictors import architecture, checked_device, parameter_hash, validate_preprocessing


def load_dataset(source_root, entry, channels, input_branch="stress"):
    """Read-only import: require full data recipe, code and file hashes to match."""
    source = Path(source_root).resolve()
    data._inside(source, source)
    base = source / "data/pilot" / input_branch / f"M{channels:02}"
    legacy = False
    if input_branch == "stress" and not (base / "prepared_manifest.json").exists():
        base = source / "data/pilot" / f"M{channels:02}"
        legacy = True
    marker = base / "prepared_manifest.json"
    manifest = protocol.read_json(marker)
    identity = (data.compatible_legacy_identity(entry, "pilot", channels) if legacy
                else data._identity(entry, "pilot", channels, input_branch))
    if (manifest.get("identity") != identity or manifest.get("data_spec_hash") != protocol.digest(identity)
            or manifest.get("stage") != "pilot" or manifest.get("research_evidence") is not False):
        raise ValueError("dataset identity/semantics mismatch; legacy data cannot be relabeled")
    data._validate_manifest(base, manifest)
    pre = protocol.read_json(base / "preprocessing.json")
    validate_preprocessing(pre, channels, input_branch)
    if manifest["preprocessing_hash"] != pre["hash"]:
        raise ValueError("dataset preprocessing identity mismatch")
    return base, manifest, pre, protocol.file_hash(marker)


class Windows:
    """Lazily copy one history window; do not materialize all overlapping inputs."""
    def __init__(self, base, manifest, pre, split, channels, input_branch="stress"):
        self.mean, self.std = validate_preprocessing(pre, channels, input_branch)
        self.reference, self.channels = pre["r_ref_mbps"], channels
        self.arrays, self.items = [], []
        try:
            for row in manifest["entries"]:
                if row["split"] != split:
                    continue
                paths = [data._inside(base / row[key], base) for key in ("features", "anchors", "labels")]
                f, anchors, labels = [np.load(path, mmap_mode="r", allow_pickle=False) for path in paths]
                self.arrays.append((f, anchors, labels))
                if (f.ndim != 3 or f.shape[1:] != (channels, 4) or anchors.ndim != 1
                        or anchors.dtype != np.int64 or labels.shape != (len(anchors), channels)
                        or np.any(anchors < 199) or np.any(anchors >= len(f))
                        or np.any(np.diff(anchors) <= 0) or len(anchors) != row["samples"]):
                    raise ValueError("invalid causal dataset shapes/anchors")
                ordinal = len(self.arrays) - 1
                self.items.extend((ordinal, j) for j in range(len(anchors)))
            if not self.items:
                raise ValueError(f"empty {split} predictor split")
        except Exception:
            self.close()
            raise

    def __len__(self):
        return len(self.items)

    def __getitem__(self, item):
        import torch
        ordinal, j = self.items[item]
        f, anchors, labels = self.arrays[ordinal]
        anchor = int(anchors[j])
        x = np.array(f[anchor - 199:anchor + 1], dtype=np.float32).reshape(200, 4 * self.channels)
        y = np.array(labels[j], dtype=np.float32)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("nonfinite predictor sample")
        return torch.from_numpy((x - self.mean) / self.std), torch.from_numpy(np.clip(y / self.reference, 0., 1.))

    def close(self):
        for group in self.arrays:
            for array in group:
                data._close(array)
        self.arrays.clear()


def evaluate(model, loader, device):
    import torch
    model.eval()
    squared = absolute = listnet = 0.
    cells = examples = 0
    with torch.inference_mode():
        for x, y in loader:
            p, y = model(x.to(device)), y.to(device)
            if not torch.isfinite(p).all():
                raise ValueError("nonfinite predictor output")
            squared += float(((p - y) ** 2).sum().item())
            absolute += float((p - y).abs().sum().item())
            listnet += float(-(torch.softmax(y, dim=1) * torch.log_softmax(p, dim=1)).sum().item())
            cells += y.numel()
            examples += len(y)
    return {"mse": squared / cells, "mae": absolute / cells,
            "listnet_cross_entropy_temperature_1": listnet / examples,
            "samples": examples, "cells": cells}


def _train_one(value, channels, source_root, resume, input_branch="stress"):
    import torch
    from torch.utils.data import DataLoader
    entry, root = value["entry"], protocol.output_root(value["entry"])
    base, manifest, pre, prepared_hash = load_dataset(source_root, entry, channels, input_branch)
    recipe = entry["predictor_recipe"]
    task_spec = {"kind": "r5c5_pilot_predictor_training_v1", "protocol_hash": value["protocol_hash"],
                 "data_spec_hash": manifest["data_spec_hash"], "prepared_manifest_sha256": prepared_hash,
                 "preprocessing_hash": pre["hash"], "channels": channels, "input_branch": input_branch,
                 "recipe": recipe, "epochs": entry["pilot_budget"]["epochs"], "device": value["devices"]["training"]}
    task_hash = protocol.digest(task_spec)
    output = root / "models/pilot" / input_branch / f"M{channels:02}"
    completed = output / "completed.json"
    if completed.exists():
        old = protocol.read_json(completed)
        if not resume or old.get("task_hash") != task_hash:
            raise ValueError("completed model identity differs or explicit --resume required")
        attempt = data._inside(output / old["attempt"], output)
        record = protocol.read_json(attempt / "training_manifest.json")
        if protocol.file_hash(attempt / "training_manifest.json") != old["manifest_sha256"]:
            raise ValueError("completed training manifest changed")
        data._validate_manifest(attempt, record)
        from .predictors import FrozenDQI
        FrozenDQI(attempt, entry, channels, manifest["data_spec_hash"], pre["hash"],
                  input_branch=input_branch, device=value["devices"]["server"], allow_pilot=True)
        return {"attempt": attempt.relative_to(root).as_posix(), "task_hash": task_hash,
                "meta_sha256": protocol.file_hash(attempt / "model_meta.json"), "resumed": True}
    number = 1
    while (output / f"attempt_{number:04}").exists():
        number += 1
    attempt = data._inside(output / f"attempt_{number:04}", root)
    device = checked_device(value["devices"]["training"])
    torch.set_num_threads(entry["execution"]["cpu_threads"]["training"])
    random.seed(recipe["seed"])
    np.random.seed(recipe["seed"])
    torch.manual_seed(recipe["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(recipe["seed"])
    torch.backends.cudnn.benchmark = False
    attempt.mkdir(parents=True)
    protocol.write_json(attempt / "task.json", {"task_hash": task_hash, "spec": task_spec,
        "status": "running", "restart": "new_attempt_from_initial_seed_not_epoch_resume"}, root)
    datasets = {}
    try:
        for split in ("train", "val", "test"):
            datasets[split] = Windows(base, manifest, pre, split, channels, input_branch)
        generator = torch.Generator().manual_seed(recipe["seed"])
        loaders = {split: DataLoader(dataset, batch_size=recipe["batch_size"],
                   shuffle=split == "train", num_workers=0, generator=generator if split == "train" else None)
                   for split, dataset in datasets.items()}
        model = architecture(channels, recipe).to(device)
        initial = parameter_hash(model)
        optimizer = torch.optim.Adam(model.parameters(), lr=recipe["learning_rate"], weight_decay=recipe["weight_decay"])
        history, best_state, best, best_epoch, stale, updates = [], None, float("inf"), 0, 0, 0
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        for epoch in range(1, task_spec["epochs"] + 1):
            model.train()
            total = 0.
            cells = 0
            for x, y in loaders["train"]:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.mse_loss(model(x), y)
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite training loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), recipe["gradient_clip"])
                if not torch.isfinite(norm):
                    raise ValueError("nonfinite training gradient")
                optimizer.step()
                updates += 1
                total += float(loss.item()) * y.numel()
                cells += y.numel()
            validation = evaluate(model, loaders["val"], device)
            row = {"epoch": epoch, "train_mse": total / cells, "val_mse": validation["mse"],
                   "val_mae": validation["mae"], "optimizer_updates": updates}
            history.append(row)
            protocol.write_csv(attempt / "training_log.csv", history, root)
            print(f"W2 pilot M{channels:02} epoch={epoch}/{task_spec['epochs']} train_mse={row['train_mse']:.6f} val_mse={row['val_mse']:.6f}", flush=True)
            if validation["mse"] < best:
                best, best_epoch, stale = validation["mse"], epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
            if stale >= recipe["patience"]:
                break
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        loop_wall = time.perf_counter() - started
        if best_state is None:
            raise ValueError("no finite validation checkpoint")
        model.load_state_dict(best_state, strict=True)
        model.eval()
        if parameter_hash(model) == initial:
            raise ValueError("pilot optimizer did not change parameters")
        eval_started = time.perf_counter()
        metrics = {split: evaluate(model, loaders[split], device) for split in loaders}
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        eval_wall = time.perf_counter() - eval_started
        torch.save(best_state, attempt / "model.partial.pt")
        (attempt / "model.partial.pt").replace(attempt / "model.pt")
        meta = {"kind": "r5c5_dqi_v1", "stage": "pilot", "research_evidence": False,
                "channels": channels, "input_dim": 4 * channels, "output_dim": channels,
                "history_steps": 200, "flatten_order": "channel_then_feature", "input_branch": input_branch,
                "history_semantics": history_semantics(input_branch),
                "target": entry["dqi_target"], "recipe": recipe, "data_spec_hash": manifest["data_spec_hash"],
                "preprocessing": pre, "preprocessing_hash": pre["hash"],
                "source_dataset": base.relative_to(protocol.ROOT).as_posix(),
                "prepared_manifest_sha256": prepared_hash, "task_hash": task_hash,
                "protocol_hash": value["protocol_hash"], "device": str(device),
                "weights_sha256": protocol.file_hash(attempt / "model.pt"),
                "parameter_hash": parameter_hash(model), "initial_parameter_hash": initial,
                "parameter_count": sum(p.numel() for p in model.parameters()), "optimizer_updates": updates,
                "epochs_run": len(history), "best_epoch": best_epoch, "model_selection": "validation_mse_only",
                "metrics": metrics, "train_loop_wall_seconds": loop_wall,
                "train_loop_includes_validation": True, "final_eval_wall_seconds": eval_wall,
                "training_clock_enters_simulated_e2e": False,
                "reproducibility": "seeded_not_cross_hardware_bitwise_claim"}
        meta["identity_hash"] = protocol.digest(meta)
        protocol.write_json(attempt / "model_meta.json", meta, root)
        files = {name: protocol.file_hash(attempt / name) for name in
                 ("model.pt", "model_meta.json", "training_log.csv")}
        protocol.write_json(attempt / "training_manifest.json", {"task_hash": task_hash, "files": files}, root)
        protocol.write_json(completed, {"task_hash": task_hash, "attempt": attempt.name,
            "manifest_sha256": protocol.file_hash(attempt / "training_manifest.json")}, root)
        protocol.write_json(attempt / "task.json", {"task_hash": task_hash, "status": "completed", "spec": task_spec}, root)
        return {"attempt": attempt.relative_to(root).as_posix(), "task_hash": task_hash,
                "meta_sha256": protocol.file_hash(attempt / "model_meta.json"), "resumed": False}
    except Exception as error:
        protocol.write_json(attempt / "task.json", {"task_hash": task_hash, "status": "failed",
            "spec": task_spec, "error": str(error)}, root)
        raise
    finally:
        for dataset in datasets.values():
            dataset.close()


def train_predictors(value, *, stage="pilot", channels=None, data_root=None, resume=False, input_branch="stress"):
    if stage != "pilot":
        raise ValueError("formal predictor training disabled until scientific preflight/design freeze")
    if value["entry"]["execution_scope"] != "pilot":
        raise ValueError("pilot predictor training requires isolated pilot root")
    history_semantics(input_branch)
    selected = protocol.MODEL_CHANNELS if channels is None else channels
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(protocol.MODEL_CHANNELS):
        raise ValueError("unknown/repeated channel sizes")
    root = protocol.output_root(value["entry"])
    source = root if data_root is None else Path(data_root)
    if not source.is_absolute():
        source = protocol.ROOT / source
    index_path = root / "models/pilot/model_index.json"
    index = protocol.read_json(index_path) if index_path.exists() else {
        "protocol_hash": value["protocol_hash"], "stage": "pilot", "research_evidence": False, "models": {}}
    if index["protocol_hash"] != value["protocol_hash"]:
        raise ValueError("model index identity mismatch")
    for m in selected:
        print(f"W2 pilot M{m:02} start; read-only dataset={source}", flush=True)
        result = _train_one(value, m, source, resume, input_branch)
        index["models"][f"{input_branch}_M{m:02}"] = result
        protocol.write_json(index_path, index, root)
    return {"stage": "pilot", "models": list(index["models"]), "preflight_passed": False,
            "research_evidence": False, "root": str(root)}
