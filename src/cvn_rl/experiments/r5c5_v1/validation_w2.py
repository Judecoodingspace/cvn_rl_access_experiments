"""Actual pilot checkpoint and shared occupancy calls; not scientific preflight."""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np

from . import protocol
from .physics_stream import StreamingPhysics, physical_entry
from .predictors import FrozenDQI, FrozenOccupancy, parameter_hash
from .training import load_dataset


def check(value, *, data_roots=None):
    entry, root = value["entry"], protocol.output_root(value["entry"])
    if entry["execution_scope"] != "pilot":
        raise ValueError("W2 validation requires isolated pilot root")
    index = protocol.read_json(root / "models/pilot/model_index.json")
    if index.get("protocol_hash") != value["protocol_hash"]:
        raise ValueError("W2 model index belongs to a different protocol")
    if set(index["models"]) != {f"{branch}_M{m:02}" for branch in entry["input_branches"] for m in protocol.MODEL_CHANNELS}:
        raise ValueError("W2 requires all twelve matched pilot checkpoints")
    rows = []
    for branch in entry["input_branches"]:
        source = Path((data_roots or {}).get(branch, root))
        if not source.is_absolute():
            source = protocol.ROOT / source
        for m in protocol.MODEL_CHANNELS:
            mid = f"{branch}_M{m:02}"
            item = index["models"][mid]
            attempt = (root / item["attempt"]).resolve()
            if not attempt.is_relative_to(root.resolve()):
                raise ValueError("W2 model path escaped root")
            if protocol.file_hash(attempt / "model_meta.json") != item["meta_sha256"]:
                raise ValueError("W2 model index metadata mismatch")
            base, manifest, pre, prepared_hash = load_dataset(source, entry, m, branch)
            kwargs = dict(input_branch=branch, allow_pilot=True)
            predictor = FrozenDQI(attempt, entry, m, manifest["data_spec_hash"], pre["hash"],
                                  device=value["devices"]["server"], **kwargs)
            meta = predictor.meta
            if meta["prepared_manifest_sha256"] != prepared_hash:
                raise ValueError("W2 checkpoint data manifest mismatch")
            with (attempt / "training_log.csv").open(newline="") as handle:
                log = list(csv.DictReader(handle))
            chosen = min(log, key=lambda r: float(r["val_mse"]))
            if meta["best_epoch"] != int(chosen["epoch"]) or meta["optimizer_updates"] < 1:
                raise ValueError("W2 model selection/update ledger failed")
            if meta["initial_parameter_hash"] == meta["parameter_hash"]:
                raise ValueError("W2 weights did not change through training")
            record = next(r for r in manifest["entries"] if r["split"] == "test")
            features = np.load(base / record["features"], mmap_mode="r", allow_pickle=False)
            anchors = np.load(base / record["anchors"], allow_pickle=False)
            try:
                anchor = int(anchors[0])
                window = np.array(features[anchor - 199:anchor + 1], dtype=np.float32, copy=True)
            finally:
                features._mmap.close()
            before = parameter_hash(predictor.model)
            result = predictor.predict(window, forecast_origin_slot=anchor + 1, source_upper_slot=anchor)
            cpu = FrozenDQI(attempt, entry, m, manifest["data_spec_hash"], pre["hash"], device="cpu", **kwargs)
            other = cpu.predict(window, forecast_origin_slot=anchor + 1, source_upper_slot=anchor)
            np.testing.assert_allclose(result, other, rtol=1e-4, atol=1e-5)
            if parameter_hash(predictor.model) != before:
                raise ValueError("W2 online inference changed weights")
            if not all(np.isfinite(metric["mse"]) for metric in meta["metrics"].values()):
                raise ValueError("W2 nonfinite held-out error")
            rows.append({"model_id": mid, "channels": m, "input_branch": branch,
                         "input_dim": 4 * m, "output_dim": m, "epochs": meta["epochs_run"],
                         "best_epoch": meta["best_epoch"], "optimizer_updates": meta["optimizer_updates"],
                         "parameter_count": meta["parameter_count"], "val_mse": meta["metrics"]["val"]["mse"],
                         "test_mse": meta["metrics"]["test"]["mse"], "test_mae": meta["metrics"]["test"]["mae"],
                         "weights_sha256": meta["weights_sha256"], "cpu_server_max_abs_diff": float(np.max(abs(result - other))),
                         "input_semantics_hash": pre["history_semantics_hash"], "stage": "pilot", "research_evidence": False})
            del cpu, predictor
    occupancy = FrozenOccupancy(entry, device=value["devices"]["server"])
    occupancy_rows = []
    for m in protocol.MODEL_CHANNELS:
        stream = StreamingPhysics(physical_entry(entry, m), 3001, 512, 15, "test", 1, 256)
        idle = np.concatenate([~chunk.arrays["occupancy"] for chunk in stream], axis=0).astype(np.float32)
        probabilities, truth = [], []
        for origin in range(50, 512, 10):
            probabilities.append(occupancy.predict(idle[origin - 50:origin], forecast_origin_slot=origin,
                                                   source_upper_slot=origin - 1))
            truth.append(idle[origin])
        p, y = np.stack(probabilities), np.stack(truth)
        occupancy_rows.append({"channels": m, "online_batch": m, "windows": len(p), "cells": p.size,
                               "brier": float(np.mean((p - y) ** 2)),
                               "accuracy": float(np.mean((p >= .5) == (y >= .5))),
                               "model_training_domain": "periodic_with_jitter", "evaluation_domain": "fixed_markov",
                               "stage": "pilot", "research_evidence": False})
    protocol.write_csv(root / "w2_dqi_checks.csv", rows, root)
    protocol.write_csv(root / "w2_occupancy_checks.csv", occupancy_rows, root)
    report = {"level": "W2_only", "w2_checks_passed": True, "preflight_passed": False,
              "research_evidence": False, "protocol_hash": value["protocol_hash"], "pilot_models": len(rows),
              "dqi": rows, "occupancy": occupancy_rows,
              "limitations": ["two pilot epochs do not establish converged quality",
                  "occupancy is evaluated out of its original periodic training domain",
                  "nominal acquisition transport unspecified; no real deployment timing claim",
                  "event workers/MAC/learner/profiling/preflight remain unimplemented"]}
    protocol.write_json(root / "w2_validation.json", report, root)
    return report
