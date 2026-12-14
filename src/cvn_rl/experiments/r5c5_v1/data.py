"""Memory-bounded prototype labels/features; formal preparation remains disabled."""
from __future__ import annotations

from collections import deque
from pathlib import Path
import time
import re

import numpy as np

from cvn_rl.simulation.dqi_labels import fit_reference_rate, latency_constrained_goodput
from . import protocol
from .history import FEATURES, history_semantics, IdealFeatureStream
from .physics_stream import C_LIGHT, StreamDigest, StreamingPhysics, physical_entry

DATA_DEPENDENCIES = (
    "src/cvn_rl/experiments/r5c5_v1/data.py",
    "src/cvn_rl/experiments/r5c5_v1/history.py",
    "src/cvn_rl/experiments/r5c5_v1/physics_stream.py",
    "src/cvn_rl/simulation/revision_physics.py",
    "src/cvn_rl/simulation/revision_physics_spec.py",
    "src/cvn_rl/simulation/dqi_labels.py",
    "src/cvn_rl/simulation/traffic.py",
)


def _inside(path: Path, root: Path) -> Path:
    path = path.resolve()
    if not root.resolve().is_relative_to(protocol.ROOT.resolve()) or not path.is_relative_to(root.resolve()):
        raise ValueError("dataset path escaped isolated workspace")
    relative = root.resolve().relative_to(protocol.ROOT.resolve()).parts
    pilot = len(relative) >= 2 and relative[0] == "tmp" and re.fullmatch(r"r5c5_preflight_v1(?:_[a-z0-9]+)*", relative[1])
    formal = len(relative) >= 3 and relative[:2] == ("results", "revision_round2") and re.fullmatch(r"r2_r05c05_scalability_v1(?:_[a-z0-9]+)*", relative[2])
    if not (pilot or formal):
        raise ValueError("dataset writes require an isolated R5-C5 namespace")
    return path


def _close(array):
    if isinstance(array, np.memmap):
        array.flush()
        array._mmap.close()


class StreamingLabels:
    """Consume true rate one completed slot at a time, retaining only H shared rows."""
    def __init__(self, anchors, target):
        self.anchors = np.array(anchors, dtype=np.int64, copy=True)
        if self.anchors.ndim != 1 or np.any(self.anchors < 0) or np.any(np.diff(self.anchors) <= 0):
            raise ValueError("ordered unique nonnegative anchors required")
        self.target = target
        self.horizon = target["horizon_slots"]
        self.future = deque(maxlen=self.horizon)
        self.index = self.output_index = 0

    def consume(self, rate_mbps, slot):
        if slot != self.index:
            raise ValueError("labels require consecutive true-rate slots")
        g = latency_constrained_goodput(rate_mbps, packet_size_bits=32000,
                                       delay_max_ms=self.target["delay_max_ms"],
                                       delay_beta_ms=self.target["delay_beta_ms"])
        shared = np.quantile(g, self.target["vehicle_quantile"], axis=0, method="linear")
        self.future.append(shared)
        self.index += 1
        if self.output_index >= len(self.anchors):
            return None
        anchor = int(self.anchors[self.output_index])
        if slot != anchor + self.horizon:
            return None
        if len(self.future) != self.horizon:
            raise ValueError("incomplete future label window")
        value = np.quantile(np.stack(self.future), self.target["time_quantile"], axis=0, method="linear")
        row = self.output_index
        self.output_index += 1
        return row, value.astype(np.float32)

    def finish(self):
        if self.output_index != len(self.anchors):
            raise ValueError("future tail did not complete all label anchors")


def write_trajectory(entry, channels, seed, split, slots, directory, root, chunk_slots=256, *, input_branch="stress"):
    """One new attempt; memory maps only aggregation/labels, never full physical truth."""
    directory = _inside(Path(directory), Path(root))
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("new trajectory attempt required; no overwrite of prior artifacts")
    directory.mkdir(parents=True, exist_ok=True)
    horizon = entry["dqi_target"]["horizon_slots"]
    anchors = np.arange(199, slots, entry["label_data"]["stride"], dtype=np.int64)
    if not len(anchors):
        raise ValueError("trajectory needs a complete 200ms input window")
    physical = physical_entry(entry, channels)
    vehicles = entry["dqi_target"]["label_vehicles"]
    stream = StreamingPhysics(physical, seed, slots, vehicles, split, horizon, chunk_slots)
    bandwidth = np.resize(np.asarray(entry["physics"]["bandwidth_mhz"]), channels)
    maximum_fd = entry["physics"]["reference_max_speed_kmh"] / 3.6 * entry["physics"]["carrier_hz"] / C_LIGHT
    inputs = IdealFeatureStream(vehicles, bandwidth, maximum_fd, input_branch=input_branch)
    labels = StreamingLabels(anchors, entry["dqi_target"])
    digest = StreamDigest(slots + horizon)
    features_path = directory / "features.partial.npy"
    labels_path = directory / "z_mbps.partial.npy"
    features = np.lib.format.open_memmap(features_path, mode="w+", dtype=np.float32, shape=(slots, channels, 4))
    z = np.lib.format.open_memmap(labels_path, mode="w+", dtype=np.float32, shape=(len(anchors), channels))
    audit = {"initial_missing_grid_rows": 0, "available_grid_rows": 0, "source_cutoff_violations": 0,
             "window_and_future_overlap": "history a-199..a; label a+1..a+100"}
    started = time.perf_counter()
    try:
        for chunk in stream:
            digest.update(chunk)
            for i in range(chunk.slots):
                slot = chunk.start_slot + i
                if slot < slots:
                    row = {name: chunk.arrays[name][i] for name in ("snr_db", "rss_dbm", "doppler_hz", "report_mask")}
                    point = inputs.step(row, slot)
                    features[slot] = point.aggregation.features
                    if np.any(point.aggregation.source_upper > slot):
                        raise AssertionError("input reads future truth")
                    if np.all(point.aggregation.source_upper < 0):
                        audit["initial_missing_grid_rows"] += 1
                    else:
                        audit["available_grid_rows"] += 1
                target = labels.consume(chunk.arrays["rate_mbps"][i], slot)
                if target is not None:
                    index, value = target
                    z[index] = value
            # The loop retains one chunk; no list of truth arrays is accumulated.
        labels.finish()
        physical_digest = digest.finalize()
    finally:
        _close(features)
        _close(z)
    features_path.replace(directory / "features.npy")
    labels_path.replace(directory / "z_mbps.npy")
    with (directory / "anchors.npy").open("wb") as handle:
        np.save(handle, anchors, allow_pickle=False)
    files = {name: protocol.file_hash(directory / name) for name in ("features.npy", "z_mbps.npy", "anchors.npy")}
    value = {"stage": "pilot", "research_evidence": False, "seed": seed, "split": split, "channels": channels,
             "vehicles": vehicles, "slots": slots, "future_slots": horizon, "samples": len(anchors),
             "features_shape": [slots, channels, 4], "chunk_slots": chunk_slots,
             "physical_spec_hash": stream.spec_hash, "physical_stream_digest": physical_digest,
             "input_branch": input_branch, "history_semantics": history_semantics(input_branch), "audit": audit, "files": files,
             "wall_seconds": time.perf_counter() - started}
    protocol.write_json(directory / "manifest.json", value, root)
    return value


def fit_preprocessing(entries: list[dict], dataset_root: Path, *, input_branch="stress") -> dict:
    train = [row for row in entries if row["split"] == "train"]
    if not train:
        raise ValueError("training trajectories required for preprocessing")
    dimensions = 4 * train[0]["channels"]
    total = np.zeros(dimensions, dtype=np.float64)
    total2 = np.zeros_like(total)
    count = 0
    for row in train:
        array = np.load(dataset_root / row["features"], mmap_mode="r", allow_pickle=False)
        try:
            for start in range(0, len(array), 256):
                values = np.asarray(array[start:start + 256]).reshape(-1, dimensions).astype(np.float64)
                total += values.sum(axis=0)
                total2 += (values * values).sum(axis=0)
                count += len(values)
        finally:
            _close(array)
    mean = total / count
    std = np.sqrt(np.maximum(total2 / count - mean * mean, 1e-8))
    label_maps = [np.load(dataset_root / row["labels"], mmap_mode="r", allow_pickle=False) for row in train]
    try:
        reference = fit_reference_rate(label_maps, quantile=.95)
    finally:
        for array in label_maps:
            _close(array)
    value = {"feature_names": list(FEATURES), "input_dim": dimensions, "mean": mean.tolist(),
             "std": std.tolist(), "variance_floor": 1e-8, "r_ref_mbps": reference,
             "train_rows": count, "fit_split": "train_only", "history_semantics_hash": protocol.digest(history_semantics(input_branch))}
    value["hash"] = protocol.digest(value)
    return value


def _identity(entry, stage, channels, input_branch="stress"):
    code = {rel: protocol.file_hash(protocol.ROOT / rel) for rel in DATA_DEPENDENCIES}
    return {"version": "r5c5_data_v2", "stage": stage, "channels": channels, "input_branch": input_branch,
            "physics": entry["physics"], "regimes": entry["regimes"], "sensing": entry["sensing"],
            "packets": entry["packets"], "dqi_target": entry["dqi_target"], "label_data": entry["label_data"],
            "pilot_budget": entry["pilot_budget"], "semantics": history_semantics(input_branch), "code_hashes": code}


def compatible_legacy_identity(entry, stage, channels):
    """Exactly the preserved W1 stress recipe, not arbitrary older code."""
    identity = _identity(entry, stage, channels, "stress")
    identity.pop("input_branch")
    identity["version"] = "r5c5_data_v1"
    identity["code_hashes"].update({
        "src/cvn_rl/experiments/r5c5_v1/data.py": "d82f80faedae75dc82eb01b9219e4ac81b718da7f92ea4761195ebd61c4635c6",
        "src/cvn_rl/experiments/r5c5_v1/history.py": "1920a02cb7b2e72f5723e40a9080b8438d13e445bf765fff5f41369e3999a097",
    })
    return identity


def _validate_manifest(base: Path, manifest: dict):
    for rel, expected in manifest["files"].items():
        path = _inside(base / rel, base)
        if not path.is_file() or protocol.file_hash(path) != expected:
            raise ValueError(f"prepared data hash mismatch: {rel}")


def prepare_data(value, stage="pilot", channels=None, resume=False, *, input_branch="stress"):
    if stage != "pilot":
        raise ValueError("formal data preparation disabled until scientific preflight/design freeze is implemented")
    entry = value["entry"]
    if entry["execution_scope"] != "pilot":
        raise ValueError("prototype data must use isolated pilot output root")
    selected = protocol.MODEL_CHANNELS if channels is None else channels
    if not selected or len(selected) != len(set(selected)) or not set(selected) <= set(protocol.MODEL_CHANNELS):
        raise ValueError("unknown or repeated model channel sizes")
    root = protocol.output_root(entry)
    budget = entry["pilot_budget"]
    history_semantics(input_branch)
    output = root / "data" / stage / input_branch
    prepared = {}
    for m in selected:
        model_root = output / f"M{m:02}"
        marker = model_root / "prepared_manifest.json"
        identity = _identity(entry, stage, m, input_branch)
        data_hash = protocol.digest(identity)
        if marker.exists():
            old = protocol.read_json(marker)
            if old["data_spec_hash"] != data_hash or not resume:
                raise ValueError("different prepared data identity or explicit --resume missing")
            _validate_manifest(model_root, old)
            prepared[f"M{m:02}"] = old
            continue
        entries = []
        for split, seeds in entry["label_data"]["split_seeds"].items():
            for seed in seeds[:budget["split_seed_counts"][split]]:
                trajectory_root = model_root / split / f"seed_{seed}"
                completed = trajectory_root / "completed.json"
                trajectory_id = protocol.digest({"data": data_hash, "split": split, "seed": seed})
                if completed.exists():
                    record = protocol.read_json(completed)
                    if not resume or record["identity"] != trajectory_id:
                        raise ValueError("trajectory identity mismatch or --resume required")
                    attempt = _inside(trajectory_root / record["attempt"], trajectory_root)
                    if protocol.file_hash(attempt / "manifest.json") != record["manifest_sha256"]:
                        raise ValueError("completed trajectory manifest changed")
                    manifest = protocol.read_json(attempt / "manifest.json")
                    _validate_manifest(attempt, manifest)
                else:
                    ordinal = 1
                    while (trajectory_root / f"attempt_{ordinal:04}").exists():
                        ordinal += 1
                    attempt = trajectory_root / f"attempt_{ordinal:04}"
                    manifest = write_trajectory(entry, m, seed, split, budget["label_slots"], attempt, root,
                                                entry["storage"]["chunk_slots"], input_branch=input_branch)
                    protocol.write_json(completed, {"identity": trajectory_id, "attempt": attempt.name,
                                                    "manifest_sha256": protocol.file_hash(attempt / "manifest.json")}, root)
                entries.append({"split": split, "seed": seed, "channels": m, "samples": manifest["samples"],
                                "features": (attempt / "features.npy").relative_to(model_root).as_posix(),
                                "labels": (attempt / "z_mbps.npy").relative_to(model_root).as_posix(),
                                "anchors": (attempt / "anchors.npy").relative_to(model_root).as_posix(),
                                "physical_digest": manifest["physical_stream_digest"]["sha256"]})
                print(f"W1 pilot M{m:02} {split} seed={seed} samples={manifest['samples']}", flush=True)
        pre = fit_preprocessing(entries, model_root, input_branch=input_branch)
        protocol.write_json(model_root / "preprocessing.json", pre, root)
        files = {p.relative_to(model_root).as_posix(): protocol.file_hash(p)
                 for p in model_root.rglob("*") if p.is_file() and p.name != "prepared_manifest.json" and ".partial" not in p.name}
        result = {"identity": identity, "data_spec_hash": data_hash, "stage": stage, "research_evidence": False,
                  "entries": entries, "preprocessing_hash": pre["hash"], "files": files}
        protocol.write_json(marker, result, root)
        prepared[f"M{m:02}"] = result
    index_path = output / "prepared_index.json"
    recipe_hash = protocol.digest(_identity(entry, stage, "all", input_branch))
    index = protocol.read_json(index_path) if index_path.exists() else {
        "stage": stage, "research_evidence": False, "recipe_hash": recipe_hash, "models": {}}
    if index.get("recipe_hash") != recipe_hash or index["stage"] != stage:
        raise ValueError("prepared index belongs to a different input recipe")
    index["models"].update({mid: {"data_spec_hash": record["data_spec_hash"],
                                 "preprocessing_hash": record["preprocessing_hash"]} for mid, record in prepared.items()})
    protocol.write_json(index_path, index, root)
    return {"models": list(prepared), "stage": stage, "research_evidence": False,
            "preflight_passed": False, "root": str(output)}
