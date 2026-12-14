"""Cross-chunk future labels, training-only scaling and immutable dataset identity."""
import copy
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from cvn_rl.simulation.revision_physics import generate
from cvn_rl.simulation.dqi_labels import compute_unnormalized_dqi
from cvn_rl.experiments.r5c5_v1 import data, protocol
from cvn_rl.experiments.r5c5_v1.history import IdealFeatureStream
from cvn_rl.experiments.r5c5_v1.physics_stream import physical_entry

PROJECT = protocol.ROOT


@pytest.fixture
def dataset_workspace(tmp_path, monkeypatch):
    entry = protocol.read_json(PROJECT / protocol.CONFIG)
    entry["execution_scope"] = "pilot"
    entry["output_root"] = "tmp/r5c5_preflight_v1_data_test"
    entry["pilot_budget"].update(label_slots=337, split_seed_counts={"train": 1, "val": 1, "test": 1})
    for rel in data.DATA_DEPENDENCIES:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT / rel, path)
    monkeypatch.setattr(protocol, "ROOT", tmp_path)
    root = protocol.output_root(entry)
    root.mkdir(parents=True)
    return entry, root


def test_chunked_features_and_targets_match_full_reference(dataset_workspace):
    entry, root = dataset_workspace
    outputs = []
    for chunk in (7, 37, 256):
        directory = root / f"diagnostic_{chunk}"
        manifest = data.write_trajectory(entry, 10, 1001, "train", 337, directory, root, chunk)
        arrays = {name: np.load(directory / name, allow_pickle=False) for name in ("features.npy", "anchors.npy", "z_mbps.npy")}
        outputs.append((manifest, arrays))
    for manifest, arrays in outputs[1:]:
        assert manifest["physical_stream_digest"] == outputs[0][0]["physical_stream_digest"]
        for name in arrays:
            np.testing.assert_array_equal(arrays[name], outputs[0][1][name], err_msg=name)
    reference = generate(physical_entry(entry, 10), 1001, 337, 15, "train", 100)
    z, _ = compute_unnormalized_dqi(reference.arrays["rate_mbps"], source_indices=outputs[0][1]["anchors.npy"],
                                   horizon_samples=100, vehicle_quantile=.1, time_quantile=.1)
    np.testing.assert_array_equal(outputs[0][1]["z_mbps.npy"], z.astype(np.float32))
    maximum_fd = entry["physics"]["reference_max_speed_kmh"] / 3.6 * entry["physics"]["carrier_hz"] / 3e8
    stream = IdealFeatureStream(15, reference.arrays["bandwidth_mhz"][0], maximum_fd)
    full = np.stack([stream.step({name: reference.arrays[name][i] for name in ("snr_db", "rss_dbm", "doppler_hz", "report_mask")}, i).aggregation.features for i in range(337)])
    np.testing.assert_array_equal(outputs[0][1]["features.npy"], full)


def test_heldout_mutation_does_not_refit_training_scaler(dataset_workspace):
    entry, root = dataset_workspace
    records = []
    for split, seed in (("train", 1001), ("val", 2001), ("test", 3001)):
        directory = root / split
        data.write_trajectory(entry, 10, seed, split, 337, directory, root, 37)
        records.append({"split": split, "channels": 10, "features": f"{split}/features.npy", "labels": f"{split}/z_mbps.npy"})
    before = data.fit_preprocessing(records, root)
    for split in ("val", "test"):
        np.save(root / split / "features.npy", np.full((337, 10, 4), 900., np.float32))
        np.save(root / split / "z_mbps.npy", np.full((14, 10), 900., np.float32))
    assert before == data.fit_preprocessing(records, root)
    assert before["train_rows"] == 337 and len(before["mean"]) == 40


def test_completed_dataset_resume_integrity_and_partial_index_merge(dataset_workspace):
    entry, root = dataset_workspace
    value = {"entry": entry}
    data.prepare_data(value, channels=[10])
    data.prepare_data(value, channels=[45])
    index = protocol.read_json(root / "data/pilot/stress/prepared_index.json")
    assert set(index["models"]) == {"M10", "M45"}
    assert data.prepare_data(value, channels=[10], resume=True)["models"] == ["M10"]
    assert set(protocol.read_json(root / "data/pilot/stress/prepared_index.json")["models"]) == {"M10", "M45"}
    with pytest.raises(ValueError, match="resume"):
        data.prepare_data(value, channels=[10])
    manifest = protocol.read_json(root / "data/pilot/stress/M10/prepared_manifest.json")
    file = root / "data/pilot/stress/M10" / manifest["entries"][0]["features"]
    with file.open("ab") as handle:
        handle.write(b"corrupt")
    with pytest.raises(ValueError, match="hash"):
        data.prepare_data(value, channels=[10], resume=True)


def test_formal_is_not_silently_started_and_old_paths_rejected(dataset_workspace):
    entry, root = dataset_workspace
    with pytest.raises(ValueError, match="formal"):
        data.prepare_data({"entry": entry}, stage="formal")
    with pytest.raises(ValueError, match="namespace"):
        data._inside(protocol.ROOT / "models/forbidden.npy", protocol.ROOT / "models")
    with pytest.raises(ValueError, match="new trajectory"):
        directory = root / "existing"
        directory.mkdir()
        (directory / "old.npy").write_bytes(b"preserve")
        data.write_trajectory(entry, 10, 1001, "train", 337, directory, root)
