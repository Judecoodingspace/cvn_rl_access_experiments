"""Train/load agreement, branch separation, causal windows and resume boundaries."""
import importlib.util
import sys
from pathlib import Path
import shutil

import numpy as np
import pytest
import torch

from cvn_rl.experiments.r5c5_v1 import data, protocol, training
from cvn_rl.experiments.r5c5_v1.history import IdealFeatureStream, history_semantics
from cvn_rl.experiments.r5c5_v1.predictors import FrozenDQI, FrozenOccupancy, architecture, checked_device, parameter_hash

PROJECT = protocol.ROOT


@pytest.fixture
def model_workspace(tmp_path, monkeypatch):
    entry = protocol.read_json(PROJECT / protocol.CONFIG)
    entry["execution_scope"] = "pilot"
    entry["output_root"] = "tmp/r5c5_preflight_v1_model_test"
    entry["pilot_budget"].update(label_slots=217, epochs=1, split_seed_counts={"train": 1, "val": 1, "test": 1})
    for rel in data.DATA_DEPENDENCIES + (entry["occupancy"]["model_path"], entry["occupancy"]["metadata_path"]):
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT / rel, target)
    monkeypatch.setattr(protocol, "ROOT", tmp_path)
    root = protocol.output_root(entry)
    root.mkdir(parents=True)
    value = {"entry": entry, "devices": {"training": "cpu", "server": "cpu"}, "protocol_hash": protocol.digest(entry)}
    return value, root


def test_nominal_and_stress_feature_clock_have_distinct_causal_samples():
    streams = {branch: IdealFeatureStream(1, [5.], 100., input_branch=branch) for branch in ("nominal", "stress")}
    sources = {branch: [] for branch in streams}
    for t in range(11):
        row = {"snr_db": np.full((1, 1), float(t)), "rss_dbm": np.full((1, 1), float(t)),
               "doppler_hz": np.zeros((1, 1)), "report_mask": np.ones((1, 1), bool)}
        for branch, stream in streams.items():
            sources[branch].append(int(stream.step(row, t).aggregation.source_upper[0]))
    assert sources["nominal"] == list(range(11))
    assert sources["stress"] == [-1] * 9 + [9, 9]
    assert history_semantics("nominal") != history_semantics("stress")


def test_stress_history_is_exactly_compatible_with_preserved_w1_code():
    path = PROJECT / "revision_round2/review_comments/action_plans/r5c5/archive/w1_history_before_branches_20261014.py"
    assert protocol.file_hash(path) == "1920a02cb7b2e72f5723e40a9080b8438d13e445bf765fff5f41369e3999a097"
    spec = importlib.util.spec_from_file_location("r5c5_archived_history", path)
    old = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = old
    spec.loader.exec_module(old)
    legacy = old.IdealFeatureStream(2, [5., 10.], 100.)
    current = IdealFeatureStream(2, [5., 10.], 100., input_branch="stress")
    rng = np.random.default_rng(812)
    for t in range(240):
        row = {"snr_db": rng.normal(size=(2, 2)), "rss_dbm": rng.normal(size=(2, 2)),
               "doppler_hz": rng.uniform(0, 100, size=(2, 2)), "report_mask": rng.random((2, 2)) > .2}
        a, b = legacy.step(row, t), current.step(row, t)
        np.testing.assert_array_equal(a.aggregation.features, b.aggregation.features)
        np.testing.assert_array_equal(a.aggregation.source_upper, b.aggregation.source_upper)


def test_six_real_architectures_match_channels_without_padding():
    torch.set_num_threads(4)
    entry = protocol.read_json(PROJECT / protocol.CONFIG)
    for m in protocol.MODEL_CHANNELS:
        model = architecture(m, entry["predictor_recipe"]).eval()
        with torch.inference_mode():
            result = model(torch.zeros(1, 200, 4 * m))
        assert result.shape == (1, m) and torch.isfinite(result).all()


def test_train_checkpoint_matches_online_normalization_and_rejects_bad_identity(model_workspace):
    value, root = model_workspace
    data.prepare_data(value, channels=[10])
    training.train_predictors(value, channels=[10])
    base, manifest, pre, _ = training.load_dataset(root, value["entry"], 10)
    record = protocol.read_json(root / "models/pilot/model_index.json")["models"]["stress_M10"]
    attempt = root / record["attempt"]
    with pytest.raises(ValueError, match="pilot checkpoint"):
        FrozenDQI(attempt, value["entry"], 10, manifest["data_spec_hash"], pre["hash"])
    predictor = FrozenDQI(attempt, value["entry"], 10, manifest["data_spec_hash"], pre["hash"], allow_pilot=True)
    dataset = training.Windows(base, manifest, pre, "test", 10)
    try:
        x, _ = dataset[0]
        features, anchors, _ = dataset.arrays[0]
        a = int(anchors[0])
        history = np.array(features[a - 199:a + 1], copy=True)
        actual = predictor.predict(history, forecast_origin_slot=a + 1, source_upper_slot=a)
        with torch.inference_mode():
            expected = predictor.model(x[None]).numpy()[0]
        np.testing.assert_array_equal(actual, expected)
        before = parameter_hash(predictor.model)
        assert before != predictor.meta["initial_parameter_hash"]
        with pytest.raises(ValueError, match="source"):
            predictor.predict(history, forecast_origin_slot=a + 1, source_upper_slot=a + 1)
        with pytest.raises(ValueError, match="history required"):
            predictor.predict(history[None], forecast_origin_slot=a + 1, source_upper_slot=a)
        bad = history.copy()
        bad[0, 0, 0] = np.nan
        with pytest.raises(ValueError, match="history required"):
            predictor.predict(bad, forecast_origin_slot=a + 1, source_upper_slot=a)
        assert parameter_hash(predictor.model) == before
    finally:
        dataset.close()
    with pytest.raises(ValueError, match="input_branch"):
        FrozenDQI(attempt, value["entry"], 10, manifest["data_spec_hash"], pre["hash"], input_branch="nominal", allow_pilot=True)
    for m, identity, scaler in [(15, manifest["data_spec_hash"], pre["hash"]), (10, "wrong", pre["hash"]), (10, manifest["data_spec_hash"], "wrong")]:
        with pytest.raises(ValueError, match="compatibility"):
            FrozenDQI(attempt, value["entry"], m, identity, scaler, allow_pilot=True)
    before = {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    result = training.train_predictors(value, channels=[10], resume=True)
    assert not result["research_evidence"]
    # Index may change resumed marker; actual completed checkpoint/ledger must stay immutable.
    for filename, content in before.items():
        if not filename.endswith("model_index.json"):
            assert Path(filename).read_bytes() == content
    with (attempt / "model.pt").open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ValueError, match="hash"):
        training.train_predictors(value, channels=[10], resume=True)


def test_two_branches_have_distinct_data_scalers_and_model_names(model_workspace):
    value, root = model_workspace
    identities = []
    for branch in ("stress", "nominal"):
        data.prepare_data(value, channels=[10], input_branch=branch)
        _, manifest, pre, _ = training.load_dataset(root, value["entry"], 10, branch)
        identities.append((manifest["data_spec_hash"], pre["hash"]))
        training.train_predictors(value, channels=[10], input_branch=branch)
    assert identities[0][0] != identities[1][0] and identities[0][1] != identities[1][1]
    index = protocol.read_json(root / "models/pilot/model_index.json")
    assert set(index["models"]) == {"nominal_M10", "stress_M10"}


def test_formal_and_device_fallback_rejected_before_training(model_workspace):
    value, root = model_workspace
    with pytest.raises(ValueError, match="formal"):
        training.train_predictors(value, stage="formal")
    assert not (root / "models").exists()
    with pytest.raises(ValueError, match="explicit"):
        checked_device("auto")
    with pytest.raises(ValueError, match="unavailable"):
        checked_device("cuda:999")


def test_partial_attempt_preserved_and_failed_attempt_restarted(model_workspace, monkeypatch):
    value, root = model_workspace
    data.prepare_data(value, channels=[10])
    output = root / "models/pilot/stress/M10"
    first = output / "attempt_0001"
    first.mkdir(parents=True)
    (first / "partial.txt").write_text("interrupted")
    original = training.evaluate
    def fail(*args):
        raise ValueError("injected validation failure")
    monkeypatch.setattr(training, "evaluate", fail)
    with pytest.raises(ValueError, match="injected"):
        training.train_predictors(value, channels=[10], resume=True)
    assert protocol.read_json(output / "attempt_0002/task.json")["status"] == "failed"
    monkeypatch.setattr(training, "evaluate", original)
    training.train_predictors(value, channels=[10], resume=True)
    assert protocol.read_json(output / "completed.json")["attempt"] == "attempt_0003"
    assert (first / "partial.txt").read_text() == "interrupted"


def test_shared_occupancy_has_m_channel_batch_and_causal_cutoff(model_workspace):
    value, _ = model_workspace
    predictor = FrozenOccupancy(value["entry"], device="cpu")
    for m in protocol.MODEL_CHANNELS:
        history = np.zeros((50, m), np.float32)
        assert predictor.predict(history, forecast_origin_slot=50, source_upper_slot=49).shape == (m,)
    with pytest.raises(ValueError, match="source"):
        predictor.predict(history, forecast_origin_slot=50, source_upper_slot=50)
    with pytest.raises(ValueError, match="history"):
        predictor.predict(np.full((50, 10), 2.), forecast_origin_slot=50, source_upper_slot=49)
