"""W0 boundary and identity tests; these are not scientific preflight tests."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil

import pytest

from cvn_rl.experiments.r5c5_v1 import protocol
from cvn_rl.experiments.r5c5_v1.hardware import select_devices
from cvn_rl.experiments.r5c5_v1.schema import CHANNEL_FIELDS, SCALAR_FIELDS, feature_slices, state_spec

PROJECT = protocol.ROOT


def hardware_fixture():
    return {"observed_at_utc": "2026-10-13T00:00:00Z", "python_executable": "fixture-python",
            "python_version": "3.12.10", "platform": "fixture", "cpu": {"logical": 28, "physical": 20},
            "ram": {"total_bytes": 16 * 1024**3, "available_bytes": 4 * 1024**3},
            "workspace_disk": {"path": "fixture", "total_bytes": 500 * 1024**3, "free_bytes": 100 * 1024**3},
            "package_versions": {"torch": "2.11.0+cu128"},
            "cuda": {"cuda_available": True, "torch_cuda": "12.8",
                     "devices": [{"index": 0, "name": "fixture-GPU", "total_memory_bytes": 8 * 1024**3}]}}


@pytest.fixture
def entry():
    value = protocol.read_json(PROJECT / protocol.CONFIG)
    value["execution_scope"] = "pilot"
    value["output_root"] = "tmp/r5c5_preflight_v1_test"
    return value


@pytest.fixture
def workspace(tmp_path, monkeypatch, entry):
    # Create a mock checkout entirely inside pytest's workspace-local basetemp.
    monkeypatch.setattr(protocol, "ROOT", tmp_path)
    required = list(protocol.SHARED_DEPENDENCIES) + [
        "src/cvn_rl/experiments/r5c5_v1/__init__.py", "scripts/r5c5_scalability_v1.py",
        "requirements-r5c5.txt", "revision_round2/review_comments/action_plans/r5c5/design/experiment_contract.md",
        "revision_round2/review_comments/action_plans/r5c5/design/implementation_plan.md",
    ]
    for rel in required:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture dependency " + rel, encoding="utf-8")
    for rel in ("models/attention_lstm_bs_occupancy_h1.pt", "models/attention_lstm_bs_occupancy_h1.meta.json"):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT / rel, path)
    config = tmp_path / protocol.CONFIG
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(json.dumps(entry), encoding="utf-8")
    return tmp_path, config


def test_schema_is_channel_scaled_and_independent_of_fleet_size():
    for m, d in [(10, 95), (15, 135), (20, 175), (30, 255), (40, 335), (45, 375)]:
        schema = state_spec(m)
        assert schema["input_dim"] == d
        assert schema["num_actions"] == 1 + 2 * m
        assert [r["name"] for r in schema["fields"]] == list(CHANNEL_FIELDS + SCALAR_FIELDS)
        slices = feature_slices(m)
        assert slices["backoff_remaining"].stop - slices["backoff_remaining"].start == 1
        assert schema["fields"][-1]["stop"] == d
    with pytest.raises(ValueError):
        state_spec(True)


@pytest.mark.parametrize("section,key,value", [
    ("history", "steps", 201), ("history", "late_rewrite", True),
    ("reports", "sample_offset_slots", 0), ("mac", "retry_scope", "packet"),
    ("timing", "optimizer_updates_enter_simulated_e2e", True),
    ("predictor_recipe", "reuse_legacy_t00_weights", True),
    ("profiling", "local_online_batch", 10), ("rl_budget", "train_slots", 1000),
    ("workers", "server_pending_per_component", True), ("control_link", "rate_bps", 25000000.0),
    ("physics", "pathloss", "UMi_NLOS_Table7.4.1-1"),
    ("physics", "thermal_noise_dbm_hz", -160.0),
])
def test_contract_semantics_cannot_silently_change(entry, section, key, value):
    entry[section][key] = value
    with pytest.raises(ValueError, match=section):
        protocol.validate_entry(entry)


def test_duplicate_or_unknown_config_keys_are_rejected(tmp_path, entry):
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"slot_us":1000,"slot_us":2000}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        protocol.read_json(duplicate)
    entry["undeclared_option"] = 1
    with pytest.raises(ValueError, match="top-level"):
        protocol.validate_entry(entry)


@pytest.mark.parametrize("content", ['[]', '{"value":NaN}', '{"value":Infinity}'])
def test_json_requires_finite_object(tmp_path, content):
    source = tmp_path / "invalid.json"
    source.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        protocol.read_json(source)


@pytest.mark.parametrize("scope,root", [
    ("pilot", "results/revision_round2/r2_r05c05_scalability_v1"),
    ("formal", "results/e4_n10_pilot"), ("pilot", "tmp/../models"),
    ("formal", "results/revision_round2/r2_r05c02_dqi_sensitivity_v2"),
])
def test_output_scope_rejects_historical_and_escaped_paths(entry, scope, root):
    entry["execution_scope"] = scope
    entry["output_root"] = root
    with pytest.raises(ValueError, match="isolated"):
        protocol.output_root(entry)


def test_task_identity_pairing_and_counts(entry):
    rows = protocol.task_matrix(entry)
    assert len(rows) == 259 == len({r["task_id"] for r in rows})
    assert protocol.counts(rows) == {"formal_dqi_models": 12, "pilot_dqi_models": 12,
                                   "formal_rl_tasks": 70, "pilot_rl_tasks": 24,
                                   "cross_eval_tasks": 130, "profiling_cases": 9,
                                   "formal_occupancy_models": 1, "pilot_occupancy_models": 1}
    cross = [r for r in rows if r["task_kind"] == "cross_eval"]
    assert all(r["dependency"] == f"formal_S02_{r['agent']}_s{r['seed']}" for r in cross)
    conditions = {r["condition_id"]: r for r in protocol.conditions(entry)}
    assert len({conditions[k]["schema_hash"] for k in ("S02", "S04", "S05", "S06")}) == 1
    assert all(conditions[k]["physical_group"] == "S02" for k in ("S04", "S05", "S06"))
    assert all(r["research_evidence"] is False and r["implementation_ready"] is False for r in rows)


def test_stack_scan_is_paired_frozen_evaluation_without_duplicate_zero(entry):
    protocol.validate_entry(entry)
    variants = protocol.stack_delay_cases(entry)
    assert len(variants) == 12
    expected = {0, 100, 500, 1000, 5000, 10000}
    rows = protocol.task_matrix(entry)
    for case in ("S04", "S06"):
        assert {r["stack_delay_us"] for r in variants if r["condition_id"] == case} == expected
        for agent in protocol.AGENTS:
            for seed in entry["rl_seeds"]:
                paired = [r for r in rows if r["task_kind"] == "cross_eval" and r["case_id"] == case
                          and r["agent"] == agent and r["seed"] == seed]
                assert len(paired) == 6
                assert {r["stack_delay_us"] for r in paired} == expected
                assert {r["dependency"] for r in paired} == {f"formal_S02_{agent}_s{seed}"}
    assert all(r["stack_delay_us"] == 0 for r in rows
               if r["stage"] == "formal" and r["task_kind"] == "train_rl")


@pytest.mark.parametrize("section,key,value", [
    ("control_link", "propagation_us", 1000),
    ("control_link", "stack_delay_us", 1000),
    ("control_link", "stack_delay_includes_rx_compute", True),
    ("control_link", "stack_delay_occupies_link", True),
    ("stack_delay_scan", "values_us", [0, 100, 500, 1000, 5000]),
    ("stack_delay_scan", "retrain_policy", True),
])
def test_reject_old_or_double_counted_stack_assumptions(entry, section, key, value):
    entry[section][key] = value
    with pytest.raises(ValueError):
        protocol.validate_entry(entry)


def test_observation_changes_do_not_change_protocol_identity(workspace):
    _, config = workspace
    first = hardware_fixture()
    second = copy.deepcopy(first)
    second["ram"]["available_bytes"] -= 1000000
    second["workspace_disk"]["free_bytes"] -= 1000000
    second["observed_at_utc"] = "2026-10-13T01:00:00Z"
    assert protocol.resolve(config, first)["protocol_hash"] == protocol.resolve(config, second)["protocol_hash"]
    second["cuda"]["devices"][0]["name"] = "different GPU"
    assert protocol.resolve(config, first)["protocol_hash"] != protocol.resolve(config, second)["protocol_hash"]


def test_no_device_fallback_and_local_cpu_proxy():
    with pytest.raises(ValueError, match="unavailable"):
        select_devices(hardware_fixture(), {"training": "cuda:1", "server": "auto", "local": "cpu"})
    cpu = hardware_fixture()
    cpu["cuda"] = {"cuda_available": False, "torch_cuda": None, "devices": []}
    assert select_devices(cpu, {"training": "auto", "server": "auto", "local": "cpu"}) == {
        "training": "cpu", "server": "cpu", "local": "cpu"}


def test_metadata_only_refresh_and_science_freeze_protection(workspace):
    root, config = workspace
    value = protocol.resolve(config, hardware_fixture())
    output = protocol.save_resolution(value)
    changed = copy.deepcopy(value)
    changed["protocol_hash"] = "different-development-code"
    with pytest.raises(ValueError, match="identity"):
        protocol.save_resolution(changed)
    protocol.save_resolution(changed, refresh_unfrozen=True)
    (output / "design_frozen.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="identity"):
        protocol.save_resolution(value, refresh_unfrozen=True)
    with pytest.raises(ValueError, match="locked"):
        protocol.save_resolution(changed)
    with pytest.raises(ValueError, match="escaped"):
        protocol.write_json(root / "models/forbidden.json", {}, output)


def test_shared_dependency_change_cannot_be_resigned_by_refresh(workspace):
    root, config = workspace
    value = protocol.resolve(config, hardware_fixture())
    protocol.save_resolution(value)
    (root / protocol.SHARED_DEPENDENCIES[0]).write_text("changed fixture only", encoding="utf-8")
    changed = protocol.resolve(config, hardware_fixture())
    with pytest.raises(ValueError, match="protected dependencies"):
        protocol.save_resolution(changed, refresh_unfrozen=True)


def test_w0_status_is_read_only_and_does_not_claim_preflight(workspace):
    _, config = workspace
    output = protocol.save_resolution(protocol.resolve(config, hardware_fixture()))
    before = {str(p): p.read_bytes() for p in output.iterdir()}
    result = protocol.status(output)
    assert not result["preflight_passed"] and not result["formal_training_started"]
    assert before == {str(p): p.read_bytes() for p in output.iterdir()}
    report = protocol.read_json(output / "w0_validation.json")
    assert report["w0_checks_passed"] and not report["preflight_passed"]


def test_resource_and_geometry_checks_are_not_runtime_measurements(entry):
    resources = protocol.resource_estimates(entry, hardware_fixture())
    assert resources["dataset_array_lower_bound_bytes"] == 7871270400
    assert resources["requires_stateful_chunked_physics"]
    assert resources["unchunked_rl_working_upper_bytes"] > hardware_fixture()["ram"]["total_bytes"]
    assert resources["runtime_peak_and_trace_storage_validation"] == "pending_preflight"
    assert protocol.geometry_envelope(entry)["all_planned_seeds_covered_by_initial_range"]
    entry["physics"]["initial_x_range_m"] = [-10000., 10000.]
    with pytest.raises(ValueError, match="geometry"):
        protocol.geometry_envelope(entry)
