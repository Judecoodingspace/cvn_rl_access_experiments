"""W0: contract validation, independent matrices, identity and guarded manifests."""
from __future__ import annotations

import copy
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re
import uuid

from cvn_rl.simulation.revision_physics_spec import validate_physics
from . import IMPLEMENTATION_STAGE
from .hardware import identity as hardware_identity, select_devices
from .schema import VERSION as SCHEMA_VERSION, state_spec

ROOT = Path(__file__).resolve().parents[4]
VERSION = "r5c5_v1"
CONFIG = "configs/r2_r05c05_scalability_v1.json"
MODEL_CHANNELS = [10, 15, 20, 30, 40, 45]
AGENTS = ["proposed_esn_ddqn", "ddqn_no_esn"]
TOP_KEYS = set("protocol_version contract_version execution_scope output_root slot_us agents rl_seeds schema_version dqi_channels input_branches physics regimes traffic_family sensing packets reward mask switching reports history dqi_target label_data predictor_recipe occupancy occupancy_training freshness messages control_link stack_delay_scan workers mac rl_common agent_settings rl_budget pilot_budget profiling timing execution storage".split())
SHARED_DEPENDENCIES = (
    "src/cvn_rl/simulation/revision_physics.py",
    "src/cvn_rl/simulation/revision_physics_spec.py",
    "src/cvn_rl/simulation/revision_scenarios.py",
    "src/cvn_rl/simulation/traffic.py", "src/cvn_rl/simulation/dqi_labels.py",
    "src/cvn_rl/simulation/actions.py", "src/cvn_rl/simulation/multi_traces.py",
    "src/cvn_rl/simulation/multi_env.py", "src/cvn_rl/simulation/rate_model.py",
    "src/cvn_rl/agents/shared_multi.py", "src/cvn_rl/agents/torch_agents.py",
    "src/cvn_rl/agents/fixed.py", "src/cvn_rl/predictors/attention_lstm.py",
    "src/cvn_rl/predictors/frozen_predictor.py",
)
FIXED_SECTIONS = {
    "occupancy_training": {"deployment_source": "matched_fixed_markov", "regimes": ["competitive", "abundant"],
        "training_channels": 10, "history_slots": 50, "horizon_slots": 1, "stride": 10,
        "hidden_size": 64, "attention_size": 64, "num_layers": 1, "dropout": .1, "batch_size": 128,
        "learning_rate": .001, "weight_decay": 1e-5, "loss": "binary_cross_entropy", "gradient_clip": 5.,
        "seed": 20261014, "epochs": 40, "patience": 8, "formal_slots": 50000, "pilot_slots": 4000,
        "pilot_epochs": 12, "split_seeds": {"train": list(range(41001,41021)), "val": list(range(42001,42006)),
        "test": list(range(43001,43006))}, "pilot_seed_counts": {"train": 2, "val": 1, "test": 1},
        "model_selection": "validation_brier_only"},
    "input_branches": {"nominal": {"period_us": 1000, "source": "paper_causal_measurements",
        "scope": "predictor_reference_only", "acquisition_transport": "unspecified"},
        "stress": {"period_us": 10000, "source": "explicit_vt_telemetry",
        "scope": "existing_rl_and_stack_scan", "acquisition_transport": "encoded_shared_fifo"}},
    "physics": {
        "spec_version": "3GPP TR38.901 v18.1.0 Release18 (2026-02)",
        "standard_url": "https://www.etsi.org/deliver/etsi_tr/138900_138999/138901/18.01.00_60/tr_138901v180100p.pdf",
        "pathloss": "UMi_LOS_Table7.4.1-1", "carrier_hz": 5.9e9,
        "bs_position_m": [0., 0., 10.], "vt_height_m": 1.5,
        "initial_x_range_m": [-150., 150.], "road_y_m": 20., "speed_kmh": 60.,
        "reference_max_speed_kmh": 120., "direction_mode": "alternating",
        "pu_receiver_x_range_m": [-200., 200.], "pu_receiver_y_m": -30.,
        "pu_receiver_height_m": 10., "pu_transmitter_offset_m": [100., -30., 0.],
        "bandwidth_mhz": [5., 10., 20.], "p_max_mw": 1., "p_ref_mw": 1.,
        "thermal_noise_dbm_hz": -174., "receiver_noise_figure_db": 9.,
        "rician_k_db": 3., "shadow_sigma_db": 4., "shadow_correlation_distance_m": 10.,
        "fading_temporal_model": "complex_gaussian_ar1_J0_one_step",
        "pu_tx_power_mw": 1., "pu_desired_rx_power_dbm": -80., "pu_tolerance_dbm": -100.,
        "cam_update_slots": 100, "cap_update_slots": 10, "protection_margin": 2.,
        "underlay_ceiling_fraction": 1., "report_probability": 1.,
        "position_error_std_m": 0., "estimated_gain_bias_db": 0., "additional_report_delay_slots": 0,
    },
    "regimes": {"competitive": {"p01": .2, "p10": .2, "arrival_probability": .5},
                "abundant": {"p01": .1, "p10": .3, "arrival_probability": .2}},
    "sensing": {"pd": .9, "pfa": .1},
    "packets": {"size_bits": 32000, "queue_capacity": 10, "overflow_policy": "drop_new_arrival"},
    "reward": {"service": 1., "drop": 1., "contention": .25, "violation": 2., "queue": .05, "clip": [-3., 2.]},
    "mask": {"sensing_idle_min": .5, "normalized_cap_min": .2, "theta_hard_threshold": None, "dqi_hard_threshold": None},
    "switching": {"dwell_slots": 0, "blackout_slots": 0},
    "reports": {"telemetry_period_us": 10000, "cam_period_us": 100000, "sample_offset_slots": -1,
                "initial_position_registered": True, "initial_telemetry_available": False},
    "history": {"grid_us": 1000, "steps": 200, "hold": "causal_received_and_computed", "late_rewrite": False,
                "missing_snr_rss_rho": 0., "bandwidth_known": True},
    "dqi_target": {"label_vehicles": 15, "vehicle_quantile": .1, "time_quantile": .1, "horizon_slots": 100,
                   "delay_max_ms": 5., "delay_beta_ms": 2., "reference_quantile": .95, "quantile_method": "linear"},
    "label_data": {"slots": 50000, "future_slots": 100, "stride": 10,
                   "split_seeds": {"train": list(range(1001, 1021)), "val": list(range(2001, 2006)), "test": list(range(3001, 3006))}},
    "predictor_recipe": {"hidden_size": 128, "attention_size": 128, "num_layers": 1, "dropout": .1,
                         "batch_size": 128, "learning_rate": .001, "weight_decay": 1e-5, "epochs": 40,
                         "patience": 8, "gradient_clip": 5., "seed": 20260710, "loss": "mse",
                         "rank_loss_weight": 0., "online_batch_size": 1, "reuse_legacy_t00_weights": False},
    "freshness": {"period_us": 10000, "minimum_ms": 100., "maximum_ms": 1000., "rule": "exp",
                  "age_origin": "forecast_origin", "rho_source": "encoded_completed_history_rho"},
    "messages": {"byte_order": "little", "float_bits": 32,
                 "header_bits": {"type": 16, "sequence": 32, "timestamp": 32, "sender_id": 16},
                 "timestamp_unit": "us", "telemetry_fields": ["snr", "rss", "doppler"],
                 "telemetry_valid_bits_per_channel": 1, "cam_position_fields": 3,
                 "dqi_fields": ["raw", "rho"], "theta_fields": 1, "cap_fields_per_vehicle_channel": 1, "ack_modeled": False},
    "control_link": {"rate_bps": 25000000, "propagation_model": "geometry_distance_over_c",
                     "speed_of_light_mps": 299792458, "propagation_rounding": "ceil_us",
                     "broadcast_propagation": "farthest_recipient_at_tx_start", "stack_delay_us": 0,
                     "stack_delay_placement": "after_tx_end_per_message_both_directions",
                     "stack_delay_occupies_link": False, "stack_delay_includes_rx_compute": False,
                     "discipline": "shared_uplink_downlink_fifo", "backlog": "unbounded_finite_horizon"},
    "stack_delay_scan": {"values_us": [0, 100, 500, 1000, 5000, 10000], "conditions": ["S04", "S06"],
                         "policy_source": "S02", "mode": "frozen_policy_evaluation_only",
                         "retrain_predictor": False, "retrain_policy": False, "paired_physics_and_eval_seeds": True},
    "workers": {"server": "single_nonpreemptive_fifo", "server_pending_per_component": 1,
                "pending_replace": "latest_without_reordering", "vt": "independent_nonpreemptive_fifo",
                "server_same_tick_order": ["cap", "dqi", "occupancy"], "budget_statistic": "p95_full_work_package",
                "duration_rounding": "ceil_us", "missed_decision": "discard_output_keep_cpu_until_finish"},
    "mac": {"cw_min": 4, "cw_max": 32, "maximum_attempts_per_cycle": 5, "retry_scope": "mac_cycle",
            "countdown": "full_skipped_slots_only", "collision": "all_same_channel_requests_fail",
            "success": "grant_closes_cycle", "gate": "latest_eligible_projected_finish",
            "completion_at_deadline_eligible": False},
    "rl_common": {"double_q": True, "gamma": .97, "batch_size": 128, "replay_capacity": 100000,
                  "warmup_transitions": 64, "update_every_slots": 4, "target_update_every_slots": 200,
                  "epsilon_start": .25, "epsilon_end": .02, "epsilon_decay_slots": 10000,
                  "loss": "huber", "huber_beta": 1., "gradient_clip_norm": 5., "optimizer": "adam",
                  "adam_betas": [.9, .999], "adam_eps": 1e-8, "weight_decay": 0.},
    "agent_settings": {
        "proposed_esn_ddqn": {"learning_rate": .003, "q_head": "linear", "reservoir_size": 128,
                              "reservoir_leak": .35, "reservoir_radius": .85,
                              "input_init": "normal_std_inverse_sqrt_state_dim", "recurrent_init_std": .08,
                              "radius_power_iterations": 24},
        "ddqn_no_esn": {"learning_rate": .001, "q_head": "mlp", "hidden_dims": [128, 128], "activation": "relu"}},
    "rl_budget": {"train_slots": 30000, "warmup_slots": 1000, "scored_slots": 5000,
                  "eval_episodes": 5, "eval_seed_base": 600000, "eval_seed_stride": 100},
    "pilot_budget": {"label_slots": 4000, "label_future_slots": 100,
                     "split_seed_counts": {"train": 2, "val": 1, "test": 1}, "epochs": 2,
                     "rl_train_slots": 1000, "warmup_slots": 1000, "scored_slots": 500,
                     "eval_episodes": 1, "rl_seeds": [1]},
    "profiling": {"rounds": 3, "warmup_calls": 50, "measured_calls": 1000, "local_online_batch": 1,
                  "dqi_online_batch": 1, "occupancy_online_batch": "M", "budget_drift_limit": .2,
                  "input_states": ["ready", "backoff", "no_cap"], "gpu_synchronize": True,
                  "memory_separate_process": True, "rss_sample_interval_ms": 10},
    "timing": {"deployment_learning": "offline_only", "inference_enters_simulated_e2e": True,
               "optimizer_updates_enter_simulated_e2e": False,
               "rl_training_scope": "initialized_training_loop_including_inference_environment_learning_progress_io",
               "training_excludes": ["data_preparation", "model_initialization", "final_evaluation", "checkpoint_save"],
               "inference_scope": "observation_mask_esn_update_q_forward_action_selection",
               "training_sync_stage_endpoints": True,
               "gradient_step_profile": "optional_separate_copy_not_each_formal_update",
               "e2e_start": "cycle_first_decision_release", "e2e_end": "cycle_first_grant_data_start",
               "decision_deadline_us": 1000, "access_timeout_us": 10000},
}


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def read_json(path: Path | str) -> dict:
    def reject_duplicate(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"duplicate JSON key: {key}")
            value[key] = item
        return value
    def reject_constant(value):
        raise ValueError(f"nonfinite JSON: {value}")
    with Path(path).open(encoding="utf-8-sig") as handle:
        value = json.load(handle, object_pairs_hook=reject_duplicate, parse_constant=reject_constant)
    if not isinstance(value, dict):
        raise ValueError("JSON root must be an object")
    return value


def output_root(entry: dict) -> Path:
    if entry["execution_scope"] not in {"formal", "pilot"}:
        raise ValueError("execution_scope must be formal or pilot")
    path = (ROOT / entry["output_root"]).resolve()
    parent = ROOT / ("results/revision_round2" if entry["execution_scope"] == "formal" else "tmp")
    prefix = "r2_r05c05_scalability_v1" if entry["execution_scope"] == "formal" else "r5c5_preflight_v1"
    if not path.is_relative_to(ROOT.resolve()) or path.parent != parent.resolve() or not re.fullmatch(prefix + r"(?:_[a-z0-9]+)*", path.name):
        raise ValueError("isolated R5-C5 output root required; historical/workspace paths are forbidden")
    return path


def _same(value, expected, location: str):
    # JSON booleans must not be accepted as 0/1 or floats as integer slot counts.
    if isinstance(expected, dict):
        if not isinstance(value, dict) or set(value) != set(expected):
            raise ValueError(f"missing/unknown fields at {location}")
        for key in expected:
            _same(value[key], expected[key], f"{location}.{key}")
    elif isinstance(expected, list):
        if not isinstance(value, list) or len(value) != len(expected):
            raise ValueError(f"contract mismatch: {location}")
        for index, item in enumerate(expected):
            _same(value[index], item, f"{location}[{index}]")
    elif expected is None:
        if value is not None:
            raise ValueError(f"contract mismatch: {location}")
    elif type(expected) is bool:
        if type(value) is not bool or value != expected:
            raise ValueError(f"contract mismatch: {location}")
    elif type(expected) is int:
        if type(value) is not int or value != expected:
            raise ValueError(f"contract mismatch: {location}")
    elif isinstance(expected, float):
        if type(value) not in (int, float) or not math.isfinite(value) or value != expected:
            raise ValueError(f"contract mismatch: {location}")
    elif type(value) is not type(expected) or value != expected:
        raise ValueError(f"contract mismatch: {location}")


def validate_entry(entry: dict) -> dict:
    if set(entry) != TOP_KEYS:
        raise ValueError(f"missing/unknown top-level keys: {set(entry) ^ TOP_KEYS}")
    for key, expected in {"protocol_version": VERSION, "contract_version": "0.10", "slot_us": 1000,
                          "agents": AGENTS, "rl_seeds": [1, 2, 3, 4, 5], "schema_version": SCHEMA_VERSION,
                          "dqi_channels": MODEL_CHANNELS, "traffic_family": "fixed_markov"}.items():
        _same(entry[key], expected, key)
    output_root(entry)
    for key, expected in FIXED_SECTIONS.items():
        _same(entry[key], expected, key)
    physics = validate_physics(entry["physics"])
    occupancy = entry["occupancy"]
    _same({k: v for k, v in occupancy.items() if k not in {"model_path", "metadata_path"}},
          {"expected_sha256": "c0d645858adf54bdcd04b9c0956629a9b11968a60013ff7d21ec5d8381cb7732",
           "history_slots": 50, "horizon_slots": 1, "period_us": 10000,
           "input_source": "bs_true_idle_history", "online_batch": "M"}, "occupancy")
    for key in ("model_path", "metadata_path"):
        if not isinstance(occupancy.get(key), str) or not occupancy[key]:
            raise ValueError(f"missing occupancy.{key}")
        if not (ROOT / occupancy[key]).resolve().is_relative_to(ROOT.resolve()):
            raise ValueError(f"external occupancy.{key} is forbidden")
    execution = entry["execution"]
    _same({k: v for k, v in execution.items() if k != "device_requests"},
          {"cpu_threads": {"training": 4, "server": 4, "local": 1}, "concurrent_training_tasks": 1,
           "resume_level": "task", "no_implicit_device_fallback": True,
           "formal_compute_budget_required_before_rl": True}, "execution")
    if set(execution["device_requests"]) != {"training", "server", "local"}:
        raise ValueError("three explicit device request roles required")
    for device in execution["device_requests"].values():
        if not isinstance(device, str) or not re.fullmatch(r"auto|cpu|cuda:[0-9]+", device):
            raise ValueError("invalid device request")
    if execution["device_requests"]["local"] != "cpu":
        raise ValueError("local CPU proxy required")
    storage = entry["storage"]
    _same(storage, {"physics_mode": "stateful_chunked_required", "chunk_slots": 256,
                    "preserve_full_raw_physics": False, "persist_features_labels": True,
                    "disk_reserve_bytes": 64 * 1024**3, "ram_reserve_bytes": 512 * 1024**2,
                    "working_set_estimate_bytes_per_link_slot": 512, "estimate_not_measurement": True,
                    "result_mode": "metrics", "diagnostic_mode": "full_debug", "numeric_dtype": "int64",
                    "sample_retention": "exact"}, "storage")
    return physics


def conditions(entry: dict) -> list[dict]:
    specs = [("S00", 10, 10, "competitive", "ideal", "priority_winner"),
             ("S01", 10, 15, "abundant", "ideal", "priority_winner"),
             ("S02", 30, 30, "competitive", "ideal", "priority_winner"),
             ("S03", 30, 45, "abundant", "ideal", "priority_winner"),
             ("S04", 30, 30, "competitive", "finite", "priority_winner"),
             ("S05", 30, 30, "competitive", "ideal", "slotted_random_backoff"),
             ("S06", 30, 30, "competitive", "finite", "slotted_random_backoff")]
    rows = []
    for cid, n, m, regime, delivery, mac in specs:
        traffic = entry["regimes"][regime]
        bw = [entry["physics"]["bandwidth_mhz"][i % 3] for i in range(m)]
        schema = state_spec(m)
        rows.append({"condition_id": cid, "num_vehicles": n, "num_channels": m, "regime": regime,
                     "delivery": delivery, "mac": mac, "input_branch": "stress", "stack_delay_us": 0,
                     **traffic, "total_bandwidth_mhz": sum(bw),
                     "per_vt_offered_mbps": traffic["arrival_probability"] * 32.,
                     "total_offered_mbps": n * traffic["arrival_probability"] * 32.,
                     "dqi_model_id": f"M{m:02}", "state_dimension": schema["input_dim"],
                     "num_actions": schema["num_actions"], "schema_hash": schema["schema_hash"],
                     "physical_group": "S02" if cid in {"S02", "S04", "S05", "S06"} else cid})
    return rows


def profile_cases(entry: dict) -> list[dict]:
    rows = [{"profiling_id": f"P{i:02}", "num_vehicles": n, "num_channels": m,
             "regime": "competitive", "source_condition": "S00" if i == 0 else "cost_only"}
            for i, (n, m) in enumerate([(10, 10), (30, 10), (50, 10), (10, 20), (10, 40), (50, 40)])]
    for i, row in enumerate(conditions(entry)[1:4], 6):
        rows.append({"profiling_id": f"P{i:02}", "num_vehicles": row["num_vehicles"],
                     "num_channels": row["num_channels"], "regime": row["regime"],
                     "source_condition": row["condition_id"]})
    return rows


def stack_delay_cases(entry: dict) -> list[dict]:
    """Evaluation variants, not additional RL training conditions."""
    return [{"scan_id": f"{case}_stack{delay:05}us", "condition_id": case,
             "stack_delay_us": delay, "stack_delay_ms": delay / 1000,
             "policy_source": entry["stack_delay_scan"]["policy_source"],
             "physical_group": "S02", "retrain_policy": False, "retrain_predictor": False}
            for case in entry["stack_delay_scan"]["conditions"]
            for delay in entry["stack_delay_scan"]["values_us"]]


def task_matrix(entry: dict) -> list[dict]:
    rows = []
    def add(task_id, kind, stage, case="", agent="", seed="", model="", dependency="", stack_delay="", input_branch="stress"):
        rows.append({"task_id": task_id, "task_kind": kind, "stage": stage, "case_id": case,
                     "agent": agent, "seed": seed, "model_id": model, "dependency": dependency,
                     "stack_delay_us": stack_delay, "input_branch": input_branch,
                     "status": "planned", "implementation_ready": False, "research_evidence": False})
    for m in MODEL_CHANNELS:
        for stage in ("pilot", "formal"):
            add(f"{stage}_dqi_M{m:02}", "train_dqi", stage, model=f"M{m:02}")
            add(f"{stage}_dqi_nominal_M{m:02}", "train_dqi", stage, model=f"nominal_M{m:02}", input_branch="nominal")
    for stage in ("pilot", "formal"):
        add(f"{stage}_occupancy_markov", "train_occupancy", stage, model="shared_markov_h1", input_branch="bs_local")
    for row in conditions(entry):
        for agent in AGENTS:
            add(f"pilot_{row['condition_id']}_{agent}_s1", "train_rl", "pilot", row["condition_id"], agent, 1,
                row["dqi_model_id"], f"pilot_dqi_{row['dqi_model_id']}+pilot_occupancy_markov")
            for seed in entry["rl_seeds"]:
                tid = f"formal_{row['condition_id']}_{agent}_s{seed}"
                add(tid, "train_rl", "formal", row["condition_id"], agent, seed, row["dqi_model_id"],
                    f"formal_dqi_{row['dqi_model_id']}+formal_occupancy_markov+execution_freeze", row["stack_delay_us"])
                if row["condition_id"] in {"S04", "S05", "S06"}:
                    add(f"cross_S02_to_{row['condition_id']}_{agent}_s{seed}", "cross_eval", "formal",
                        row["condition_id"], agent, seed, row["dqi_model_id"], f"formal_S02_{agent}_s{seed}", 0)
    for variant in stack_delay_cases(entry):
        if variant["stack_delay_us"] == 0:
            continue  # Already represented by S02 -> S04/S06 cross-evaluations.
        for agent in AGENTS:
            for seed in entry["rl_seeds"]:
                add(f"cross_S02_to_{variant['scan_id']}_{agent}_s{seed}", "cross_eval", "formal",
                    variant["condition_id"], agent, seed, "M30", f"formal_S02_{agent}_s{seed}",
                    variant["stack_delay_us"])
    for row in profile_cases(entry):
        pid = row["profiling_id"]
        add(f"profile_{pid}", "profile_case", "formal", pid, model=f"M{row['num_channels']:02}",
            dependency=f"formal_dqi_M{row['num_channels']:02}+formal_occupancy_markov")
        if pid in {"P01", "P02", "P03", "P04", "P05"}:
            for agent in AGENTS:
                add(f"pilot_{pid}_{agent}_s1", "train_rl", "pilot", pid, agent, 1,
                    f"M{row['num_channels']:02}", f"pilot_dqi_M{row['num_channels']:02}+pilot_occupancy_markov")
    return rows


def counts(tasks: list[dict]) -> dict:
    return {"formal_dqi_models": sum(r["task_kind"] == "train_dqi" and r["stage"] == "formal" for r in tasks),
            "pilot_dqi_models": sum(r["task_kind"] == "train_dqi" and r["stage"] == "pilot" for r in tasks),
            "formal_rl_tasks": sum(r["task_kind"] == "train_rl" and r["stage"] == "formal" for r in tasks),
            "pilot_rl_tasks": sum(r["task_kind"] == "train_rl" and r["stage"] == "pilot" for r in tasks),
            "cross_eval_tasks": sum(r["task_kind"] == "cross_eval" for r in tasks),
            "profiling_cases": sum(r["task_kind"] == "profile_case" for r in tasks),
            "formal_occupancy_models": sum(r["task_kind"] == "train_occupancy" and r["stage"] == "formal" for r in tasks),
            "pilot_occupancy_models": sum(r["task_kind"] == "train_occupancy" and r["stage"] == "pilot" for r in tasks)}


def geometry_envelope(entry: dict) -> dict:
    p = entry["physics"]
    duration = (entry["label_data"]["slots"] + entry["label_data"]["future_slots"]) * entry["slot_us"] / 1e6
    travel = duration * p["speed_kmh"] / 3.6
    lo, hi = p["initial_x_range_m"][0] - travel, p["initial_x_range_m"][1] + travel
    endpoints = {"vt_bs": ([p["bs_position_m"][0]], p["bs_position_m"][1]),
                 "vt_pu": (p["pu_receiver_x_range_m"], p["pu_receiver_y_m"]),
                 "pu_vt": ([x + p["pu_transmitter_offset_m"][0] for x in p["pu_receiver_x_range_m"]],
                           p["pu_receiver_y_m"] + p["pu_transmitter_offset_m"][1])}
    bounds = {}
    for link, (xs, y) in endpoints.items():
        dy = abs(p["road_y_m"] - y)
        max_dx = max(abs(x - endpoint) for x in (lo, hi) for endpoint in xs)
        maximum = math.hypot(max_dx, dy)
        if dy < 10 or maximum > 5000:
            raise ValueError(f"conservative planned geometry outside UMi domain: {link}")
        bounds[link] = {"conservative_minimum_2d_m": dy, "conservative_maximum_2d_m": maximum}
    return {"method": "analytic_envelope_not_generated_array_validation", "max_duration_seconds": duration,
            "all_planned_seeds_covered_by_initial_range": True, "bounds": bounds,
            "generated_trace_validation": "pending_W1_preflight"}


def resource_estimates(entry: dict, hardware: dict) -> dict:
    data = entry["label_data"]
    trajectories = sum(map(len, data["split_seeds"].values()))
    channels = sum(MODEL_CHANNELS) * len(entry["input_branches"])
    anchors = len(range(199, data["slots"], data["stride"]))
    features = trajectories * data["slots"] * channels * 4 * 4
    labels = trajectories * anchors * channels * 4
    per_cell = entry["storage"]["working_set_estimate_bytes_per_link_slot"]
    label_peak = (data["slots"] + data["future_slots"]) * 15 * 45 * per_cell
    rl_peak = entry["rl_budget"]["train_slots"] * 30 * 45 * per_cell
    chunk = (entry["storage"]["chunk_slots"] + 200 + 100) * 50 * 40 * per_cell
    replay_arrays = entry["rl_common"]["replay_capacity"] * (2 * (375 + 128) * 4 + 2 * 91 + 48)
    occ = entry["occupancy_training"]
    occupancy_arrays = len(occ["regimes"]) * sum(map(len, occ["split_seeds"].values())) * (occ["formal_slots"] + 1) * occ["training_channels"] * 4
    return {"method": "shape_based_estimates_not_measured_peaks", "features_bytes": features,
            "occupancy_array_bytes": occupancy_arrays,
            "all_dataset_array_lower_bound_bytes": features + labels + occupancy_arrays,
            "label_bytes": labels, "dataset_array_lower_bound_bytes": features + labels,
            "unchunked_label_working_upper_bytes": label_peak, "unchunked_rl_working_upper_bytes": rl_peak,
            "chunk_physics_working_upper_bytes": chunk, "largest_esn_replay_array_estimate_bytes": replay_arrays,
            "python_replay_allowance_bytes": 2 * replay_arrays,
            "requires_stateful_chunked_physics": True, "chunk_equivalence_validation": "not_run",
            "disk_reserve_bytes": entry["storage"]["disk_reserve_bytes"],
            "observed_disk_free_bytes": hardware["workspace_disk"]["free_bytes"],
            "disk_reserve_available": hardware["workspace_disk"]["free_bytes"] >= entry["storage"]["disk_reserve_bytes"],
            "observed_ram_available_bytes": hardware["ram"]["available_bytes"],
            "available_ram_sufficient_for_estimated_chunk_and_replay":
                hardware["ram"]["available_bytes"] >= chunk + 2 * replay_arrays + entry["storage"]["ram_reserve_bytes"],
            "runtime_peak_and_trace_storage_validation": "pending_preflight"}


def source_files(config_path: Path, entry: dict) -> tuple[dict, dict]:
    own = list((ROOT / "src/cvn_rl/experiments/r5c5_v1").glob("*.py"))
    own += [config_path, ROOT / "scripts/r5c5_scalability_v1.py", ROOT / "requirements-r5c5.txt",
            ROOT / "revision_round2/review_comments/action_plans/r5c5/design/experiment_contract.md",
            ROOT / "revision_round2/review_comments/action_plans/r5c5/design/implementation_plan.md"]
    shared = [ROOT / rel for rel in SHARED_DEPENDENCIES]
    model_files = [ROOT / entry["occupancy"][key] for key in ("model_path", "metadata_path")]
    for path in own + shared + model_files:
        if not path.is_file() or not path.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError(f"missing or external dependency: {path}")
    all_hashes = {path.relative_to(ROOT).as_posix(): file_hash(path) for path in own + shared + model_files}
    protected = {path.relative_to(ROOT).as_posix(): file_hash(path) for path in shared + model_files}
    return dict(sorted(all_hashes.items())), dict(sorted(protected.items()))


def resolve(config_path: Path | str, hardware: dict, *, scope: str | None = None, out: str | None = None) -> dict:
    config_path = (ROOT / config_path).resolve()
    entry = copy.deepcopy(read_json(config_path))
    if scope is not None:
        entry["execution_scope"] = scope
        if scope == "pilot" and out is None:
            entry["output_root"] = "tmp/r5c5_preflight_v1"
    if out is not None:
        entry["output_root"] = out
    physical = validate_entry(entry)
    model = (ROOT / entry["occupancy"]["model_path"]).resolve()
    meta = read_json(ROOT / entry["occupancy"]["metadata_path"])
    if file_hash(model) != entry["occupancy"]["expected_sha256"] or meta.get("model_sha256") != file_hash(model):
        raise ValueError("occupancy model hash mismatch")
    for key, expected in {"input_size": 1, "output_size": 1, "history_window": 50,
                          "input_source": "bs_true_idle_history", "prediction_horizon_slots": 1,
                          "target_semantics": "idle_probability"}.items():
        if meta.get(key) != expected:
            raise ValueError(f"occupancy metadata mismatch: {key}")
    devices = select_devices(hardware, entry["execution"]["device_requests"])
    sources, protected = source_files(config_path, entry)
    tasks = task_matrix(entry)
    if len({r["task_id"] for r in tasks}) != len(tasks):
        raise ValueError("duplicate task IDs")
    expected_counts = {"formal_dqi_models": 12, "pilot_dqi_models": 12, "formal_rl_tasks": 70,
                       "pilot_rl_tasks": 24, "cross_eval_tasks": 130, "profiling_cases": 9,
                       "formal_occupancy_models": 1, "pilot_occupancy_models": 1}
    if counts(tasks) != expected_counts:
        raise ValueError("task matrix differs from contract")
    geometry = geometry_envelope(entry)
    resources = resource_estimates(entry, hardware)
    if not resources["disk_reserve_available"]:
        raise ValueError("configured disk reserve unavailable; do not silently shrink scientific budgets")
    value = {"entry": entry, "physical_manifest": physical, "conditions": conditions(entry),
             "profiling_cases": profile_cases(entry), "stack_delay_cases": stack_delay_cases(entry),
             "tasks": tasks, "task_counts": counts(tasks),
             "schemas": {f"M{m:02}": state_spec(m) for m in MODEL_CHANNELS}, "devices": devices,
             "hardware_identity": hardware_identity(hardware), "source_hashes": sources,
             "protected_hashes": protected, "geometry_envelope": geometry,
             "implementation_stage": IMPLEMENTATION_STAGE, "preflight_passed": False}
    # Mutable observations are deliberately outside protocol identity.
    value["protocol_hash"] = digest(value)
    value["hardware_observation"] = hardware
    value["resource_estimates"] = resources
    value["resolved_at_utc"] = datetime.now(timezone.utc).isoformat()
    return value


def verify_protected(snapshot: dict) -> None:
    changed = [rel for rel, expected in snapshot.items()
               if not (ROOT / rel).is_file() or file_hash(ROOT / rel) != expected]
    if changed:
        raise ValueError(f"protected dependencies changed: {changed}")


def _write(path: Path, data: str, root: Path) -> None:
    path = path.resolve()
    if not path.is_relative_to(root.resolve()) or not root.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("write escaped isolated workspace root")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("write path changed after directory creation")
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.partial")
    try:
        temporary.write_text(data, encoding="utf-8")
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_json(path: Path, value: dict, root: Path) -> None:
    _write(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", root)


def write_csv(path: Path, rows: list[dict], root: Path) -> None:
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    _write(path, handle.getvalue(), root)


METADATA_FILES = {"resolved_protocol.json", "source_manifest.json", "hardware_manifest.json",
                  "dependency_snapshot.json", "resource_estimates.json", "geometry_envelope.json",
                  "state_schemas.json", "conditions.csv", "profiling_cases.csv", "stack_delay_cases.csv", "model_specs.csv",
                  "task_matrix.csv", "w0_validation.json"}


def save_resolution(value: dict, *, refresh_unfrozen: bool = False) -> Path:
    root = output_root(value["entry"])
    old_file = root / "resolved_protocol.json"
    if (root / "dependency_snapshot.json").exists():
        verify_protected(read_json(root / "dependency_snapshot.json")["files"])
    if root.exists() and old_file.exists() and any(p.name not in METADATA_FILES or not p.is_file() for p in root.iterdir()):
        raise ValueError("W0 metadata locked after science/freeze artifacts exist; no identity refresh or rewrite")
    if old_file.exists() and read_json(old_file)["protocol_hash"] != value["protocol_hash"]:
        if not refresh_unfrozen or any(p.name not in METADATA_FILES or not p.is_file() for p in root.iterdir()):
            raise ValueError("different identity: use a new root or explicit metadata-only --refresh-unfrozen")
    elif root.exists() and not old_file.exists() and any(root.iterdir()):
        raise ValueError("nonempty root without R5-C5 identity; refusing to adopt it")
    write_json(root / "resolved_protocol.json", value, root)
    write_json(root / "source_manifest.json", {"files": value["source_hashes"]}, root)
    write_json(root / "hardware_manifest.json", value["hardware_observation"] | {"devices": value["devices"]}, root)
    if not (root / "dependency_snapshot.json").exists():
        write_json(root / "dependency_snapshot.json", {"files": value["protected_hashes"],
                   "scope": "listed_shared_dependencies_and_occupancy_files_only"}, root)
    write_json(root / "resource_estimates.json", value["resource_estimates"], root)
    write_json(root / "geometry_envelope.json", value["geometry_envelope"], root)
    write_json(root / "state_schemas.json", value["schemas"], root)
    write_csv(root / "conditions.csv", value["conditions"], root)
    write_csv(root / "stack_delay_cases.csv", value["stack_delay_cases"], root)
    write_csv(root / "profiling_cases.csv", value["profiling_cases"], root)
    write_csv(root / "task_matrix.csv", value["tasks"], root)
    models = [{"model_id": f"{branch}_M{m:02}", "input_branch": branch, "kind": "dqi", "channels": m, "input_dim": 4 * m,
               "output_dim": m, "history_slots": 200, "online_batch": 1,
               "action": "train_matched_branch_model", "formal_checkpoint": "not_created"}
              for branch in value["entry"]["input_branches"] for m in MODEL_CHANNELS]
    models.append({"model_id": "shared_markov_h1", "input_branch": "bs_local", "kind": "occupancy",
        "channels": "shared", "input_dim": 1, "output_dim": 1, "history_slots": 50, "online_batch": "M",
        "action": "train_matched_fixed_markov", "formal_checkpoint": "not_created"})
    write_csv(root / "model_specs.csv", models, root)
    write_json(root / "w0_validation.json", {"level": "W0_only", "w0_checks_passed": True,
               "preflight_passed": False, "protocol_hash": value["protocol_hash"],
               "task_counts": value["task_counts"], "devices": value["devices"],
               "checks": ["strict_config", "matrix_counts", "state_dimensions", "occupancy_file_and_metadata_hash",
                          "device_selection", "analytic_geometry_envelope", "disk_reserve", "isolated_writes"],
               "not_run": ["stateful_chunk_equivalence", "predictor_training", "online_model_loading",
                           "clock_mac_environment", "timing_budgets", "formal_training", "scientific_preflight"]}, root)
    return root


def status(root: Path) -> dict:
    value = read_json(root / "resolved_protocol.json")
    if output_root(value["entry"]) != root.resolve():
        raise ValueError("root and recorded identity disagree")
    return {"root": str(root.resolve()), "implementation_stage": IMPLEMENTATION_STAGE,
            "protocol_hash": value["protocol_hash"], "planned": value["task_counts"],
            "formal_training_started": False, "preflight_passed": False,
            "next": "W7 remaining controller/freeze/monitor/resume, forecast-age/backlog and scientific preflight; formal budgets require recalibration"}
