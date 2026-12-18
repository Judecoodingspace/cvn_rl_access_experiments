#!/usr/bin/env python3
"""R5-C7 (v2): Matched underlay-utilization & goodput comparison of VT-PU protection schemes.

Compares a 2x2 factorial of underlay protection rules on the exact Section V-H stack
(ServiceEnv + C_reassign + C3_combined OL posterior review + calibrated age-binned margins):
  1. age_service    : Age-binned kappa(age) + service-threshold UL admission (3200 b)
  2. fixed_service  : Fixed kappa (11.8592) + service-threshold UL admission (3200 b)
  3. age_power0p2   : Age-binned kappa(age) + static power-cap UL mask (cap > 0.2 P_max)
  4. fixed_power0p2 : Fixed kappa (11.8592) + static power-cap UL mask (cap > 0.2 P_max)

Three physical regimes (60 km/h, N=M=10, T_slot=1 ms, 500 warmup + 5000 scored slots):
  1. mixed_age_uncertainty          : 50% fresh Reference (0..99 ms) + 50% stale Joint (100..199 ms), 0 dB bias
  2. stale_block_gain_bias_minus6db : same 50%/50% mixed-age blocks with -6 dB gain bias on STALE blocks ONLY
                                      (breaks global scalar-lambda symmetry)
  3. global_minus6db_bias_check     : uniform -6 dB bias check at lambda in {1.0, 4.0} (spike & 4x recovery check)

Matched-utilization lambda* is solved out-of-sample on disjoint calibration-matching traces
(formal: 780101..780104; pilot: 789101..789104), frozen, and evaluated on independent held-out
traces (formal: 700100..700504; pilot: 790100..790201) with explicit pre-declared acceptance
and common-support gates.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

EXP_REPO = Path(r"D:\Publishingpaper\Master_2ndpoint\cvn_rl_access_experiments")
SRC_DIR = EXP_REPO / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cvn_rl.agents.shared_multi import create_shared_agent
from cvn_rl.experiments.r5c2_v2.environment import environment_config
from cvn_rl.experiments.r5c2_v2.guidance import fill_dqi
from cvn_rl.experiments.r5c2_v2.predictor import FrozenDQIV2
from cvn_rl.experiments.r5c2_v2.protocol import file_hash, read_json
from cvn_rl.experiments.vt_pu_joint_protection_pilot_v1.environment import trace_with_cap
from cvn_rl.experiments.vt_pu_joint_protection_pilot_v1.protection import (
    age_margins,
    calibrated_bundle,
    effective_report_age,
)
from cvn_rl.experiments.vt_pu_recovery_pilot_v1.theta import causal_markov_theta, replace_theta
from cvn_rl.experiments.vt_pu_robustness_v1.policies import state_hash
from cvn_rl.experiments.vt_pu_service_training_v1.environment import ServiceEnv, ServiceMetrics
from cvn_rl.simulation.revision_physics import PhysicalBundle, generate
from cvn_rl.simulation.revision_physics_spec import digest
from cvn_rl.simulation.revision_scenarios import scenario_entry

# --- Frozen Round 2 Reference Constants (exact Section V-H stack) ---
PROTOCOL_VERSION = "r5c7_matched_protection_v2"
R5C2_CONFIG_PATH = EXP_REPO / "configs" / "r2_r05c02_dqi_sensitivity_v2.json"
R5C2_ROOT = EXP_REPO / "results" / "revision_round2" / "r2_r05c02_dqi_sensitivity_v2"
CALIBRATION_PATH = (
    EXP_REPO
    / "results"
    / "revision_round2"
    / "r2_r02c01_r05c03_vt_pu_joint_protection_pilot_v1"
    / "calibration_frozen.json"
)
EXPECTED_CALIBRATION_HASH = "f820d44c50a71bfc7fb3b2811b4ca4b7aeee08a399cbc39d063bcd9b5e3c978c"
RAW_LINK_Q95_MBPS = 49.74780576532864
SERVICE_MIN_BITS = 3200.0
WARMUP_SLOTS = 500
SCORED_SLOTS = 5000
TOTAL_EVAL_SLOTS = WARMUP_SLOTS + SCORED_SLOTS  # 5500
TRAIN_EPISODE_SLOTS = 5000

# Pre-declared matching & common-support gates (frozen BEFORE formal execution)
CAL_REL_TOL = 0.02          # <= 2% relative utilization error on calibration-matching pool
EVAL_MEAN_REL_TOL = 0.10    # <= 10% held-out mean relative utilization error vs anchor
EVAL_SEED_REL_TOL = 0.25    # <= 25% per-seed relative utilization error vs anchor (blocks opposite-sign masking)
MIN_SEED_UL_TX = 200        # minimum UL transmissions per policy seed for valid conditional-rate support

SCHEMES: dict[str, dict[str, str]] = {
    "age_service": {"margin_rule": "age_binned", "admission": "service_3200b"},
    "fixed_service": {"margin_rule": "fixed", "admission": "service_3200b"},
    "age_power0p2": {"margin_rule": "age_binned", "admission": "power_0p2"},
    "fixed_power0p2": {"margin_rule": "fixed", "admission": "power_0p2"},
}

ADMISSIONS = ("service_3200b", "power_0p2")

REGIMES: dict[str, dict[str, Any]] = {
    "mixed_age_uncertainty": {
        "gain_bias_db": 0.0,
        "gain_bias_scope": "none",
        "run_matched": True,
        "anchor_lambda": 1.0,
        "init_bracket": (0.5, 4.0),
        "age_lambdas": [0.5, 1.0, 2.0, 4.0],
        "fixed_lambdas": [0.5, 1.0, 2.0, 4.0, 6.0],
        "pilot_age_lambdas": [0.5, 1.0, 2.0],
        "pilot_fixed_lambdas": [0.5, 1.0, 2.0, 4.0],
    },
    "stale_block_gain_bias_minus6db": {
        "gain_bias_db": -6.0,
        "gain_bias_scope": "stale_only",
        "run_matched": True,
        "anchor_lambda": 2.0,
        "init_bracket": (1.0, 8.0),
        "age_lambdas": [1.0, 2.0, 4.0],
        "fixed_lambdas": [1.0, 2.0, 4.0, 8.0, 12.0],
        "pilot_age_lambdas": [1.0, 2.0, 4.0],
        "pilot_fixed_lambdas": [1.0, 2.0, 4.0, 8.0],
    },
    "global_minus6db_bias_check": {
        "gain_bias_db": -6.0,
        "gain_bias_scope": "all",
        "run_matched": False,
        "anchor_lambda": 4.0,
        "check_points": [
            ("age_service", 1.0),
            ("age_service", 4.0),
            ("fixed_service", 1.0),
            ("fixed_service", 4.0),
            ("fixed_power0p2", 1.0),
        ],
    },
}

# Exact 50%/50% fresh/stale scored blocks on 10-slot cap boundaries:
# Warmup [0..500): fresh; Scored [500..1750): fresh; [1750..3000): stale;
# [3000..4250): fresh; [4250..5500): stale.
STALE_BLOCKS = ((1750, 3000), (4250, 5500))
VT_PU_DIFF_KEYS = (
    "gain_pu_true",
    "reported_position_m",
    "cam_source_slot",
    "gain_pu_estimated",
    "cap_mw",
    "power_cap",
)


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def eval_seed_for(policy_seed: int, ep: int, mode: str) -> int:
    if mode == "formal":
        return 700000 + policy_seed * 100 + ep
    return 790000 + (policy_seed - 900) * 100 + ep


def train_trace_seeds_for(mode: str) -> list[int]:
    if mode == "formal":
        return list(range(794101, 794107))  # 6 x 5000 = 30000 slots
    return [799101, 799102]  # 2 x 5000 = 10000 slots


def match_cal_seeds_for(mode: str) -> list[int]:
    if mode == "formal":
        return [780101, 780102, 780103, 780104]  # 4 independent calibration traces
    return [789101, 789102, 789103, 789104]


def load_base_entry_and_calibration(torch_threads: int | None = None) -> tuple[dict[str, Any], dict[str, Any], FrozenDQIV2, str]:
    entry = read_json(R5C2_CONFIG_PATH)
    cal_doc = read_json(CALIBRATION_PATH)
    params = cal_doc["parameters"]
    if params["parameter_hash"] != EXPECTED_CALIBRATION_HASH:
        raise ValueError(f"Calibration hash mismatch: {params['parameter_hash']}")

    model_idx = read_json(R5C2_ROOT / "model_index.json")
    t00 = model_idx["T00"]
    if file_hash(t00["model_path"]) != t00["model_sha256"]:
        raise ValueError("Frozen T00 model SHA mismatch")
    pre = read_json(R5C2_ROOT / "data" / "preprocessing.json")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.environ["CVN_RL_DEVICE"] = device
    torch.set_num_threads(int(torch_threads if torch_threads is not None else entry.get("torch_threads", 4)))
    predictor = FrozenDQIV2(t00["model_path"], t00["identity"], pre, device)
    return entry, params, predictor, device


def reference_entry(entry: dict[str, Any]) -> dict[str, Any]:
    return scenario_entry(
        entry,
        {
            "physics": {
                "speed_kmh": 60.0,
                "position_error_distribution": "uniform",
                "position_error_std_m": 0.0,
                "additional_report_delay_slots": 0,
                "estimated_gain_bias_db": 0.0,
            }
        },
    )


def joint_entry(entry: dict[str, Any]) -> dict[str, Any]:
    return scenario_entry(
        entry,
        {
            "physics": {
                "speed_kmh": 60.0,
                "position_error_distribution": "uniform",
                "position_error_std_m": 20.0,
                "additional_report_delay_slots": 100,
                "estimated_gain_bias_db": 0.0,
                "link_overrides": {
                    "vt_pu": {
                        "shadow_sigma_db": 6.0,
                        "small_scale_fading": "rayleigh",
                    }
                },
            }
        },
    )


def build_mixed_age_bundle(
    entry: dict[str, Any],
    seed: int,
    slots: int,
    gain_bias_db: float = 0.0,
    gain_bias_scope: str = "none",
) -> tuple[PhysicalBundle, PhysicalBundle]:
    """Generate paired Reference and Joint bundles on the same seed and splice cleanly on 10-slot boundaries."""
    if gain_bias_scope not in ("none", "all", "stale_only"):
        raise ValueError(f"Unsupported gain_bias_scope: {gain_bias_scope}")

    b_ref = generate(reference_entry(entry), seed, slots, 10, "r5c7_ref")
    b_jnt = generate(joint_entry(entry), seed, slots, 10, "r5c7_joint")

    for k in b_ref.arrays:
        if k not in VT_PU_DIFF_KEYS:
            np.testing.assert_array_equal(
                b_ref.arrays[k], b_jnt.arrays[k], err_msg=f"Non-VT-PU array diverged: {k}"
            )

    arrays = {k: v.copy() for k, v in b_ref.arrays.items()}
    stale_mask = np.zeros(slots, dtype=bool)
    for start, end in STALE_BLOCKS:
        if start % 10 != 0 or end % 10 != 0:
            raise AssertionError("Stale block boundaries must align to cap_update_slots=10")
        stale_mask[start:end] = True
        for k in VT_PU_DIFF_KEYS:
            arrays[k][start:end] = b_jnt.arrays[k][start:end]

    if gain_bias_scope != "none" and gain_bias_db != 0.0:
        scale = float(10.0 ** (gain_bias_db / 10.0))
        if gain_bias_scope == "all":
            arrays["gain_pu_estimated"] = arrays["gain_pu_estimated"] * scale
        elif gain_bias_scope == "stale_only":
            est = arrays["gain_pu_estimated"].copy()
            est[stale_mask] = est[stale_mask] * scale
            arrays["gain_pu_estimated"] = est
        arrays["cap_mw"] = np.minimum(
            float(entry["physics"]["p_max_mw"]),
            arrays["pu_tolerance_mw"][:, None, :]
            / (float(entry["physics"]["protection_margin"]) * arrays["gain_pu_estimated"]),
        )
        arrays["power_cap"] = arrays["cap_mw"] / float(entry["physics"]["p_max_mw"])

    eff_age = effective_report_age(arrays, slots)
    scored_fresh = ~stale_mask[WARMUP_SLOTS:]
    scored_stale = stale_mask[WARMUP_SLOTS:]
    if int(scored_fresh.sum()) != SCORED_SLOTS // 2 or int(scored_stale.sum()) != SCORED_SLOTS // 2:
        raise AssertionError("Scored fresh/stale split is not exactly 50%/50%")
    if np.any(eff_age[WARMUP_SLOTS:][scored_fresh] >= 100.0):
        raise AssertionError("Fresh scored slots exceeded 100 ms report age")
    if np.any(eff_age[WARMUP_SLOTS:][scored_stale] < 100.0) or np.any(eff_age[WARMUP_SLOTS:][scored_stale] >= 200.0):
        raise AssertionError("Stale scored slots outside [100, 199] ms report age")

    spec = digest(
        {
            "parent_ref": b_ref.spec_hash,
            "parent_joint": b_jnt.spec_hash,
            "stale_blocks": list(STALE_BLOCKS),
            "gain_bias_db": float(gain_bias_db),
            "gain_bias_scope": gain_bias_scope,
        }
    )
    return PhysicalBundle(arrays, slots, 0, seed, f"r5c7_{gain_bias_scope}_{gain_bias_db}", spec), b_ref


def apply_margin_schedule(
    bundle: PhysicalBundle,
    params: dict[str, Any],
    margin_rule: str,
    lam: float,
) -> tuple[PhysicalBundle, np.ndarray]:
    if not np.isfinite(lam) or lam <= 0.0:
        raise ValueError(f"Positive finite lambda required, got {lam}")
    a = bundle.arrays
    p_max = float(params["p_max_mw"])
    if margin_rule == "age_binned":
        base_margins = age_margins(effective_report_age(a, bundle.slots), params)
        margins = base_margins * float(lam)
    elif margin_rule == "fixed":
        fixed_base = float(params["age_margins"][0])
        margins = np.full(bundle.slots, fixed_base * float(lam), dtype=float)
    else:
        raise ValueError(f"Unknown margin_rule: {margin_rule}")

    cap = np.minimum(p_max, a["pu_tolerance_mw"][:, None, :] / (margins[:, None, None] * a["gain_pu_estimated"]))
    for tick in range(0, bundle.slots, 10):
        block = cap[tick : min(tick + 10, bundle.slots)]
        if not np.all(block == block[0:1]):
            raise AssertionError(f"cap_mw changed inside 10-slot tick starting at {tick}")

    arrays = {**a, "cap_mw": cap, "power_cap": cap / p_max}
    ident = digest({"parent": bundle.spec_hash, "rule": margin_rule, "lambda": float(lam)})
    return PhysicalBundle(arrays, bundle.slots, 0, bundle.seed, bundle.split, ident), margins


def prepare_base_trace(
    bundle: PhysicalBundle,
    entry: dict[str, Any],
    predictor: FrozenDQIV2,
) -> Any:
    tr = bundle.trace()
    fill_dqi(bundle, tr, predictor, 10, {"scale": 1.0, "rule": "exp"}, entry)
    tr = replace_theta(
        tr,
        causal_markov_theta(tr.occupancy, float(entry["traffic"]["p01"]), float(entry["traffic"]["p10"]), 1, start_slot=50),
        {"source": "P2_causal_markov"},
    )
    return tr


def make_service_env(
    entry: dict[str, Any],
    trace: Any,
    bundle: PhysicalBundle,
    params: dict[str, Any],
    margins: np.ndarray,
    admission: str,
    warmup: int,
) -> ServiceEnv:
    cfg = environment_config(entry, False, RAW_LINK_Q95_MBPS)
    cfg["action_mask_thresholds"].update(
        underlay_power_cap_min=0.2 if admission == "power_0p2" else 0.0,
        overlay_theta_min=0.5,
        underlay_theta_min=None,
    )
    bandwidth = np.resize(entry["physics"]["bandwidth_mhz"], trace.num_channels)
    return ServiceEnv(trace, cfg, bundle, warmup, bandwidth, params, margins, admission, SERVICE_MIN_BITS)


def save_policy_ckpt(path: Path, agent: Any, meta: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fhash = state_hash(agent)
    payload = {
        "q_state": {k: v.detach().cpu() for k, v in agent.q_net.state_dict().items()},
        "target_state": {k: v.detach().cpu() for k, v in agent.target_net.state_dict().items()},
        "win": torch.as_tensor(agent.win, dtype=torch.float32).cpu(),
        "wres": torch.as_tensor(agent.wres, dtype=torch.float32).cpu(),
        "input_dim": int(agent.input_dim),
        "frozen_parameter_hash": fhash,
        "meta": meta,
    }
    tmp = path.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return fhash


def load_policy_ckpt(path: Path, entry: dict[str, Any], policy_seed: int) -> tuple[Any, dict[str, Any], str]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    agent = create_shared_agent(entry["agent"], 10, 10, policy_seed, entry["agent_settings"])
    agent._ensure_initialized(np.zeros((10, int(payload["input_dim"])), dtype=np.float32))
    agent.q_net.load_state_dict(payload["q_state"], strict=True)
    agent.target_net.load_state_dict(payload["target_state"], strict=True)
    agent.win = payload["win"].detach().cpu().numpy().astype(np.float32, copy=True)
    agent.wres = payload["wres"].detach().cpu().numpy().astype(np.float32, copy=True)
    agent.set_eval_mode(True)
    agent.q_net.eval()
    agent.target_net.eval()
    agent.reset_episode()
    fhash = state_hash(agent)
    if fhash != payload["frozen_parameter_hash"]:
        raise AssertionError(f"Checkpoint reload hash mismatch for {path}")
    return agent, payload["meta"], fhash


def train_or_load_policy(
    admission: str,
    policy_seed: int,
    train_cases: list[tuple[PhysicalBundle, Any, np.ndarray]],
    entry: dict[str, Any],
    params: dict[str, Any],
    ckpt_dir: Path,
    mode: str,
    device: str,
    resume: bool,
) -> tuple[Any, float, str]:
    ckpt_path = ckpt_dir / f"{admission}__s{policy_seed}.pt"
    expected_train_slots = len(train_cases) * TRAIN_EPISODE_SLOTS
    expected_meta = {
        "protocol_version": PROTOCOL_VERSION,
        "admission": admission,
        "policy_seed": int(policy_seed),
        "mode": mode,
        "train_slots": int(expected_train_slots),
        "train_trace_seeds": [int(b.seed) for b, _, _ in train_cases],
        "cqi_ref_mbps": float(RAW_LINK_Q95_MBPS),
        "service_min_bits": float(SERVICE_MIN_BITS),
        "calibration_hash": params["parameter_hash"],
        "device": device,
    }
    if resume and ckpt_path.exists():
        agent, meta, fhash = load_policy_ckpt(ckpt_path, entry, policy_seed)
        if all(meta.get(k) == v for k, v in expected_meta.items()):
            return agent, float(meta.get("train_seconds", 0.0)), fhash

    t0 = time.perf_counter()
    agent = create_shared_agent(entry["agent"], 10, 10, policy_seed, entry["agent_settings"])
    agent.set_eval_mode(False)
    for b, tr, margins in train_cases:
        env = make_service_env(entry, tr, b, params, margins, admission, warmup=0)
        obs, infos = env.reset()
        agent.reset_episode()
        agent._ensure_initialized(obs)
        if np.any(agent.reservoir_states):
            raise AssertionError("ESN reservoir did not reset cleanly")
        for _ in range(b.slots):
            actions = agent.select_actions(obs, infos)
            nxt, reward, done, _ = env.step(actions)
            ni = env.agent_infos()
            agent.observe_batch(obs, actions, reward, nxt, done, infos, ni)
            obs, infos = nxt, ni
        if not done:
            raise AssertionError("Training episode did not terminate at expected slot budget")
    train_sec = time.perf_counter() - t0
    expected_meta["train_seconds"] = float(train_sec)
    save_policy_ckpt(ckpt_path, agent, expected_meta)
    reloaded, _, fhash = load_policy_ckpt(ckpt_path, entry, policy_seed)
    return reloaded, float(train_sec), fhash


def evaluate_single_episode(
    agent: Any,
    base_bundle: PhysicalBundle,
    base_trace: Any,
    entry: dict[str, Any],
    params: dict[str, Any],
    scheme_name: str,
    lam: float,
) -> dict[str, Any]:
    spec = SCHEMES[scheme_name]
    b_mod, margins = apply_margin_schedule(base_bundle, params, spec["margin_rule"], lam)
    tr_mod = trace_with_cap(base_trace, b_mod)
    env = make_service_env(entry, tr_mod, b_mod, params, margins, spec["admission"], warmup=WARMUP_SLOTS)

    obs, infos = env.reset()
    agent.reset_episode()
    agent.set_eval_mode(True)
    before_hash = state_hash(agent)
    counter = ServiceMetrics()
    carry = 0
    carry_bits = np.zeros(base_bundle.arrays["arrivals"].shape[1], dtype=float)

    for t in range(b_mod.slots):
        if t == WARMUP_SLOTS:
            carry = sum(sum(p[1] < WARMUP_SLOTS for p in q) for q in env.queues)
            carry_bits = np.array([sum(p[0] for p in q if p[1] < WARMUP_SLOTS) for q in env.queues], dtype=float)
        backlog = np.array([bool(q) for q in env.queues])
        actions = agent.select_actions(obs, infos)
        nxt, reward, _, record = env.step(actions)
        if t >= WARMUP_SLOTS:
            counter.add(env, obs, infos, actions, reward, record, backlog)
        obs, infos = nxt, env.agent_infos()

    r = counter.metrics()
    carryout = sum(len(q) for q in env.queues)
    ledger_ok = bool(r["generated_packets"] + carry == r["dropped_packets"] + r["completed_packets"] + carryout)
    pending = np.array([sum(p[0] for p in q) for q in env.queues], dtype=float)
    v = counter.vehicle
    residual = v["arrivals"] * 32000.0 + carry_bits - v["drops"] * 32000.0 - v["served_bits"] - pending
    bit_ok = bool(np.max(np.abs(residual)) < 1e-4)
    frozen_ok = bool(state_hash(agent) == before_hash)
    ol_ok = bool(
        r["ol_reviewed_transmissions"] == r["overlay_transmissions"]
        and r["review_report_count"] > 0
        and (r["selected_ol_mean_busy_posterior"] is None or r["selected_ol_mean_busy_posterior"] <= 0.005 + 1e-12)
    )
    if not (ledger_ok and bit_ok and frozen_ok and ol_ok):
        raise AssertionError(
            f"Episode invariant failure: ledger={ledger_ok}, bit={bit_ok}, frozen={frozen_ok}, ol={ol_ok}"
        )

    scored_sec = SCORED_SLOTS * 0.001
    n_vt = 10
    vt_slots = n_vt * SCORED_SLOTS
    ul_tx = int(r["underlay_transmissions"])
    ol_tx = int(r["overlay_transmissions"])
    tot_tx = int(r["transmission_count"])
    busy_ch = int(r["busy_channel_slots"])
    ul_act_ch = int(r["ul_active_channel_slots"])
    ul_viol = int(r["ul_interference_count"])
    ol_viol = int(r["ol_interference_count"])
    pu_viol = int(r["pu_interference_count"])
    if pu_viol != ul_viol + ol_viol:
        raise AssertionError("PU violation count decomposition mismatch")

    return {
        "eval_seed": int(base_bundle.seed),
        "per_vt_goodput_mbps": float(r["served_bits"] / scored_sec / 1e6 / n_vt),
        "underlay_goodput_mbps": float(r["underlay_served_bits"] / scored_sec / 1e6 / n_vt),
        "overlay_goodput_mbps": float(r["overlay_served_bits"] / scored_sec / 1e6 / n_vt),
        "plr": float(r["plr"]),
        "underlay_utilization": float(ul_tx / vt_slots),
        "underlay_tx_share": float(ul_tx / tot_tx) if tot_tx else 0.0,
        "ul_tx_count": ul_tx,
        "ol_tx_count": ol_tx,
        "total_tx_count": tot_tx,
        "busy_channel_slots": busy_ch,
        "ul_active_channel_slots": ul_act_ch,
        "pu_interference_count": pu_viol,
        "ul_interference_count": ul_viol,
        "ol_interference_count": ol_viol,
        "pu_active_interference_rate": float(pu_viol / busy_ch) if busy_ch else None,
        "ul_pu_active_interference_rate": float(ul_viol / busy_ch) if busy_ch else None,
        "ol_pu_active_interference_rate": float(ol_viol / busy_ch) if busy_ch else None,
        "underlay_interference_rate": float(ul_viol / ul_tx) if ul_tx else None,
        "underlay_active_interference_rate": float(ul_viol / ul_act_ch) if ul_act_ch else None,
        "mean_margin": float(r["mean_margin"]),
        "mean_ul_selected_margin": float(r["mean_ul_selected_margin"]) if r["mean_ul_selected_margin"] is not None else None,
        "ledger_ok": ledger_ok,
        "bit_ok": bit_ok,
        "frozen_ok": frozen_ok,
        "ol_ok": ol_ok,
    }


def aggregate_episodes(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    def mean_valid(key: str) -> float | None:
        vals = [float(e[key]) for e in episodes if e[key] is not None and np.isfinite(e[key])]
        return float(np.mean(vals)) if vals else None

    ul_tx = sum(e["ul_tx_count"] for e in episodes)
    ol_tx = sum(e["ol_tx_count"] for e in episodes)
    tot_tx = sum(e["total_tx_count"] for e in episodes)
    busy_ch = sum(e["busy_channel_slots"] for e in episodes)
    ul_act_ch = sum(e["ul_active_channel_slots"] for e in episodes)
    pu_viol = sum(e["pu_interference_count"] for e in episodes)
    ul_viol = sum(e["ul_interference_count"] for e in episodes)
    ol_viol = sum(e["ol_interference_count"] for e in episodes)

    return {
        "n_episodes": len(episodes),
        "per_vt_goodput_mbps": mean_valid("per_vt_goodput_mbps"),
        "underlay_goodput_mbps": mean_valid("underlay_goodput_mbps"),
        "overlay_goodput_mbps": mean_valid("overlay_goodput_mbps"),
        "plr": mean_valid("plr"),
        "underlay_utilization": mean_valid("underlay_utilization"),
        "underlay_tx_share": float(ul_tx / tot_tx) if tot_tx else 0.0,
        "ul_tx_per_5s": float(ul_tx / len(episodes)),
        "ol_tx_per_5s": float(ol_tx / len(episodes)),
        "pu_active_interference_rate_macro": mean_valid("pu_active_interference_rate"),
        "underlay_interference_rate_macro": mean_valid("underlay_interference_rate"),
        "underlay_active_interference_rate_macro": mean_valid("underlay_active_interference_rate"),
        "pu_active_interference_rate_pooled": float(pu_viol / busy_ch) if busy_ch else None,
        "ul_pu_active_interference_rate_pooled": float(ul_viol / busy_ch) if busy_ch else None,
        "ol_pu_active_interference_rate_pooled": float(ol_viol / busy_ch) if busy_ch else None,
        "underlay_interference_rate_pooled": float(ul_viol / ul_tx) if ul_tx else None,
        "underlay_active_interference_rate_pooled": float(ul_viol / ul_act_ch) if ul_act_ch else None,
        "ul_tx_count": int(ul_tx),
        "ol_tx_count": int(ol_tx),
        "total_tx_count": int(tot_tx),
        "busy_channel_slots": int(busy_ch),
        "ul_active_channel_slots": int(ul_act_ch),
        "pu_interference_count": int(pu_viol),
        "ul_interference_count": int(ul_viol),
        "ol_interference_count": int(ol_viol),
        "mean_margin": mean_valid("mean_margin"),
        "all_ok": all(e["ledger_ok"] and e["bit_ok"] and e["frozen_ok"] and e["ol_ok"] for e in episodes),
    }


def paired_t_summary_valid(
    a_vals: list[float | None],
    b_vals: list[float | None],
    policy_seeds: list[int],
) -> dict[str, Any]:
    """Paired t-interval strictly over finite pairs; never impute zero-exposure NaNs."""
    valid_a: list[float] = []
    valid_b: list[float] = []
    valid_diffs: list[float] = []
    missing_seeds: list[dict[str, Any]] = []

    for s, av, bv in zip(policy_seeds, a_vals, b_vals):
        a_ok = av is not None and np.isfinite(av)
        b_ok = bv is not None and np.isfinite(bv)
        if a_ok and b_ok:
            valid_a.append(float(av))
            valid_b.append(float(bv))
            valid_diffs.append(float(av) - float(bv))
        else:
            missing_seeds.append(
                {
                    "seed": int(s),
                    "reason": (
                        "both_missing"
                        if (not a_ok and not b_ok)
                        else ("anchor_zero_exposure" if not a_ok else "comparator_zero_exposure")
                    ),
                }
            )

    n_total = len(policy_seeds)
    n_valid = len(valid_diffs)
    if n_valid == 0:
        return {
            "n_total": n_total,
            "n_valid": 0,
            "n_missing": n_total,
            "missing_seeds": missing_seeds,
            "age_service_mean": None,
            "comparator_mean": None,
            "diff_mean": None,
            "diff_sd": None,
            "ci95": [None, None],
        }
    mean_d = float(np.mean(valid_diffs))
    if n_valid < 2:
        return {
            "n_total": n_total,
            "n_valid": n_valid,
            "n_missing": n_total - n_valid,
            "missing_seeds": missing_seeds,
            "age_service_mean": float(np.mean(valid_a)),
            "comparator_mean": float(np.mean(valid_b)),
            "diff_mean": mean_d,
            "diff_sd": None,
            "ci95": [None, None],
        }
    sd = float(np.std(valid_diffs, ddof=1))
    t_crit_map = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706, 9: 2.2622}
    t_crit = t_crit_map.get(n_valid - 1, 1.96)
    half = t_crit * sd / math.sqrt(n_valid)
    return {
        "n_total": n_total,
        "n_valid": n_valid,
        "n_missing": n_total - n_valid,
        "missing_seeds": missing_seeds,
        "age_service_mean": float(np.mean(valid_a)),
        "comparator_mean": float(np.mean(valid_b)),
        "diff_mean": mean_d,
        "diff_sd": sd,
        "ci95": [mean_d - half, mean_d + half],
    }


def preflight_invariants(
    entry: dict[str, Any],
    params: dict[str, Any],
    predictor: FrozenDQIV2,
    policy_seeds: list[int],
    eval_episodes: int,
    mode: str,
) -> dict[str, Any]:
    train_seeds = train_trace_seeds_for(mode)
    cal_seeds = match_cal_seeds_for(mode)
    eval_seeds = [eval_seed_for(s, ep, mode) for s in policy_seeds for ep in range(eval_episodes)]

    for label, seq in [
        ("policy_seeds", policy_seeds),
        ("train_seeds", train_seeds),
        ("cal_seeds", cal_seeds),
        ("eval_seeds", eval_seeds),
    ]:
        if len(set(seq)) != len(seq):
            raise AssertionError(f"Duplicate seeds detected in {label}")

    predictor_seeds = set(range(1001, 1021)) | set(range(2001, 2006)) | set(range(3001, 3006))
    round2_vtpu_seeds = (
        set(range(860101, 860126))
        | {881001, 881002}
        | set(range(893101, 893107))
        | set(range(893201, 893204))
        | set(range(894101, 894107))
    )
    round3_other_seeds = {600000 + s * 100 + ep for s in range(1, 6) for ep in range(5)} | {
        690100,
        690101,
        690200,
        690201,
    }
    forbidden = predictor_seeds | round2_vtpu_seeds | round3_other_seeds

    sets = {
        "policy": set(policy_seeds),
        "train": set(train_seeds),
        "cal": set(cal_seeds),
        "eval": set(eval_seeds),
    }
    for name, s in sets.items():
        if name != "policy" and (s & forbidden):
            raise AssertionError(f"Seed overlap with historical pools in {name}: {s & forbidden}")
    if (sets["train"] & sets["cal"]) or (sets["train"] & sets["eval"]) or (sets["cal"] & sets["eval"]):
        raise AssertionError("Overlap among R5-C7 train/cal/eval seeds")

    # Verify mixed-age splice, stale-only -6 dB isolation, and global -6 dB isolation
    test_seed = cal_seeds[0]
    b_clean, _ = build_mixed_age_bundle(entry, test_seed, TOTAL_EVAL_SLOTS, 0.0, "none")
    b_stale_bias, _ = build_mixed_age_bundle(entry, test_seed, TOTAL_EVAL_SLOTS, -6.0, "stale_only")
    b_all_bias, _ = build_mixed_age_bundle(entry, test_seed, TOTAL_EVAL_SLOTS, -6.0, "all")

    stale_mask = np.zeros(TOTAL_EVAL_SLOTS, dtype=bool)
    for st, en in STALE_BLOCKS:
        stale_mask[st:en] = True

    for b_cmp, label in [(b_stale_bias, "stale_only"), (b_all_bias, "all")]:
        for k in b_clean.arrays:
            if k not in ("gain_pu_estimated", "cap_mw", "power_cap"):
                np.testing.assert_array_equal(b_clean.arrays[k], b_cmp.arrays[k], err_msg=f"{label} changed {k}")

    # Stale-only -6 dB: fresh slots strictly unchanged (ratio == 1.0), stale slots strictly scaled by 10^-0.6
    r_stale = b_stale_bias.arrays["gain_pu_estimated"] / b_clean.arrays["gain_pu_estimated"]
    np.testing.assert_allclose(r_stale[~stale_mask], 1.0, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(r_stale[stale_mask], 10.0 ** (-0.6), rtol=1e-12, atol=0.0)
    # Global -6 dB: all slots strictly scaled by 10^-0.6
    r_all = b_all_bias.arrays["gain_pu_estimated"] / b_clean.arrays["gain_pu_estimated"]
    np.testing.assert_allclose(r_all, 10.0 ** (-0.6), rtol=1e-12, atol=0.0)

    # Verify age-binned vs fixed margin schedules & 10-slot cap ticks
    tr_base = prepare_base_trace(b_clean, entry, predictor)
    b_age, m_age = apply_margin_schedule(b_clean, params, "age_binned", 1.0)
    _, m_fix = apply_margin_schedule(b_clean, params, "fixed", 1.0)
    np.testing.assert_allclose(m_age[~stale_mask], params["age_margins"][0], rtol=1e-12)
    np.testing.assert_allclose(m_age[stale_mask], params["age_margins"][1], rtol=1e-12)
    np.testing.assert_allclose(m_fix, params["age_margins"][0], rtol=1e-12)

    # Dynamic 60-slot check of ServiceEnv masks & CQI lock
    env_svc = make_service_env(entry, trace_with_cap(tr_base, b_age), b_age, params, m_age, "service_3200b", WARMUP_SLOTS)
    env_p02 = make_service_env(entry, trace_with_cap(tr_base, b_age), b_age, params, m_age, "power_0p2", WARMUP_SLOTS)
    if env_svc.config["current_cqi_reference_mbps"] != RAW_LINK_Q95_MBPS or env_p02.config["current_cqi_reference_mbps"] != RAW_LINK_Q95_MBPS:
        raise AssertionError("current_cqi_reference_mbps lock failed")
    obs_s, info_s = env_svc.reset()
    obs_p, info_p = env_p02.reset()
    np.testing.assert_array_equal(obs_s, obs_p)
    rng = np.random.default_rng(20261217)
    for _ in range(60):
        common_masks = np.stack([info_s[v]["action_mask"] & info_p[v]["action_mask"] for v in range(10)])
        acts = np.array([int(rng.choice(np.flatnonzero(common_masks[v]))) for v in range(10)], dtype=int)
        obs_s, _, _, _ = env_svc.step(acts)
        obs_p, _, _, _ = env_p02.step(acts)
        info_s = env_svc.agent_infos()
        info_p = env_p02.agent_infos()
        np.testing.assert_allclose(obs_s, obs_p, rtol=0, atol=1e-12)

    return {
        "passed": True,
        "protocol_version": PROTOCOL_VERSION,
        "mode": mode,
        "policy_seeds": policy_seeds,
        "train_trace_seeds": train_seeds,
        "match_cal_seeds": cal_seeds,
        "n_eval_seeds": len(eval_seeds),
        "eval_seed_range": [min(eval_seeds), max(eval_seeds)],
        "cqi_ref_mbps": RAW_LINK_Q95_MBPS,
        "calibration_hash": params["parameter_hash"],
        "fresh_margin_base": float(params["age_margins"][0]),
        "stale_margin_base": float(params["age_margins"][1]),
        "acceptance_gates": {
            "cal_rel_tol": CAL_REL_TOL,
            "eval_mean_rel_tol": EVAL_MEAN_REL_TOL,
            "eval_seed_rel_tol": EVAL_SEED_REL_TOL,
            "min_seed_ul_tx": MIN_SEED_UL_TX,
        },
    }


# --- Per-worker persistent context (bounded memory: only active regime's cal cache kept) ---
_W_CTX: dict[str, Any] = {}


def _worker_init(
    ckpt_dir_str: str,
    policy_seeds: list[int],
    cal_seeds: list[int],
) -> None:
    entry, params, predictor, device = load_base_entry_and_calibration(torch_threads=1)
    ckpt_dir = Path(ckpt_dir_str)
    agents: dict[str, dict[int, Any]] = {adm: {} for adm in ADMISSIONS}
    ckpt_hashes: dict[str, str] = {}
    for adm in ADMISSIONS:
        for s in policy_seeds:
            ag, _, fhash = load_policy_ckpt(ckpt_dir / f"{adm}__s{s}.pt", entry, s)
            agents[adm][s] = ag
            ckpt_hashes[f"{adm}__s{s}"] = fhash
    _W_CTX.update(
        entry=entry,
        params=params,
        predictor=predictor,
        device=device,
        agents=agents,
        ckpt_hashes=ckpt_hashes,
        cal_seeds=cal_seeds,
        active_cal_regime=None,
        cal_trace_cache={},  # seed -> (bundle, trace) for active regime only
    )


def _get_cal_trace(regime_name: str, seed: int) -> tuple[PhysicalBundle, Any]:
    if _W_CTX["active_cal_regime"] != regime_name:
        _W_CTX["cal_trace_cache"].clear()
        _W_CTX["active_cal_regime"] = regime_name
    seed = int(seed)
    if seed not in _W_CTX["cal_trace_cache"]:
        rcfg = REGIMES[regime_name]
        b, _ = build_mixed_age_bundle(
            _W_CTX["entry"],
            seed,
            TOTAL_EVAL_SLOTS,
            gain_bias_db=float(rcfg["gain_bias_db"]),
            gain_bias_scope=str(rcfg["gain_bias_scope"]),
        )
        tr = prepare_base_trace(b, _W_CTX["entry"], _W_CTX["predictor"])
        _W_CTX["cal_trace_cache"][seed] = (b, tr)
    return _W_CTX["cal_trace_cache"][seed]


def _worker_eval_cal_seed(args: tuple[str, str, float, int]) -> dict[str, Any]:
    regime_name, scheme_name, lam, policy_seed = args
    adm = SCHEMES[scheme_name]["admission"]
    ag = _W_CTX["agents"][adm][policy_seed]
    utils: list[float] = []
    ul_txs: list[int] = []
    for cs in _W_CTX["cal_seeds"]:
        b, tr = _get_cal_trace(regime_name, cs)
        ep = evaluate_single_episode(ag, b, tr, _W_CTX["entry"], _W_CTX["params"], scheme_name, lam)
        utils.append(float(ep["underlay_utilization"]))
        ul_txs.append(int(ep["ul_tx_count"]))
    return {
        "policy_seed": int(policy_seed),
        "mean_util": float(np.mean(utils)),
        "total_ul_tx": int(sum(ul_txs)),
    }


def _worker_eval_policy_seed_plan(
    args: tuple[str, int, str, int, list[tuple[str, str, float]], str, bool, str]
) -> list[dict[str, Any]]:
    regime_name, policy_seed, mode, eval_episodes, eval_plan, runs_dir_str, resume, plan_sig = args
    runs_dir = Path(runs_dir_str)
    eval_seeds = [eval_seed_for(policy_seed, ep, mode) for ep in range(eval_episodes)]
    rcfg = REGIMES[regime_name]

    # Build held-out traces for this single policy seed only, then release immediately after finishing!
    traces: list[tuple[PhysicalBundle, Any]] = []
    for es in eval_seeds:
        b, _ = build_mixed_age_bundle(
            _W_CTX["entry"],
            es,
            TOTAL_EVAL_SLOTS,
            gain_bias_db=float(rcfg["gain_bias_db"]),
            gain_bias_scope=str(rcfg["gain_bias_scope"]),
        )
        tr = prepare_base_trace(b, _W_CTX["entry"], _W_CTX["predictor"])
        traces.append((b, tr))

    rows: list[dict[str, Any]] = []
    try:
        for point_kind, scheme_name, lam in eval_plan:
            adm = SCHEMES[scheme_name]["admission"]
            fhash = _W_CTX["ckpt_hashes"][f"{adm}__s{policy_seed}"]
            tag = f"{regime_name}__{point_kind}__{scheme_name}__lam{lam:.4f}"
            run_path = runs_dir / f"{tag}__s{policy_seed}.json"
            run_identity = {
                "protocol_version": PROTOCOL_VERSION,
                "regime": regime_name,
                "point_kind": point_kind,
                "scheme": scheme_name,
                "lambda": float(lam),
                "policy_seed": int(policy_seed),
                "eval_seeds": eval_seeds,
                "checkpoint_hash": fhash,
                "calibration_hash": _W_CTX["params"]["parameter_hash"],
                "plan_signature": plan_sig,
            }
            rec = None
            if resume and run_path.exists():
                cand = read_json(run_path)
                if cand.get("run_identity") == run_identity:
                    rec = cand
            if rec is None:
                ag = _W_CTX["agents"][adm][policy_seed]
                eps = [
                    evaluate_single_episode(ag, b, tr, _W_CTX["entry"], _W_CTX["params"], scheme_name, lam)
                    for b, tr in traces
                ]
                agg = aggregate_episodes(eps)
                rec = {
                    "run_identity": run_identity,
                    "regime": regime_name,
                    "point_kind": point_kind,
                    "scheme": scheme_name,
                    "margin_rule": SCHEMES[scheme_name]["margin_rule"],
                    "admission": adm,
                    "lambda": float(lam),
                    "policy_seed": int(policy_seed),
                    **agg,
                    "episodes": eps,
                }
                save_json(run_path, rec)
            rows.append({k: v for k, v in rec.items() if k not in ("episodes", "run_identity")})
    finally:
        traces.clear()
        _W_CTX["cal_trace_cache"].clear()
        _W_CTX["active_cal_regime"] = None
    return rows


def solve_matched_lambda_parallel(
    pool: ProcessPoolExecutor,
    regime_name: str,
    target_util: float,
    anchor_per_seed_cal: dict[int, float],
    scheme_name: str,
    policy_seeds: list[int],
    init_bracket: tuple[float, float],
    lam_min: float = 0.05,
    lam_max: float = 64.0,
    tol_rel: float = CAL_REL_TOL,
    max_iters: int = 8,
) -> dict[str, Any]:
    """Out-of-sample bracketed log-secant/bisection on disjoint calibration-matching traces."""
    def eval_util(lam: float) -> tuple[float, dict[int, dict[str, Any]]]:
        tasks = [(regime_name, scheme_name, float(lam), s) for s in policy_seeds]
        res = list(pool.map(_worker_eval_cal_seed, tasks))
        mean_u = float(np.mean([r["mean_util"] for r in res]))
        per_s = {int(r["policy_seed"]): {"util": float(r["mean_util"]), "ul_tx": int(r["total_ul_tx"])} for r in res}
        return mean_u, per_s

    lo_lam, hi_lam = float(init_bracket[0]), float(init_bracket[1])
    u_lo, ps_lo = eval_util(lo_lam)
    u_hi, ps_hi = eval_util(hi_lam)
    history = [
        {"lambda": lo_lam, "util": u_lo, "per_seed": ps_lo},
        {"lambda": hi_lam, "util": u_hi, "per_seed": ps_hi},
    ]

    while u_lo < target_util and lo_lam > lam_min:
        hi_lam, u_hi, ps_hi = lo_lam, u_lo, ps_lo
        lo_lam = max(lam_min, lo_lam / 4.0)
        u_lo, ps_lo = eval_util(lo_lam)
        history.append({"lambda": lo_lam, "util": u_lo, "per_seed": ps_lo})
    while u_hi > target_util and hi_lam < lam_max:
        lo_lam, u_lo, ps_lo = hi_lam, u_hi, ps_hi
        hi_lam = min(lam_max, hi_lam * 4.0)
        u_hi, ps_hi = eval_util(hi_lam)
        history.append({"lambda": hi_lam, "util": u_hi, "per_seed": ps_hi})

    def summarize_solution(status: str, lam_s: float, u_s: float, ps_s: dict[int, dict[str, Any]]) -> dict[str, Any]:
        rel_err = float((u_s - target_util) / max(target_util, 1e-12))
        per_seed_rel = {
            str(s): float((ps_s[s]["util"] - anchor_per_seed_cal[s]) / max(anchor_per_seed_cal[s], 1e-12))
            for s in policy_seeds
        }
        min_cal_tx = min(ps_s[s]["ul_tx"] for s in policy_seeds)
        max_seed_rel = max(abs(v) for v in per_seed_rel.values())
        cal_common_support = bool(min_cal_tx >= MIN_SEED_UL_TX and max_seed_rel <= EVAL_SEED_REL_TOL)
        return {
            "status": status,
            "cal_converged": bool(status == "converged"),
            "cal_common_support": cal_common_support,
            "lambda_star": float(lam_s),
            "cal_target_util": float(target_util),
            "cal_achieved_util": float(u_s),
            "cal_rel_err": rel_err,
            "per_seed_cal": {str(k): v for k, v in ps_s.items()},
            "per_seed_cal_rel_err": per_seed_rel,
            "cal_min_seed_ul_tx": int(min_cal_tx),
            "cal_max_seed_abs_rel_err": float(max_seed_rel),
            "history": history,
        }

    if u_lo < target_util:
        return summarize_solution("clamped_low_lambda", lo_lam, u_lo, ps_lo)
    if u_hi > target_util:
        return summarize_solution("clamped_high_lambda", hi_lam, u_hi, ps_hi)

    best_lam, best_u, best_ps = (
        (lo_lam, u_lo, ps_lo) if abs(u_lo - target_util) <= abs(u_hi - target_util) else (hi_lam, u_hi, ps_hi)
    )
    for _ in range(max_iters):
        if abs(best_u - target_util) / max(target_util, 1e-12) <= tol_rel:
            break
        log_lo, log_hi = math.log(lo_lam), math.log(hi_lam)
        if abs(u_lo - u_hi) > 1e-9:
            frac = (u_lo - target_util) / (u_lo - u_hi)
            frac = min(max(frac, 0.15), 0.85)
        else:
            frac = 0.5
        lam_mid = math.exp(log_lo + frac * (log_hi - log_lo))
        u_mid, ps_mid = eval_util(lam_mid)
        history.append({"lambda": lam_mid, "util": u_mid, "per_seed": ps_mid})
        if abs(u_mid - target_util) < abs(best_u - target_util):
            best_lam, best_u, best_ps = lam_mid, u_mid, ps_mid
        if u_mid > target_util:
            lo_lam, u_lo, ps_lo = lam_mid, u_mid, ps_mid
        else:
            hi_lam, u_hi, ps_hi = lam_mid, u_mid, ps_mid

    final_rel = abs(best_u - target_util) / max(target_util, 1e-12)
    status = "converged" if final_rel <= tol_rel else "bracketed_not_converged"
    return summarize_solution(status, best_lam, best_u, best_ps)


def evaluate_matched_acceptance(
    cal_sol: dict[str, Any],
    anchor_rows: dict[int, dict[str, Any]],
    comp_rows: dict[int, dict[str, Any]],
    policy_seeds: list[int],
) -> dict[str, Any]:
    """Strict pre-declared held-out matching and common-support audit (read-only)."""
    reasons: list[str] = []
    if not cal_sol.get("cal_converged", False):
        reasons.append(f"cal_not_converged:{cal_sol.get('status')}(rel_err={cal_sol.get('cal_rel_err', 0.0):.4f})")
    if not cal_sol.get("cal_common_support", False):
        reasons.append(
            f"cal_no_common_support(min_tx={cal_sol.get('cal_min_seed_ul_tx')},"
            f"max_seed_rel={cal_sol.get('cal_max_seed_abs_rel_err')})"
        )

    a_utils = [float(anchor_rows[s]["underlay_utilization"]) for s in policy_seeds]
    c_utils = [float(comp_rows[s]["underlay_utilization"]) for s in policy_seeds]
    a_mean = float(np.mean(a_utils))
    c_mean = float(np.mean(c_utils))
    eval_mean_rel_err = float((c_mean - a_mean) / max(a_mean, 1e-12))
    if abs(eval_mean_rel_err) > EVAL_MEAN_REL_TOL:
        reasons.append(f"eval_mean_util_rel_err={eval_mean_rel_err:+.4f}_exceeds_{EVAL_MEAN_REL_TOL}")

    per_seed_audit: dict[str, Any] = {}
    for s in policy_seeds:
        au = float(anchor_rows[s]["underlay_utilization"])
        cu = float(comp_rows[s]["underlay_utilization"])
        rel = float((cu - au) / max(au, 1e-12))
        a_tx = int(anchor_rows[s]["ul_tx_count"])
        c_tx = int(comp_rows[s]["ul_tx_count"])
        per_seed_audit[str(s)] = {
            "anchor_util": au,
            "comp_util": cu,
            "rel_err": rel,
            "anchor_ul_tx": a_tx,
            "comp_ul_tx": c_tx,
        }
        if a_tx < MIN_SEED_UL_TX:
            reasons.append(f"seed{s}_anchor_low_ul_exposure(tx={a_tx}<{MIN_SEED_UL_TX})")
        if c_tx < MIN_SEED_UL_TX:
            reasons.append(f"seed{s}_comp_low_ul_exposure(tx={c_tx}<{MIN_SEED_UL_TX})")
        if abs(rel) > EVAL_SEED_REL_TOL:
            reasons.append(f"seed{s}_util_rel_err={rel:+.4f}_exceeds_{EVAL_SEED_REL_TOL}")

    accepted = len(reasons) == 0
    return {
        "accepted": accepted,
        "classification": "matched_util_valid" if accepted else "unmatched_sweep_only",
        "eval_anchor_mean_util": a_mean,
        "eval_comp_mean_util": c_mean,
        "eval_mean_rel_err": eval_mean_rel_err,
        "failure_reasons": reasons,
        "per_seed_audit": per_seed_audit,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="R5-C7 v2 matched protection experiment runner")
    parser.add_argument("--mode", choices=["pilot", "formal"], default="pilot")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-preflight", action="store_true")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    out_dir = args.out_dir or (base_dir / f"{args.mode}_outputs_v2")
    ckpt_dir = out_dir / "checkpoints"
    runs_dir = out_dir / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)

    policy_seeds = [1, 2, 3, 4, 5] if args.mode == "formal" else [901, 902]
    eval_episodes = 5 if args.mode == "formal" else 2
    n_workers = max(1, min(int(args.workers), len(policy_seeds)))

    entry, params, predictor, device = load_base_entry_and_calibration()
    print(
        f"[R5-C7 v2] mode={args.mode} device={device} policy_seeds={policy_seeds} "
        f"eval_eps={eval_episodes} workers={n_workers}",
        flush=True,
    )

    if not args.skip_preflight:
        t_pf = time.perf_counter()
        pf = preflight_invariants(entry, params, predictor, policy_seeds, eval_episodes, args.mode)
        save_json(out_dir / "preflight_report.json", pf)
        print(f"[PREFLIGHT PASS] {time.perf_counter()-t_pf:.1f}s -> {out_dir / 'preflight_report.json'}", flush=True)

    # 1. Train/load both policy families on reference_60
    train_seeds = train_trace_seeds_for(args.mode)
    expected_train_slots = len(train_seeds) * TRAIN_EPISODE_SLOTS

    def _ckpt_reusable(adm: str, seed: int) -> bool:
        if not args.resume:
            return False
        p = ckpt_dir / f"{adm}__s{seed}.pt"
        if not p.exists():
            return False
        _, meta, _ = load_policy_ckpt(p, entry, seed)
        expected = {
            "protocol_version": PROTOCOL_VERSION,
            "admission": adm,
            "policy_seed": int(seed),
            "mode": args.mode,
            "train_slots": int(expected_train_slots),
            "train_trace_seeds": [int(ts) for ts in train_seeds],
            "cqi_ref_mbps": float(RAW_LINK_Q95_MBPS),
            "service_min_bits": float(SERVICE_MIN_BITS),
            "calibration_hash": params["parameter_hash"],
            "device": device,
        }
        return all(meta.get(k) == v for k, v in expected.items())

    need_train = any(not _ckpt_reusable(adm, s) for adm in ADMISSIONS for s in policy_seeds)
    train_cases: list[tuple[PhysicalBundle, Any, np.ndarray]] = []
    if need_train:
        print(f"[TRAIN] Preparing {len(train_seeds)} reference_60 training traces...", flush=True)
        ref_e = reference_entry(entry)
        for ts in train_seeds:
            b = generate(ref_e, ts, TRAIN_EPISODE_SLOTS, 10, f"r5c7_train_{args.mode}")
            tr = prepare_base_trace(b, entry, predictor)
            b_cal, margins = calibrated_bundle(b, params)
            tr_cal = trace_with_cap(tr, b_cal)
            train_cases.append((b_cal, tr_cal, margins))
    else:
        for ts in train_seeds:
            train_cases.append((PhysicalBundle({}, TRAIN_EPISODE_SLOTS, 0, ts, "stub", ""), None, np.empty(0)))

    train_times: dict[str, float] = {}
    ckpt_hashes: dict[str, str] = {}
    for adm in ADMISSIONS:
        for s in policy_seeds:
            _, sec, fhash = train_or_load_policy(adm, s, train_cases, entry, params, ckpt_dir, args.mode, device, args.resume)
            train_times[f"{adm}__s{s}"] = sec
            ckpt_hashes[f"{adm}__s{s}"] = fhash
            print(f"[POLICY] {adm} seed={s} ready ({sec:.1f}s, hash={fhash[:10]})", flush=True)

    del predictor, train_cases
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cal_seeds = match_cal_seeds_for(args.mode)
    all_rows: list[dict[str, Any]] = []
    matched_report: dict[str, Any] = {}
    paired_contrasts: dict[str, Any] = {}
    acceptance_summary: dict[str, Any] = {}

    mp_ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=mp_ctx,
        initializer=_worker_init,
        initargs=(str(ckpt_dir), policy_seeds, cal_seeds),
    ) as pool:
        for regime_name, rcfg in REGIMES.items():
            t_reg = time.perf_counter()
            print(
                f"\n=== REGIME: {regime_name} (bias={rcfg['gain_bias_db']} dB, "
                f"scope={rcfg['gain_bias_scope']}, run_matched={rcfg['run_matched']}) ===",
                flush=True,
            )

            cal_identity = {
                "protocol_version": PROTOCOL_VERSION,
                "mode": args.mode,
                "regime": regime_name,
                "gain_bias_db": float(rcfg["gain_bias_db"]),
                "gain_bias_scope": str(rcfg["gain_bias_scope"]),
                "anchor_lambda": float(rcfg["anchor_lambda"]),
                "policy_seeds": policy_seeds,
                "cal_seeds": cal_seeds,
                "checkpoint_hashes": ckpt_hashes,
                "calibration_hash": params["parameter_hash"],
            }
            plan_sig = digest(cal_identity)

            eval_plan: list[tuple[str, str, float]] = []
            matched_lambdas: dict[str, Any] = {}

            if rcfg["run_matched"]:
                anchor_lam = float(rcfg["anchor_lambda"])
                cal_cache_path = out_dir / f"matched_cal__{regime_name}.json"
                loaded_cal = None
                if args.resume and cal_cache_path.exists():
                    cand = read_json(cal_cache_path)
                    if cand.get("cal_identity") == cal_identity:
                        loaded_cal = cand["solutions"]
                        print(f"[{regime_name}] Loaded verified matched lambdas from {cal_cache_path.name}", flush=True)

                if loaded_cal is not None:
                    matched_lambdas = loaded_cal
                else:
                    anchor_tasks = [(regime_name, "age_service", anchor_lam, s) for s in policy_seeds]
                    anchor_res = list(pool.map(_worker_eval_cal_seed, anchor_tasks))
                    target_cal_util = float(np.mean([r["mean_util"] for r in anchor_res]))
                    anchor_per_seed_cal = {int(r["policy_seed"]): float(r["mean_util"]) for r in anchor_res}
                    print(
                        f"[{regime_name}] Anchor age_service @ lam={anchor_lam}: cal_util={target_cal_util:.5f} "
                        f"per_seed={anchor_per_seed_cal} ({time.perf_counter()-t_reg:.1f}s)",
                        flush=True,
                    )
                    matched_lambdas = {
                        "age_service": {
                            "status": "anchor",
                            "cal_converged": True,
                            "cal_common_support": True,
                            "lambda_star": anchor_lam,
                            "cal_target_util": target_cal_util,
                            "cal_achieved_util": target_cal_util,
                            "cal_rel_err": 0.0,
                            "per_seed_cal": {
                                str(r["policy_seed"]): {"util": float(r["mean_util"]), "ul_tx": int(r["total_ul_tx"])}
                                for r in anchor_res
                            },
                        }
                    }
                    for scheme_name in ("fixed_service", "age_power0p2", "fixed_power0p2"):
                        t_m = time.perf_counter()
                        sol = solve_matched_lambda_parallel(
                            pool,
                            regime_name,
                            target_cal_util,
                            anchor_per_seed_cal,
                            scheme_name,
                            policy_seeds,
                            init_bracket=rcfg["init_bracket"],
                            tol_rel=CAL_REL_TOL,
                            max_iters=8,
                        )
                        matched_lambdas[scheme_name] = sol
                        print(
                            f"[{regime_name}] Matched {scheme_name:14s}: status={sol['status']} "
                            f"cal_support={sol['cal_common_support']} lam*={sol['lambda_star']:.4f} "
                            f"cal_util={sol['cal_achieved_util']:.5f} (rel={sol['cal_rel_err']*100:+.2f}%, "
                            f"max_seed_rel={sol['cal_max_seed_abs_rel_err']*100:.1f}%, "
                            f"min_tx={sol['cal_min_seed_ul_tx']}, {len(sol['history'])} evals, "
                            f"{time.perf_counter()-t_m:.1f}s)",
                            flush=True,
                        )
                    save_json(cal_cache_path, {"cal_identity": cal_identity, "solutions": matched_lambdas})
                matched_report[regime_name] = matched_lambdas

                age_lams = rcfg["pilot_age_lambdas"] if args.mode == "pilot" else rcfg["age_lambdas"]
                fix_lams = rcfg["pilot_fixed_lambdas"] if args.mode == "pilot" else rcfg["fixed_lambdas"]
                for scheme_name, spec in SCHEMES.items():
                    lams = age_lams if spec["margin_rule"] == "age_binned" else fix_lams
                    for lam in lams:
                        eval_plan.append(("sweep", scheme_name, float(lam)))
                for scheme_name, sol in matched_lambdas.items():
                    eval_plan.append(("matched_util", scheme_name, float(sol["lambda_star"])))
            else:
                for scheme_name, lam in rcfg["check_points"]:
                    eval_plan.append(("bias_check", scheme_name, float(lam)))

            t_ev = time.perf_counter()
            seed_tasks = [
                (regime_name, s, args.mode, eval_episodes, eval_plan, str(runs_dir), args.resume, plan_sig)
                for s in policy_seeds
            ]
            regime_rows: list[dict[str, Any]] = []
            for sub in pool.map(_worker_eval_policy_seed_plan, seed_tasks):
                regime_rows.extend(sub)
            print(
                f"[{regime_name}] Held-out eval ({len(eval_plan)} pts x {len(policy_seeds)} seeds) "
                f"done in {time.perf_counter()-t_ev:.1f}s",
                flush=True,
            )

            # Evaluate held-out matched acceptance gates & label rows cleanly
            seed_point_cache: dict[tuple[str, str, int], dict[str, Any]] = {}
            for r in regime_rows:
                if r["point_kind"] == "matched_util":
                    seed_point_cache[(r["point_kind"], r["scheme"], int(r["policy_seed"]))] = r

            scheme_acceptance: dict[str, dict[str, Any]] = {}
            if rcfg["run_matched"]:
                anchor_by_seed = {s: seed_point_cache[("matched_util", "age_service", s)] for s in policy_seeds}
                scheme_acceptance["age_service"] = {
                    "accepted": True,
                    "classification": "matched_util_anchor",
                    "eval_anchor_mean_util": float(np.mean([anchor_by_seed[s]["underlay_utilization"] for s in policy_seeds])),
                    "failure_reasons": [],
                }
                for comp in ("fixed_service", "age_power0p2", "fixed_power0p2"):
                    comp_by_seed = {s: seed_point_cache[("matched_util", comp, s)] for s in policy_seeds}
                    acc = evaluate_matched_acceptance(matched_lambdas[comp], anchor_by_seed, comp_by_seed, policy_seeds)
                    scheme_acceptance[comp] = acc
                    print(
                        f"  [MATCH GATE] {comp:14s}: {acc['classification']} "
                        f"(eval_rel={acc['eval_mean_rel_err']*100:+.2f}%, reasons={acc['failure_reasons']})",
                        flush=True,
                    )
                acceptance_summary[regime_name] = scheme_acceptance

            # Attach match_classification column to every row
            for r in regime_rows:
                if r["point_kind"] == "matched_util":
                    r["match_classification"] = scheme_acceptance[r["scheme"]]["classification"]
                else:
                    r["match_classification"] = r["point_kind"]
            all_rows.extend(regime_rows)

            for point_kind, scheme_name, lam in eval_plan:
                pts = [
                    x for x in regime_rows
                    if x["point_kind"] == point_kind and x["scheme"] == scheme_name and abs(x["lambda"] - lam) < 1e-9
                ]
                g_m = float(np.mean([x["per_vt_goodput_mbps"] for x in pts]))
                u_m = float(np.mean([x["underlay_utilization"] for x in pts])) * 100.0
                tot_busy = sum(x["busy_channel_slots"] for x in pts)
                tot_ul = sum(x["ul_tx_count"] for x in pts)
                tot_ul_act = sum(x["ul_active_channel_slots"] for x in pts)
                pu_v = sum(x["pu_interference_count"] for x in pts) / tot_busy * 100.0 if tot_busy else float("nan")
                ul_tx_v = sum(x["ul_interference_count"] for x in pts) / tot_ul * 100.0 if tot_ul else float("nan")
                ul_act_v = sum(x["ul_interference_count"] for x in pts) / tot_ul_act * 100.0 if tot_ul_act else float("nan")
                cls = pts[0]["match_classification"]
                print(
                    f"  [{cls:20s}] {scheme_name:14s} lam={lam:7.4f} | G={g_m:5.2f} | "
                    f"UL={u_m:5.2f}% (tx={tot_ul:6d}) | PU_act={pu_v:6.3f}% | "
                    f"UL|tx={ul_tx_v:6.3f}% | UL|busy={ul_act_v:6.3f}%",
                    flush=True,
                )

            if rcfg["run_matched"]:
                reg_contrasts: dict[str, Any] = {}
                metrics_to_contrast = [
                    "per_vt_goodput_mbps",
                    "plr",
                    "underlay_utilization",
                    "pu_active_interference_rate_pooled",
                    "ul_pu_active_interference_rate_pooled",
                    "underlay_interference_rate_pooled",
                    "underlay_active_interference_rate_pooled",
                ]
                for comp in ("fixed_service", "age_power0p2", "fixed_power0p2"):
                    acc = scheme_acceptance[comp]
                    c_dict: dict[str, Any] = {
                        "anchor_lambda": float(matched_lambdas["age_service"]["lambda_star"]),
                        "comparator_lambda": float(matched_lambdas[comp]["lambda_star"]),
                        "cal_status": matched_lambdas[comp]["status"],
                        "matched_accepted": acc["accepted"],
                        "match_classification": acc["classification"],
                        "failure_reasons": acc["failure_reasons"],
                        "denominators": {
                            "anchor_busy_channel_slots": sum(seed_point_cache[("matched_util", "age_service", s)]["busy_channel_slots"] for s in policy_seeds),
                            "anchor_ul_tx_count": sum(seed_point_cache[("matched_util", "age_service", s)]["ul_tx_count"] for s in policy_seeds),
                            "anchor_ul_active_channel_slots": sum(seed_point_cache[("matched_util", "age_service", s)]["ul_active_channel_slots"] for s in policy_seeds),
                            "comparator_busy_channel_slots": sum(seed_point_cache[("matched_util", comp, s)]["busy_channel_slots"] for s in policy_seeds),
                            "comparator_ul_tx_count": sum(seed_point_cache[("matched_util", comp, s)]["ul_tx_count"] for s in policy_seeds),
                            "comparator_ul_active_channel_slots": sum(seed_point_cache[("matched_util", comp, s)]["ul_active_channel_slots"] for s in policy_seeds),
                        },
                    }
                    for mkey in metrics_to_contrast:
                        a_vals = [seed_point_cache[("matched_util", "age_service", s)][mkey] for s in policy_seeds]
                        b_vals = [seed_point_cache[("matched_util", comp, s)][mkey] for s in policy_seeds]
                        c_dict[mkey] = paired_t_summary_valid(a_vals, b_vals, policy_seeds)
                    reg_contrasts[f"age_service_minus_{comp}"] = c_dict
                paired_contrasts[regime_name] = reg_contrasts

    csv_path = out_dir / "summary_rows.csv"
    fieldnames = list(all_rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)

    save_json(out_dir / "matched_lambda_calibration.json", matched_report)
    save_json(out_dir / "matched_acceptance_summary.json", acceptance_summary)
    save_json(out_dir / "paired_contrasts.json", paired_contrasts)
    save_json(
        out_dir / "run_summary.json",
        {
            "protocol_version": PROTOCOL_VERSION,
            "mode": args.mode,
            "device": device,
            "policy_seeds": policy_seeds,
            "eval_episodes_per_seed": eval_episodes,
            "cal_seeds": cal_seeds,
            "total_rows": len(all_rows),
            "invariants_all_ok": all(r["all_ok"] for r in all_rows),
            "matched_acceptance": {
                reg: {k: v["classification"] for k, v in d.items()}
                for reg, d in acceptance_summary.items()
            },
            "checkpoint_hashes": ckpt_hashes,
            "train_times": train_times,
        },
    )
    print(f"\n[DONE] Saved {len(all_rows)} rows -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()
