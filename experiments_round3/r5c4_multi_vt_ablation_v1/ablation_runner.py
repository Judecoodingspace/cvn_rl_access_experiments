"""R5-C4 & R2-C1(3) Multi-VT Guidance Ablation Runner (N=15, M=10).

Implements the Table V guidance-free mask ablation under N=15, M=10 3GPP UMi LOS
60 km/h physical SINR random-priority contention with periodic_with_jitter PU
traffic and frozen 10-channel Attention-LSTM DQI & occupancy predictors.
"""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as scipy_stats
import torch

EXP_REPO = Path(__file__).resolve().parents[2]
if str(EXP_REPO / "src") not in sys.path:
    sys.path.insert(0, str(EXP_REPO / "src"))

from cvn_rl.agents.shared_multi import create_shared_agent
from cvn_rl.experiments.r5c2_v2.data import raw_features, target_values
from cvn_rl.experiments.r5c2_v2.environment import PhysicalAccessEnv, STATE, environment_config
from cvn_rl.experiments.r5c2_v2.guidance import fill_dqi, fill_theta
from cvn_rl.experiments.r5c2_v2.physics import generate
from cvn_rl.experiments.r5c2_v2.predictor import FrozenDQIV2
from cvn_rl.experiments.r5c2_v2.protocol import read_json, file_hash, array_hash
from cvn_rl.predictors.frozen_predictor import FrozenPredictor


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)

ARMS = ("full", "dqi_only", "prediction_only", "none")
CONTROLLERS = ("proposed_esn_ddqn", "ddqn_no_esn", "lstm_ddqn", "independent_ddqn")

R5C2_ROOT = EXP_REPO / "results" / "revision_round2" / "r2_r05c02_dqi_sensitivity_v2"
OCC_MODEL_PATH = EXP_REPO / "models" / "attention_lstm_bs_occupancy_h1.pt"
OCC_EXPECTED_SHA256 = "c0d645858adf54bdcd04b9c0956629a9b11968a60013ff7d21ec5d8381cb7732"


def base_entry(
    *,
    num_vehicles: int = 15,
    num_channels: int = 10,
    arrival_probability: float = 0.35,
    prediction_update_slots: int = 1,
    dqi_update_slots: int = 10,
) -> dict[str, Any]:
    cfg = read_json(EXP_REPO / "configs" / "r2_r05c02_dqi_sensitivity_v2.json")
    cfg = copy.deepcopy(cfg)
    cfg["num_channels"] = num_channels
    cfg["rl_num_vehicles"] = num_vehicles
    cfg["traffic"] = {
        "family": "periodic_with_jitter",
        "period_slots": 50,
        "busy_slots": 20,
        "jitter_slots": 5,
        "sensing_pd": 0.9,
        "sensing_pfa": 0.1,
    }
    cfg["packet_traffic"] = {
        "arrival_probability": float(arrival_probability),
        "queue_capacity_packets": 10,
        "packet_size_bits": 32000,
    }
    cfg["prediction"]["update_slots"] = int(prediction_update_slots)
    cfg["freshness"]["main_update_slots"] = int(dqi_update_slots)
    return cfg


def controller_settings(name: str) -> dict[str, Any]:
    if name == "proposed_esn_ddqn":
        return {
            "learning_rate": 0.003,
            "reservoir_size": 128,
            "reservoir_leak": 0.35,
            "reservoir_radius": 0.85,
            "gamma": 0.97,
        }
    if name == "ddqn_no_esn":
        return {"learning_rate": 0.001, "gamma": 0.97}
    if name == "lstm_ddqn":
        return {
            "hidden_size": 128,
            "sequence_length": 32,
            "burn_in": 8,
            "learning_rate": 0.001,
            "warmup": 512,
        }
    if name == "independent_ddqn":
        return {}
    raise ValueError(f"Unsupported controller: {name}")


def load_frozen_dqi(device: str = "cpu") -> tuple[FrozenDQIV2, float, dict[str, Any]]:
    models = read_json(R5C2_ROOT / "model_index.json")
    t00 = models["T00"]
    pre = read_json(R5C2_ROOT / "data" / "preprocessing.json")
    model = FrozenDQIV2(t00["model_path"], t00["identity"], pre, device=device)
    meta = read_json(Path(t00["model_path"]).with_suffix(".meta.json"))
    return model, float(meta["r_ref_mbps"]), t00


def fill_theta_safe(bundle, trace, entry, device: str = "cpu") -> dict[str, Any]:
    """Same exact math as r5c2_v2.guidance.fill_theta, with explicit device to avoid multi-process CUDA OOM."""
    c = entry["prediction"]
    model_path = EXP_REPO / c["model_path"]
    predictor = FrozenPredictor(
        model_path,
        device=device,
        expected_sha256=c["expected_sha256"],
        expected_input_source="bs_true_idle_history",
    )
    if predictor.history_window != 50 or predictor.input_size != 1:
        raise ValueError("occupancy interface must be shared univariate50")
    updates = np.arange(50, bundle.slots, c["update_slots"])
    idle = (~bundle.arrays["occupancy"]).astype(np.float32)
    values = []
    with torch.no_grad():
        for start in range(0, len(updates), 128):
            x = np.stack([idle[t - 50 : t].T[:, :, None] for t in updates[start : start + 128]])
            y = predictor.model(torch.as_tensor(x.reshape(-1, 50, 1), device=predictor.device)).cpu().numpy().reshape(-1, 10)
            values.extend(y)
    last = np.full(10, 0.5)
    u = -1
    lookup = {int(t): y for t, y in zip(updates, values)}
    for t in range(bundle.slots):
        if t in lookup:
            last = lookup[t]
            u = t
        trace.theta[t] = last
        trace.theta_input_cutoff_slot[t] = u - 1 if u >= 0 else -1
        trace.theta_target_slot[t] = u
    return {"model_sha256": predictor.sha256, "theta_hash": array_hash({"theta": trace.theta})}


def make_env_config(entry: dict[str, Any], arm: str, reference_mbps: float) -> dict[str, Any]:
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm}")
    cfg = environment_config(entry, baseline=(arm in ("prediction_only", "none")), reference=reference_mbps)
    cfg["num_vehicles"] = int(entry["rl_num_vehicles"])
    cfg["num_channels"] = int(entry["num_channels"])
    cfg["module_variant"] = arm
    # Strictly guidance-free mask matching Table V: no theta thresholds!
    cfg["action_mask_thresholds"] = {
        "sensing_idle_min": 0.5,
        "underlay_power_cap_min": 0.2,
        "overlay_theta_min": None,
        "underlay_theta_min": None,
    }
    cfg["switching"] = {"min_dwell_slots": 0, "blackout_slots": 0}
    return cfg


class AblationPhysicalAccessEnv(PhysicalAccessEnv):
    """Fixes r5c2_v2 hardcoding of theta & prediction_available for 4-arm ablation."""

    def __init__(self, trace, config, bundle, arm: str, score_start: int = 0):
        if arm not in ARMS:
            raise ValueError(f"Unknown arm: {arm}")
        self.ablation_arm = arm
        super().__init__(trace, config, bundle, score_start=score_start)
        self.use_dqi = arm in ("full", "dqi_only")
        self.use_prediction = arm in ("full", "prediction_only")

    def _observations(self):
        t = min(self.t, self.trace.slots - 1)
        n = self.trace.num_vehicles
        m = self.trace.num_channels
        age = self.trace.dqi_age[t] / 1000.0 if self.use_dqi else np.zeros(m)
        channel = np.zeros((n, m))
        valid = np.flatnonzero(self.current_channels >= 0)
        channel[valid, self.current_channels[valid]] = 1.0
        reference = self.config["current_cqi_reference_mbps"]
        cqi = np.clip(self.trace.quality_mbps[t - 1] / reference, 0.0, 1.0) if t else np.full((n, m), 0.5)
        shared = lambda a: np.repeat(np.asarray(a)[None, :], n, axis=0)
        dqi_avail = float(self.use_dqi and np.any(self.trace.dqi_source_slot[t] >= 0))
        pred_avail = float(self.use_prediction and np.any(self.trace.theta_target_slot[t] >= 0))
        blocks = {
            "fresh_dqi": shared(self.trace.fresh_dqi[t] if self.use_dqi else np.full(m, 0.5)),
            "theta": shared(self.trace.theta[t] if self.use_prediction else np.full(m, 0.5)),
            "current_cqi": cqi,
            "current_channel": channel,
            "dwell_remaining": (self.dwell_remaining / max(self.minimum_dwell_slots, 1))[:, None],
            "blackout_remaining": (self.blackout_remaining / max(self.switch_blackout_slots, 1))[:, None],
            "queue_occupancy": np.array([len(q) / self.queue_capacity for q in self.queues])[:, None],
            "hol_age": np.clip(self._hol_ages() / self.hol_age_scale_slots, 0.0, 1.0)[:, None],
            "previous_channel_load": shared(self.previous_channel_load),
            "vehicle_context": ((np.arange(n) + 0.5) / n)[:, None],
            "dqi_available": np.full((n, 1), dqi_avail),
            "prediction_available": np.full((n, 1), pred_avail),
            "power_cap": self.trace.power_cap[t],
            "dqi_age": shared(age),
        }
        return np.concatenate([blocks[k] for k in self.state_features], axis=1)


def prepare_trace_for_bundle(bundle, entry, dqi_model, device: str = "cpu"):
    trace = bundle.trace()
    theta_info = fill_theta_safe(bundle, trace, entry, device=device)
    dqi_cfg = {"scale": 1.0, "rule": "exp"}
    dqi_info = fill_dqi(bundle, trace, dqi_model, entry["freshness"]["main_update_slots"], dqi_cfg, entry)
    return trace, dqi_info, theta_info


def run_gate1_predictors(dev_seeds: list[int], entry: dict[str, Any], dqi_model: FrozenDQIV2, ref_mbps: float) -> dict[str, Any]:
    """Gate 1: Verify frozen DQI & Occupancy predictors on N=15, M=10 periodic_with_jitter traces."""
    report: dict[str, Any] = {"dev_seeds": dev_seeds, "dqi": [], "occupancy": []}
    target_cfg = {"qv": 0.10, "qt": 0.10, "horizon_ms": 100, "delay_ms": 5.0}
    for seed in dev_seeds:
        b = generate(entry, seed, 2000, entry["rl_num_vehicles"], "pilot_gate1", future_slots=200)
        # 1a. DQI validation
        feats = raw_features(b)[: b.slots]
        anchors = np.arange(200, b.slots, 10)
        z_true = target_values(b, anchors, target_cfg)
        y_true = np.clip(z_true / ref_mbps, 0.0, 1.0)
        y_pred = dqi_model.predict_windows(feats, anchors, batch_size=128)
        dqi_mse = float(np.mean((y_pred - y_true) ** 2))
        const_mse = float(np.mean((np.mean(y_true) - y_true) ** 2))
        report["dqi"].append(
            {
                "seed": seed,
                "mse": dqi_mse,
                "constant_prior_mse": const_mse,
                "beats_constant": bool(dqi_mse < const_mse),
                "y_true_mean": float(np.mean(y_true)),
                "y_pred_mean": float(np.mean(y_pred)),
            }
        )
        # 1b. Occupancy validation for update_slots=1 and update_slots=10
        for upd in (1, 10):
            e_tmp = copy.deepcopy(entry)
            e_tmp["prediction"]["update_slots"] = upd
            tr = b.trace()
            fill_theta_safe(b, tr, e_tmp, device="cpu")
            valid = slice(50, b.slots)
            idle_true = (~b.arrays["occupancy"][valid]).astype(float)
            theta_hat = tr.theta[valid]
            brier = float(np.mean((theta_hat - idle_true) ** 2))
            emp_p = float(np.mean(idle_true))
            const_brier = float(np.mean((emp_p - idle_true) ** 2))
            acc = float(np.mean((theta_hat >= 0.5) == (idle_true >= 0.5)))
            report["occupancy"].append(
                {
                    "seed": seed,
                    "update_slots": upd,
                    "accuracy": acc,
                    "brier": brier,
                    "empirical_prior_brier": const_brier,
                    "empirical_idle_rate": emp_p,
                    "beats_prior": bool(brier < const_brier),
                }
            )
    report["passed"] = all(x["beats_constant"] for x in report["dqi"]) and all(
        x["beats_prior"] for x in report["occupancy"] if x["update_slots"] == entry["prediction"]["update_slots"]
    )
    return report


def run_gate2_masks_and_neutralization(seed: int, entry: dict[str, Any], dqi_model: FrozenDQIV2, ref_mbps: float) -> dict[str, Any]:
    """Gate 2: Verify exact 77-dim neutralization & bit-exact 4-arm action mask identity."""
    b = generate(entry, seed, 400, entry["rl_num_vehicles"], "pilot_gate2", future_slots=0)
    tr, _, _ = prepare_trace_for_bundle(b, entry, dqi_model)
    # Sanity check: trace.theta and trace.fresh_dqi must actually be non-0.5 after warmup!
    assert float(np.mean(np.abs(tr.theta[250:] - 0.5))) > 0.1, "trace.theta unexpectedly flat at 0.5"
    assert float(np.mean(np.abs(tr.fresh_dqi[250:] - 0.5))) > 0.02, "trace.fresh_dqi unexpectedly flat at 0.5"

    envs = {arm: AblationPhysicalAccessEnv(tr, make_env_config(entry, arm, ref_mbps), b, arm) for arm in ARMS}
    obs_map = {}
    info_map = {}
    for arm, env in envs.items():
        obs_map[arm], info_map[arm] = env.reset()

    ol_legal_total = 0
    ul_legal_total = 0
    backlogged_slots = 0
    rng = np.random.default_rng(seed)

    # Check slicing positions in STATE (M=10):
    # fresh_dqi: [0:10], theta: [10:20], current_cqi: [20:30], current_channel: [30:40],
    # dwell: 40, blk: 41, queue: 42, hol: 43, prev_load: [44:54], veh_ctx: 54,
    # dqi_avail: 55, pred_avail: 56, power_cap: [57:67], dqi_age: [67:77]
    for t in range(350):
        # Verify shape & bit-exact masks across all 4 arms
        ref_masks = np.stack([info["action_mask"] for info in info_map["full"]])
        ref_raw = np.stack([info["raw_action_mask"] for info in info_map["full"]])
        for arm in ARMS:
            o = obs_map[arm]
            assert o.shape == (entry["rl_num_vehicles"], 77), f"Unexpected obs shape {o.shape}"
            assert np.all(np.isfinite(o)), f"Non-finite obs in {arm} at t={t}"
            m_arm = np.stack([info["action_mask"] for info in info_map[arm]])
            r_arm = np.stack([info["raw_action_mask"] for info in info_map[arm]])
            assert np.array_equal(m_arm, ref_masks), f"action_mask mismatch for {arm} at t={t}"
            assert np.array_equal(r_arm, ref_raw), f"raw_action_mask mismatch for {arm} at t={t}"

            if arm in ("dqi_only", "none"):
                assert np.allclose(o[:, 10:20], 0.5), f"theta leaked in {arm} at t={t}"
                assert np.allclose(o[:, 56], 0.0), f"pred_avail leaked in {arm} at t={t}"
            if arm in ("prediction_only", "none"):
                assert np.allclose(o[:, 0:10], 0.5), f"fresh_dqi leaked in {arm} at t={t}"
                assert np.allclose(o[:, 55], 0.0), f"dqi_avail leaked in {arm} at t={t}"
                assert np.allclose(o[:, 67:77], 0.0), f"dqi_age leaked in {arm} at t={t}"
            if t >= 250:
                if arm in ("full", "prediction_only"):
                    assert np.allclose(o[:, 56], 1.0), f"pred_avail should be 1 in {arm} at t={t}"
                if arm in ("full", "dqi_only"):
                    assert np.allclose(o[:, 55], 1.0), f"dqi_avail should be 1 in {arm} at t={t}"

        # Track OL/UL feasibility when backlogged
        for v in range(entry["rl_num_vehicles"]):
            if obs_map["full"][v, 42] > 0:
                backlogged_slots += 1
                ol_legal_total += int(np.any(ref_masks[v, 1::2]))
                ul_legal_total += int(np.any(ref_masks[v, 2::2]))

        # Step all 4 environments with identical feasible random actions
        actions = np.array(
            [int(rng.choice(np.flatnonzero(ref_masks[v]))) for v in range(entry["rl_num_vehicles"])],
            dtype=int,
        )
        rewards = {}
        for arm, env in envs.items():
            nxt, rew, done, _ = env.step(actions)
            obs_map[arm] = nxt
            info_map[arm] = env.agent_infos()
            rewards[arm] = rew
            if arm in ("dqi_only", "none"):
                assert np.allclose(nxt[:, 10:20], 0.5), f"next_obs theta leaked in {arm} at t={t}"
                assert np.allclose(nxt[:, 56], 0.0), f"next_obs pred_avail leaked in {arm} at t={t}"
            if arm in ("prediction_only", "none"):
                assert np.allclose(nxt[:, 0:10], 0.5), f"next_obs dqi leaked in {arm} at t={t}"
                assert np.allclose(nxt[:, 55], 0.0), f"next_obs dqi_avail leaked in {arm} at t={t}"
                assert np.allclose(nxt[:, 67:77], 0.0), f"next_obs dqi_age leaked in {arm} at t={t}"
        for arm in ARMS[1:]:
            assert np.allclose(rewards[arm], rewards["full"]), f"Reward differed for identical actions in {arm} at t={t}"

    ol_rate = ol_legal_total / max(backlogged_slots, 1)
    ul_rate = ul_legal_total / max(backlogged_slots, 1)
    assert ol_rate > 0.5 and ul_rate > 0.5, f"Feasibility collapsed: OL={ol_rate:.3f}, UL={ul_rate:.3f}"
    return {
        "passed": True,
        "checked_slots": 350,
        "obs_dim": 77,
        "num_actions": 21,
        "backlogged_vt_slots": backlogged_slots,
        "ol_any_feasible_rate": ol_rate,
        "ul_any_feasible_rate": ul_rate,
    }


def evaluate_policy(agent, eval_bundles, entry, dqi_model, ref_mbps, arm: str, warmup: int, eval_traces=None) -> dict[str, Any]:
    before_hash = agent.parameter_hash()
    agent.set_eval_mode(True)
    ep_rows = []
    for ep_idx, b in enumerate(eval_bundles):
        tr = eval_traces[ep_idx] if eval_traces is not None else prepare_trace_for_bundle(b, entry, dqi_model)[0]
        env = AblationPhysicalAccessEnv(tr, make_env_config(entry, arm, ref_mbps), b, arm, score_start=warmup)
        obs, infos = env.reset()
        agent.reset_episode()
        records = []
        carry_in = 0
        for t in range(b.slots):
            if t == warmup:
                carry_in = sum(sum(pkt[1] < warmup for pkt in q) for q in env.queues)
            actions = agent.select_actions(obs, infos)
            obs, _, _, rec = env.step(actions)
            infos = env.agent_infos()
            if t >= warmup:
                records.append(rec)
        scored = b.slots - warmup
        n = entry["rl_num_vehicles"]
        m = entry["num_channels"]
        summed = lambda k: int(sum(np.sum(r[k]) for r in records))
        gen = summed("packet_generated")
        drop = summed("packet_dropped")
        comp = summed("packet_completed")
        carry_out = sum(len(q) for q in env.queues)
        if gen + carry_in != drop + comp + carry_out:
            raise AssertionError(f"Packet ledger mismatch: {gen}+{carry_in} != {drop}+{comp}+{carry_out}")
        served = float(sum(np.sum(r["served_bits"]) for r in records))
        tx = summed("transmitted")
        att = summed("attempted")
        cl_cnt = summed("contention_lost")
        pu_acc = summed("pu_access_violation")
        pu_ch_vio = summed("pu_violation_per_channel")
        pu_busy = summed("pu_busy_channels")
        ol_tx = summed("overlay_transmitted")
        ul_tx = summed("underlay_transmitted")
        sys_g = served / (scored * 0.001) / 1e6
        ep_rows.append(
            {
                "episode": ep_idx,
                "system_goodput_mbps": sys_g,
                "per_vt_goodput_mbps": sys_g / n,
                "plr": drop / max(gen, 1),
                "pu_access_violation_rate": pu_acc / max(tx, 1),
                "pu_active_interference_rate": pu_ch_vio / max(pu_busy, 1),
                "contention_loss_rate": cl_cnt / max(att, 1),
                "tx_count": tx,
                "ol_tx": ol_tx,
                "ul_tx": ul_tx,
                "generated": gen,
                "dropped": drop,
            }
        )
    after_hash = agent.parameter_hash()
    if after_hash != before_hash:
        raise AssertionError("Evaluation mutated learned parameters!")
    mean_of = lambda k: float(np.mean([r[k] for r in ep_rows]))
    return {
        "per_vt_goodput_mbps": mean_of("per_vt_goodput_mbps"),
        "system_goodput_mbps": mean_of("system_goodput_mbps"),
        "plr": mean_of("plr"),
        "pu_access_violation_rate": mean_of("pu_access_violation_rate"),
        "pu_active_interference_rate": mean_of("pu_active_interference_rate"),
        "contention_loss_rate": mean_of("contention_loss_rate"),
        "ol_tx_mean": mean_of("ol_tx"),
        "ul_tx_mean": mean_of("ul_tx"),
        "parameter_hash_frozen": before_hash,
        "episodes": ep_rows,
    }


def run_pilot(out_dir: Path, train_slots: int, eval_slots: int, eval_episodes: int, arrival_prob: float) -> dict[str, Any]:
    torch.set_num_threads(4)
    out_dir.mkdir(parents=True, exist_ok=True)
    entry = base_entry(
        num_vehicles=15,
        num_channels=10,
        arrival_probability=arrival_prob,
        prediction_update_slots=1,
        dqi_update_slots=10,
    )
    dqi_model, ref_mbps, t00_info = load_frozen_dqi(device="cpu")
    dev_seeds = [901, 902]
    warmup = 250

    print("=== Running Gate 1: Frozen Predictor Validation (N=15, M=10, periodic_with_jitter) ===", flush=True)
    g1 = run_gate1_predictors(dev_seeds, entry, dqi_model, ref_mbps)
    print(json.dumps(g1, indent=2), flush=True)
    if not g1["passed"]:
        raise RuntimeError("Gate 1 FAILED!")

    print("=== Running Gate 2: Observation Neutralization & Bit-Exact 4-Arm Mask Identity ===", flush=True)
    g2 = run_gate2_masks_and_neutralization(dev_seeds[0], entry, dqi_model, ref_mbps)
    print(json.dumps(g2, indent=2), flush=True)

    print(
        f"=== Running Gate 3: 2-Seed Pilot RL Integration ({len(CONTROLLERS)} ctrl x {len(ARMS)} arms x 2 seeds, "
        f"train={train_slots}, eval={eval_episodes}x{eval_slots}, p_arr={arrival_prob}) ===",
        flush=True,
    )
    # Pre-generate shared physical bundles per dev_seed so all 4 controllers x 4 arms share identical traces!
    train_bundles = {s: generate(entry, s, train_slots, entry["rl_num_vehicles"], "pilot_train") for s in dev_seeds}
    eval_bundles = {
        s: [generate(entry, 900000 + s * 100 + ep, warmup + eval_slots, entry["rl_num_vehicles"], "pilot_eval") for ep in range(eval_episodes)]
        for s in dev_seeds
    }
    train_traces = {s: prepare_trace_for_bundle(train_bundles[s], entry, dqi_model)[0] for s in dev_seeds}

    rows = []
    for ctrl in CONTROLLERS:
        for arm in ARMS:
            for s in dev_seeds:
                t0 = time.perf_counter()
                env = AblationPhysicalAccessEnv(train_traces[s], make_env_config(entry, arm, ref_mbps), train_bundles[s], arm)
                agent = create_shared_agent(ctrl, entry["num_channels"], entry["rl_num_vehicles"], s, controller_settings(ctrl))
                obs, infos = env.reset()
                agent.set_eval_mode(False)
                agent.reset_episode()
                for _ in range(train_slots):
                    actions = agent.select_actions(obs, infos)
                    nxt, reward, done, _ = env.step(actions)
                    ni = env.agent_infos()
                    agent.observe_batch(obs, actions, reward, nxt, done, infos, ni)
                    obs, infos = nxt, ni
                train_s = time.perf_counter() - t0
                ev = evaluate_policy(agent, eval_bundles[s], entry, dqi_model, ref_mbps, arm, warmup)
                row = {
                    "controller": ctrl,
                    "arm": arm,
                    "seed": s,
                    "train_seconds": train_s,
                    "per_vt_goodput_mbps": ev["per_vt_goodput_mbps"],
                    "plr": ev["plr"],
                    "pu_access_violation_rate": ev["pu_access_violation_rate"],
                    "pu_active_interference_rate": ev["pu_active_interference_rate"],
                    "contention_loss_rate": ev["contention_loss_rate"],
                    "ol_tx_mean": ev["ol_tx_mean"],
                    "ul_tx_mean": ev["ul_tx_mean"],
                }
                rows.append(row)
                print(
                    f"  {ctrl:18s} | {arm:15s} | s={s} | {train_s:5.1f}s | "
                    f"G={row['per_vt_goodput_mbps']:.2f} Mbps | PLR={row['plr']*100:5.1f}% | "
                    f"V_PU={row['pu_access_violation_rate']*100:4.2f}% | CL={row['contention_loss_rate']*100:4.1f}% | "
                    f"OL/UL={row['ol_tx_mean']:.0f}/{row['ul_tx_mean']:.0f}",
                    flush=True,
                )

    summary = {
        "status": "PILOT_PASSED",
        "config": {
            "num_vehicles": 15,
            "num_channels": 10,
            "arrival_probability": arrival_prob,
            "prediction_update_slots": 1,
            "dqi_update_slots": 10,
            "train_slots": train_slots,
            "eval_slots": eval_slots,
            "eval_episodes": eval_episodes,
            "dqi_model_sha256": t00_info["model_sha256"],
            "occ_model_sha256": OCC_EXPECTED_SHA256,
        },
        "gate1_predictors": g1,
        "gate2_masks": g2,
        "gate3_runs": rows,
        "estimated_formal_30k_80runs_serial_hours": float(
            sum(r["train_seconds"] for r in rows) / 2.0 * 5.0 * (30000.0 / train_slots) / 3600.0
        ),
    }
    save_json(out_dir / "pilot_report.json", summary)
    print(
        f"=== PILOT PASSED! Estimated formal 80-run (30k slots) serial time: "
        f"{summary['estimated_formal_30k_80runs_serial_hours']:.2f} h ===",
        flush=True,
    )
    return summary


def paired_stats(diffs: list[float]) -> dict[str, Any]:
    arr = np.asarray(diffs, dtype=float)
    n = len(arr)
    mean = float(np.mean(arr))
    if n < 2:
        return {"n": n, "mean": mean, "sd": None, "ci95": None, "dz": None, "exact_p": None, "paired_t_p": None, "raw": arr.tolist()}
    sd = float(np.std(arr, ddof=1))
    se = sd / math.sqrt(n)
    t_crit = float(scipy_stats.t.ppf(0.975, df=n - 1))
    ci95 = [mean - t_crit * se, mean + t_crit * se]
    dz = float(mean / sd) if sd > 0 else float("inf") if mean != 0 else 0.0
    t_p = float(scipy_stats.ttest_1samp(arr, 0.0).pvalue) if sd > 0 else (0.0 if mean != 0 else 1.0)
    # Exact two-sided paired sign-flip test over 2^n permutations
    obs = abs(mean)
    ge = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        if abs(float(np.mean(arr * np.asarray(signs)))) >= obs - 1e-12:
            ge += 1
    exact_p = ge / (2 ** n)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "ci95": ci95,
        "dz": dz,
        "exact_p": exact_p,
        "paired_t_p": t_p,
        "raw": arr.tolist(),
    }


def aggregate_formal_results(out_dir: Path) -> None:
    runs_dir = out_dir / "runs"
    rows = []
    for p in sorted(runs_dir.glob("*/result.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        rows.append(d)
    if not rows:
        return
    csv_cols = [
        "controller", "arm", "seed", "train_slots", "eval_episodes", "eval_slots",
        "train_seconds", "eval_seconds", "per_vt_goodput_mbps", "system_goodput_mbps",
        "plr", "pu_access_violation_rate", "pu_active_interference_rate",
        "contention_loss_rate", "ol_tx_mean", "ul_tx_mean", "parameter_hash_frozen",
    ]
    tmp_csv = out_dir / f"summary_rows.csv.tmp.{os.getpid()}"
    with tmp_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in csv_cols})
    os.replace(tmp_csv, out_dir / "summary_rows.csv")

    # Compute paired contrasts per controller across common completed seeds
    by_ctrl: dict[str, dict[tuple[str, int], dict[str, Any]]] = {}
    for r in rows:
        by_ctrl.setdefault(r["controller"], {})[(r["arm"], int(r["seed"]))] = r
    contrasts = {}
    for ctrl, mp in by_ctrl.items():
        contrasts[ctrl] = {}
        for ref_arm in ("dqi_only", "prediction_only", "none"):
            common_seeds = sorted(
                s for (a, s) in mp if a == "full" and (ref_arm, s) in mp
            )
            if not common_seeds:
                continue
            contrasts[ctrl][f"full_minus_{ref_arm}"] = {
                "seeds": common_seeds,
                "delta_G_mbps": paired_stats([mp[("full", s)]["per_vt_goodput_mbps"] - mp[(ref_arm, s)]["per_vt_goodput_mbps"] for s in common_seeds]),
                "delta_V_pu_pp": paired_stats([(mp[("full", s)]["pu_access_violation_rate"] - mp[(ref_arm, s)]["pu_access_violation_rate"]) * 100.0 for s in common_seeds]),
                "delta_PLR_pp": paired_stats([(mp[("full", s)]["plr"] - mp[(ref_arm, s)]["plr"]) * 100.0 for s in common_seeds]),
                "delta_PU_active_pp": paired_stats([(mp[("full", s)]["pu_active_interference_rate"] - mp[(ref_arm, s)]["pu_active_interference_rate"]) * 100.0 for s in common_seeds]),
                "delta_CL_pp": paired_stats([(mp[("full", s)]["contention_loss_rate"] - mp[(ref_arm, s)]["contention_loss_rate"]) * 100.0 for s in common_seeds]),
            }
    save_json(out_dir / "paired_contrasts.json", contrasts)


def run_formal(
    out_dir: Path,
    controllers: list[str],
    arms: list[str],
    seeds: list[int],
    train_slots: int,
    eval_slots: int,
    eval_episodes: int,
    arrival_prob: float,
    resume: bool,
) -> None:
    torch.set_num_threads(4)
    out_dir.mkdir(parents=True, exist_ok=True)
    entry = base_entry(
        num_vehicles=15,
        num_channels=10,
        arrival_probability=arrival_prob,
        prediction_update_slots=1,
        dqi_update_slots=10,
    )
    dqi_model, ref_mbps, t00_info = load_frozen_dqi(device="cpu")
    warmup = 250
    save_json(
        out_dir / "protocol_meta.json",
        {
            "num_vehicles": 15,
            "num_channels": 10,
            "arrival_probability": arrival_prob,
            "prediction_update_slots": 1,
            "dqi_update_slots": 10,
            "train_slots": train_slots,
            "eval_slots": eval_slots,
            "eval_episodes": eval_episodes,
            "warmup_slots": warmup,
            "dqi_model_sha256": t00_info["model_sha256"],
            "occ_model_sha256": OCC_EXPECTED_SHA256,
            "traffic": entry["traffic"],
        },
    )

    for s in seeds:
        # Check if any run for this seed still needs execution
        pending = [
            (ctrl, arm)
            for ctrl in controllers
            for arm in arms
            if not (resume and (out_dir / "runs" / f"{ctrl}__{arm}__s{s}" / "result.json").is_file())
        ]
        if not pending:
            print(f"[seed={s}] All requested runs already completed (resume=True), skipping.", flush=True)
            continue

        print(f"=== Preparing shared physical traces for seed={s} (N=15, M=10, train={train_slots}, eval={eval_episodes}x{eval_slots}) ===", flush=True)
        train_b = generate(entry, s, train_slots, entry["rl_num_vehicles"], "formal_train")
        train_tr, _, _ = prepare_trace_for_bundle(train_b, entry, dqi_model)
        eval_bs = [
            generate(entry, 600000 + s * 100 + ep, warmup + eval_slots, entry["rl_num_vehicles"], "formal_eval")
            for ep in range(eval_episodes)
        ]
        eval_trs = [prepare_trace_for_bundle(b, entry, dqi_model)[0] for b in eval_bs]

        for ctrl, arm in pending:
            run_dir = out_dir / "runs" / f"{ctrl}__{arm}__s{s}"
            t0 = time.perf_counter()
            env = AblationPhysicalAccessEnv(train_tr, make_env_config(entry, arm, ref_mbps), train_b, arm)
            agent = create_shared_agent(ctrl, entry["num_channels"], entry["rl_num_vehicles"], s, controller_settings(ctrl))
            obs, infos = env.reset()
            agent.set_eval_mode(False)
            agent.reset_episode()
            for _ in range(train_slots):
                actions = agent.select_actions(obs, infos)
                nxt, reward, done, _ = env.step(actions)
                ni = env.agent_infos()
                agent.observe_batch(obs, actions, reward, nxt, done, infos, ni)
                obs, infos = nxt, ni
            train_s = time.perf_counter() - t0
            t1 = time.perf_counter()
            ev = evaluate_policy(agent, eval_bs, entry, dqi_model, ref_mbps, arm, warmup, eval_traces=eval_trs)
            eval_s = time.perf_counter() - t1
            result = {
                "controller": ctrl,
                "arm": arm,
                "seed": s,
                "train_slots": train_slots,
                "eval_episodes": eval_episodes,
                "eval_slots": eval_slots,
                "train_seconds": train_s,
                "eval_seconds": eval_s,
                "train_physical_hash": train_b.physical_hash(),
                "eval_physical_hashes": [b.physical_hash() for b in eval_bs],
                **ev,
            }
            save_json(run_dir / "result.json", result)
            aggregate_formal_results(out_dir)
            del env, agent
            gc.collect()
            print(
                f"  [FORMAL] {ctrl:18s} | {arm:15s} | s={s} | train={train_s:5.1f}s | eval={eval_s:4.1f}s | "
                f"G={result['per_vt_goodput_mbps']:.2f} Mbps | PLR={result['plr']*100:5.1f}% | "
                f"V_PU={result['pu_access_violation_rate']*100:5.2f}% | "
                f"PU_act={result['pu_active_interference_rate']*100:5.2f}% | "
                f"CL={result['contention_loss_rate']*100:4.1f}% | OL/UL={result['ol_tx_mean']:.0f}/{result['ul_tx_mean']:.0f}",
                flush=True,
            )
        del train_b, train_tr, eval_bs, eval_trs
        gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pilot", "formal"], default="pilot")
    parser.add_argument("--controllers", type=str, default=",".join(CONTROLLERS))
    parser.add_argument("--arms", type=str, default=",".join(ARMS))
    parser.add_argument("--seeds", type=str, default="1,2,3,4,5")
    parser.add_argument("--train-slots", type=int, default=None)
    parser.add_argument("--eval-slots", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--arrival-prob", type=float, default=0.35)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    base_dir = Path(__file__).resolve().parent
    if args.aggregate_only:
        out_dir = args.out_dir or (base_dir / "formal_outputs")
        aggregate_formal_results(out_dir)
        print(f"Aggregated formal outputs in {out_dir}")
        return
    if args.mode == "pilot":
        out_dir = args.out_dir or (base_dir / "pilot_outputs")
        run_pilot(
            out_dir,
            args.train_slots or 2000,
            args.eval_slots or 1000,
            args.eval_episodes or 2,
            args.arrival_prob,
        )
    else:
        out_dir = args.out_dir or (base_dir / "formal_outputs")
        ctrls = [c.strip() for c in args.controllers.split(",") if c.strip()]
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        run_formal(
            out_dir,
            ctrls,
            arms,
            seeds,
            args.train_slots or 30000,
            args.eval_slots or 5000,
            args.eval_episodes or 5,
            args.arrival_prob,
            args.resume,
        )


if __name__ == "__main__":
    main()

