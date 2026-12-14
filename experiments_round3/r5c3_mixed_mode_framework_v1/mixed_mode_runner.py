"""R5-C3 Panel C: Multi-Vehicle Mixed-Mode (Overlay + Underlay) Framework Comparison Runner.

Protocol aligned with Table VI (formerly Fig. 7) Panel A/B:
  - N = 10 vehicles, M = 10 channels, 60 km/h 3GPP UMi LOS, 160 Mbps offered load (p_arr = 0.50)
  - Markov PU occupancy (p01 = p10 = 0.2), local sensing (Pd = 0.9, Pfa = 0.1)
  - Random-priority MAC (at most 1 VT per channel per slot; losers defer)
  - Unified 77-dim Eqs. (29)-(30) observation interface & bit-exact guidance-free 21-action mask
    (overlay_theta_min = None, underlay_theta_min = None, sensing_idle_min = 0.5, underlay_power_cap_min = 0.2)

Methods compared:
  1. adapted_hsac_2026 : Adapted H-SAC (Abdolkhani & Hamouda, IEEE IoT-J, Feb. 2026) —
                         high-level discrete SAC (channel + OL/UL/Defer) + low-level continuous SAC
                         (UL transmit power scale in [0.05, 1.0]), predictive guidance neutralized.
  2. reactive_ddqn     : Matched Reactive Mixed-Mode DDQN — identical DDQN architecture & 77-dim
                         interface, predictive guidance neutralized.
  3. proposed_ddqn     : Proposed DDQN (Joint) — identical DDQN architecture + 77-dim full guidance
                         (frozen Attention-LSTM DQI T00 + frozen Attention-LSTM occupancy h=1).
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
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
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

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cvn_rl.agents.shared_multi import create_shared_agent
from cvn_rl.experiments.r5c2_v2.data import raw_features, target_values
from cvn_rl.experiments.r5c2_v2.environment import PhysicalAccessEnv, STATE, environment_config
from cvn_rl.experiments.r5c2_v2.guidance import fill_dqi
from cvn_rl.experiments.r5c2_v2.physics import generate
from cvn_rl.experiments.r5c2_v2.predictor import FrozenDQIV2
from cvn_rl.experiments.r5c2_v2.protocol import read_json, file_hash, array_hash
from cvn_rl.predictors.attention_lstm import AttentionLSTMIdlePredictor
from cvn_rl.simulation.actions import decode_action

from hsac_agent import AdaptedHSACAgent

METHODS = ("adapted_hsac_2026", "reactive_ddqn", "proposed_ddqn")

R5C2_ROOT = EXP_REPO / "results" / "revision_round2" / "r2_r05c02_dqi_sensitivity_v2"
OCC_MODEL_PATH = EXP_REPO / "results" / "revision_round2" / "r5c1_framework_comparison_v1" / "shared_models" / "PU" / "model.pt"
OCC_EXPECTED_SHA256 = "b1ce2c284a54217c954a1042a9d75c5dd7b86bc5566c3303da86afc8c32100f7"


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def base_entry() -> dict[str, Any]:
    """Build exact Panel A/B matched physical & traffic configuration (N=M=10, 60 km/h, 160 Mbps, Markov PU)."""
    cfg = read_json(EXP_REPO / "configs" / "r2_r05c02_dqi_sensitivity_v2.json")
    cfg = copy.deepcopy(cfg)
    cfg["num_channels"] = 10
    cfg["rl_num_vehicles"] = 10
    cfg["traffic"] = {
        "family": "fixed_markov",
        "p01": 0.2,
        "p10": 0.2,
        "sensing_pd": 0.9,
        "sensing_pfa": 0.1,
    }
    cfg["packet_traffic"] = {
        "arrival_probability": 0.50,
        "queue_capacity_packets": 10,
        "packet_size_bits": 32000,
    }
    cfg["prediction"]["update_slots"] = 1
    cfg["freshness"]["main_update_slots"] = 10
    return cfg


def load_frozen_dqi(device: str = "cpu") -> tuple[FrozenDQIV2, float, dict[str, Any]]:
    models = read_json(R5C2_ROOT / "model_index.json")
    t00 = models["T00"]
    pre = read_json(R5C2_ROOT / "data" / "preprocessing.json")
    model = FrozenDQIV2(t00["model_path"], t00["identity"], pre, device=device)
    meta = read_json(Path(t00["model_path"]).with_suffix(".meta.json"))
    return model, float(meta["r_ref_mbps"]), t00


def fill_theta_safe(bundle, trace, entry, device: str = "cpu") -> dict[str, Any]:
    """Use the exact matched Markov PU frozen predictor from Panel A/B (r5c1_framework_comparison_v1/shared_models/PU)."""
    c = entry["prediction"]
    model = AttentionLSTMIdlePredictor(1, 64, 1, 64, 0.1, 1).to(device)
    model.load_state_dict(torch.load(OCC_MODEL_PATH, map_location=device, weights_only=True))
    model.eval().requires_grad_(False)

    # Panel A/B PU predictor takes 50-slot idle history (1 - occupancy) and directly outputs P(idle)
    idle = (1.0 - bundle.arrays["occupancy"][: bundle.slots]).astype(np.float32)
    h = int(c["history_slots"])
    slots = idle.shape[0]
    m = idle.shape[1]
    theta = np.full((slots, m), 0.5, dtype=np.float64)
    if slots > h:
        # sliding_window_view(idle, h, axis=0) has shape (n_windows, m, h); do NOT transpose!
        x = np.lib.stride_tricks.sliding_window_view(idle, h, axis=0)[:-1]
        n_windows = x.shape[0]
        flat_x = np.ascontiguousarray(x).reshape(-1, h, 1)
        preds = np.empty((flat_x.shape[0],), dtype=np.float32)
        chunk = 512
        with torch.no_grad():
            for start in range(0, flat_x.shape[0], chunk):
                end = min(start + chunk, flat_x.shape[0])
                bt = torch.as_tensor(flat_x[start:end], dtype=torch.float32, device=device)
                preds[start:end] = model(bt).cpu().numpy().reshape(-1)
        y = preds.reshape(n_windows, m)
        step = int(c["update_slots"])
        for t in range(h, slots):
            s = h + ((t - h) // step) * step
            theta[t] = y[s - h]
    trace.theta[:] = theta
    return {"model_sha256": file_hash(OCC_MODEL_PATH), "theta_hash": array_hash({"theta": theta})}


def evaluate_frozen_predictors(bundle, trace, dqi_model: FrozenDQIV2, entry: dict[str, Any], r_ref: float) -> dict[str, Any]:
    """Gate 1 predictor check on Markov PU + N=10, M=10."""
    occ = bundle.arrays["occupancy"][: bundle.slots].astype(np.float64)
    idle_true = 1.0 - occ
    h = int(entry["prediction"]["history_slots"])
    valid_theta = trace.theta[h:]
    valid_idle = idle_true[h:]
    brier_model = float(np.mean((valid_theta - valid_idle) ** 2))
    acc_model = float(np.mean((valid_theta >= 0.5) == (valid_idle >= 0.5)))
    p_idle_emp = float(np.mean(valid_idle))
    brier_prior = float(np.mean((p_idle_emp - valid_idle) ** 2))

    # Markov analytical reference (p01=0.2, p10=0.2 -> P(idle_t | obs_{t-1}))
    prev_occ = occ[h - 1 : -1]
    p_idle_markov = np.where(prev_occ > 0.5, 0.2, 0.8)
    brier_markov = float(np.mean((p_idle_markov - valid_idle) ** 2))
    acc_markov = float(np.mean((p_idle_markov >= 0.5) == (valid_idle >= 0.5)))

    target_cfg = {"qv": 0.10, "qt": 0.10, "horizon_ms": 100, "delay_ms": 5.0}
    feats = raw_features(bundle)[: bundle.slots]
    anchors = np.arange(200, max(201, bundle.slots - 110), 10)
    z_true = target_values(bundle, anchors, target_cfg)
    y_true = np.clip(z_true / r_ref, 0.0, 1.0)
    y_pred = dqi_model.predict_windows(feats, anchors, batch_size=128)
    dqi_mse_model = float(np.mean((y_pred - y_true) ** 2))
    dqi_mse_prior = float(np.mean((np.mean(y_true) - y_true) ** 2))
    # Per-slot channel ranking Spearman correlation (relevant for channel selection)
    rhos = []
    for i in range(y_true.shape[0]):
        if np.std(y_true[i]) > 1e-9 and np.std(y_pred[i]) > 1e-9:
            r, _ = scipy_stats.spearmanr(y_pred[i], y_true[i])
            if np.isfinite(r):
                rhos.append(float(r))
    dqi_spearman = float(np.mean(rhos)) if rhos else 0.0

    return {
        "occupancy_acc": acc_model,
        "occupancy_brier": brier_model,
        "occupancy_empirical_prior_brier": brier_prior,
        "occupancy_markov_ref_acc": acc_markov,
        "occupancy_markov_ref_brier": brier_markov,
        "occupancy_beats_prior": brier_model < brier_prior,
        "dqi_mse": dqi_mse_model,
        "dqi_constant_prior_mse": dqi_mse_prior,
        "dqi_rank_spearman": dqi_spearman,
        "dqi_beats_prior": dqi_mse_model < dqi_mse_prior,
    }


def prepare_trace(bundle, entry: dict[str, Any], dqi_model: FrozenDQIV2):
    trace = bundle.trace()
    theta_info = fill_theta_safe(bundle, trace, entry, device="cpu")
    dqi_cfg = {"scale": 1.0, "rule": "exp"}
    dqi_info = fill_dqi(bundle, trace, dqi_model, entry["freshness"]["main_update_slots"], dqi_cfg, entry)
    return trace, theta_info, dqi_info


def make_env_config(entry: dict[str, Any], guidance_enabled: bool, r_ref: float) -> dict[str, Any]:
    cfg = environment_config(entry, baseline=(not guidance_enabled), reference=r_ref)
    cfg["num_vehicles"] = 10
    cfg["num_channels"] = 10
    cfg["action_mask_thresholds"] = {
        "sensing_idle_min": 0.5,
        "underlay_power_cap_min": 0.2,
        "overlay_theta_min": None,
        "underlay_theta_min": None,
    }
    return cfg


class MixedModePanelCEnv(PhysicalAccessEnv):
    """Unified 77-dim Eqs. (29)-(30) environment supporting optional continuous UL power scaling for H-SAC."""

    def __init__(self, trace, config, bundle, guidance_enabled: bool, score_start: int = 0) -> None:
        self.guidance_enabled = bool(guidance_enabled)
        super().__init__(trace, config, bundle, score_start=score_start)
        self.use_dqi = self.guidance_enabled
        self.use_prediction = self.guidance_enabled

    def _observations(self) -> np.ndarray:
        t = min(self.t, self.trace.slots - 1)
        n = self.trace.num_vehicles
        m = self.trace.num_channels

        age = self.trace.dqi_age[t] / 1000.0 if self.use_dqi else np.zeros(m, dtype=np.float64)
        channel = np.zeros((n, m), dtype=np.float64)
        valid = np.flatnonzero(self.current_channels >= 0)
        channel[valid, self.current_channels[valid]] = 1.0

        reference = self.config["current_cqi_reference_mbps"]
        cqi = np.clip(self.trace.quality_mbps[t - 1] / reference, 0.0, 1.0) if t else np.full((n, m), 0.5)
        shared = lambda a: np.repeat(np.asarray(a, dtype=np.float64)[None, :], n, axis=0)

        fresh_dqi = shared(self.trace.fresh_dqi[t] if self.use_dqi else np.full(m, 0.5))
        theta = shared(self.trace.theta[t] if self.use_prediction else np.full(m, 0.5))
        dqi_avail = float(self.use_dqi and np.any(self.trace.dqi_source_slot[t] >= 0))
        pred_avail = 1.0 if self.use_prediction else 0.0

        blocks = {
            "fresh_dqi": fresh_dqi,
            "theta": theta,
            "current_cqi": cqi,
            "current_channel": channel,
            "dwell_remaining": (self.dwell_remaining / max(self.minimum_dwell_slots, 1))[:, None],
            "blackout_remaining": (self.blackout_remaining / max(self.switch_blackout_slots, 1))[:, None],
            "queue_occupancy": np.array([len(q) / self.queue_capacity for q in self.queues], dtype=np.float64)[:, None],
            "hol_age": np.clip(self._hol_ages() / self.hol_age_scale_slots, 0.0, 1.0)[:, None],
            "previous_channel_load": shared(self.previous_channel_load),
            "vehicle_context": ((np.arange(n, dtype=np.float64) + 0.5) / n)[:, None],
            "dqi_available": np.full((n, 1), dqi_avail, dtype=np.float64),
            "prediction_available": np.full((n, 1), pred_avail, dtype=np.float64),
            "power_cap": self.trace.power_cap[t],
            "dqi_age": shared(age),
        }
        return np.concatenate([blocks[k] for k in self.state_features], axis=1)

    def step(self, action_indices, ul_power_scales=None):
        raw = np.asarray(action_indices, int)
        t = self.t
        n = self.trace.num_vehicles
        m = self.trace.num_channels
        if raw.shape != (n,):
            raise ValueError("one action per VT required")
        if ul_power_scales is None:
            scales = np.ones(n, dtype=np.float64)
        else:
            scales = np.asarray(ul_power_scales, dtype=np.float64)
            if scales.shape != (n,) or np.any(~np.isfinite(scales)) or np.any(scales <= 0.0) or np.any(scales > 1.0 + 1e-6):
                raise ValueError("ul_power_scales must be finite in (0, 1]")
            scales = np.clip(scales, 1e-4, 1.0)

        info = self.agent_infos()
        if any(not item["action_mask"][a] for item, a in zip(info, raw)):
            raise ValueError("infeasible action supplied")

        requested = [decode_action(int(a), m) for a in raw]
        decoded, _, _, _ = self._resolve_switching_actions(requested)
        active = np.array([a.channel >= 0 and a.mode != "no_access" and bool(self.queues[i]) for i, a in enumerate(decoded)])
        channels = np.array([a.channel if active[i] else -1 for i, a in enumerate(decoded)])
        modes = np.array([a.mode if active[i] else "no_access" for i, a in enumerate(decoded)])

        transmitted = np.zeros(n, bool)
        contenders = np.zeros(m, int)
        for channel in range(m):
            users = np.flatnonzero(active & (channels == channel))
            contenders[channel] = len(users)
            if len(users):
                transmitted[users[np.argmin(self.trace.contention_priority[t, users, channel])]] = True

        lost = active & ~transmitted
        power = np.zeros(n)
        served = np.zeros(n)
        completed = np.zeros(n, int)
        rates = np.zeros(n)
        interference = np.zeros(m)
        overlay_busy = np.zeros(n, bool)
        selected = np.full(n, np.nan)
        busy = self.trace.occupancy[t]
        maximum = self.config["underlay_power"]["p_max_mw"]
        ceiling = self.config["underlay_power"]["service_power_ceiling_fraction"]
        self.window_completed.fill(0)

        for v in np.flatnonzero(active):
            channel = channels[v]
            selected[v] = self.trace.fresh_dqi[t, channel]
            self.current_channels[v] = channel
            if not transmitted[v]:
                continue
            if modes[v] == "overlay":
                power[v] = maximum
            else:
                ul_cap = min(self.trace.transmit_power_cap_mw[t, v, channel], ceiling * maximum)
                power[v] = scales[v] * ul_cap
            interference[channel] += power[v] * self.trace.su_pu_gain_true[t, v, channel]
            overlay_busy[v] = modes[v] == "overlay" and busy[channel]
            rates[v] = self.physical_rate(t, v, channel, power[v], busy[channel], modes[v])
            served[v] = self._serve_queue(v, rates[v] * 1000.0, completed)

        channel_violation = busy & (interference > self.trace.pu_threshold_mw[t])
        underlay = (modes == "underlay") & transmitted
        underlay_violation = np.array([underlay[v] and channel_violation[channels[v]] for v in range(n)])
        access = overlay_busy | underlay_violation
        reward = self._physical_reward(served, lost, access, selected)

        record = {
            "t": t,
            "served_bits": served,
            "packet_generated": self._arrivals_this_slot.copy(),
            "packet_dropped": self._drops_this_slot.copy(),
            "packet_completed": completed,
            "window_arrival_completed": self.window_completed.copy(),
            "transmitted": transmitted,
            "attempted": active,
            "contention_lost": lost,
            "pu_access_violation": access,
            "pu_violation_per_channel": channel_violation,
            "pu_busy_channels": busy.copy(),
            "actual_interference_mw": interference,
            "transmit_power_mw": power,
            "ul_scale_applied": scales * underlay.astype(np.float64),
            "queue_lengths": np.array([len(q) for q in self.queues]),
            "mean_reward": float(np.mean(reward)),
            "underlay_transmitted": underlay,
            "overlay_transmitted": transmitted & (modes == "overlay"),
            "vt_throughput_per_vehicle": rates,
        }
        self.previous_channel_load = contenders / max(n, 1)
        self._advance_switch_timers()
        self.t += 1
        done = self.t >= self.trace.slots
        if not done:
            self._apply_arrivals(self.t)
        else:
            self._arrivals_this_slot.fill(0)
            self._drops_this_slot.fill(0)
        return self._observations(), reward, done, record


def verify_gate1_masks_and_neutralization(bundle, trace, entry: dict[str, Any], r_ref: float, check_slots: int = 350) -> dict[str, Any]:
    """Gate 1: Verify 77-dim obs, zero guidance leakage on non-guided methods, bit-exact masks, and UL cap bound."""
    env_full = MixedModePanelCEnv(trace, make_env_config(entry, True, r_ref), bundle, guidance_enabled=True)
    env_neut = MixedModePanelCEnv(trace, make_env_config(entry, False, r_ref), bundle, guidance_enabled=False)

    obs_f, _ = env_full.reset()
    obs_n, _ = env_neut.reset()
    assert obs_f.shape == (10, 77) and obs_n.shape == (10, 77), f"Unexpected obs shape: {obs_f.shape}, {obs_n.shape}"

    rng = np.random.default_rng(12345)
    ol_feasible = 0
    ul_feasible = 0
    backlogged = 0
    max_cap_excess = 0.0
    m = 10
    p_max = float(entry["physics"]["p_max_mw"])
    ceiling = float(entry["physics"]["underlay_ceiling_fraction"])

    for t in range(min(check_slots, trace.slots - 1)):
        # Neutralization checks
        assert np.allclose(obs_n[:, 0:10], 0.5), "fresh_dqi leaked into neutralized obs"
        assert np.allclose(obs_n[:, 10:20], 0.5), "theta leaked into neutralized obs"
        assert np.allclose(obs_n[:, 55:56], 0.0), "dqi_available leaked"
        assert np.allclose(obs_n[:, 56:57], 0.0), "prediction_available leaked"
        assert np.allclose(obs_n[:, 67:77], 0.0), "dqi_age leaked"
        # Non-guidance base features must match bit-for-bit
        assert np.allclose(obs_f[:, 20:55], obs_n[:, 20:55]), "base features mismatch [20:55]"
        assert np.allclose(obs_f[:, 57:67], obs_n[:, 57:67]), "power_cap mismatch [57:67]"

        inf_f = env_full.agent_infos()
        inf_n = env_neut.agent_infos()
        actions = []
        scales = rng.uniform(0.05, 1.0, size=10)
        for v in range(10):
            mf = np.asarray(inf_f[v]["action_mask"], bool)
            mn = np.asarray(inf_n[v]["action_mask"], bool)
            assert np.array_equal(mf, mn), f"action_mask mismatch at t={t}, v={v}"
            assert np.array_equal(
                np.asarray(inf_f[v]["raw_action_mask"], bool),
                np.asarray(inf_n[v]["raw_action_mask"], bool),
            ), f"raw_action_mask mismatch at t={t}, v={v}"
            if len(env_full.queues[v]) > 0:
                backlogged += 1
                if np.any(mf[1::2]):
                    ol_feasible += 1
                if np.any(mf[2::2]):
                    ul_feasible += 1
            legal = np.flatnonzero(mf)
            actions.append(int(rng.choice(legal)))

        obs_f, rew_f, done_f, rec_f = env_full.step(actions, ul_power_scales=scales)
        obs_n, rew_n, done_n, rec_n = env_neut.step(actions, ul_power_scales=scales)
        assert np.allclose(rew_f, rew_n, atol=1e-9), f"reward mismatch for identical actions at t={t}"
        assert np.array_equal(rec_f["transmitted"], rec_n["transmitted"]), "transmitted mismatch"
        assert np.array_equal(rec_f["pu_access_violation"], rec_n["pu_access_violation"]), "PU violation mismatch"
        # Verify UL power strictly bounded by min(cap_mw, ceiling * p_max)
        for v in np.flatnonzero(rec_f["underlay_transmitted"]):
            ch = (actions[v] - 1) // 2
            cap_limit = min(trace.transmit_power_cap_mw[t, v, ch], ceiling * p_max)
            excess = float(rec_f["transmit_power_mw"][v] - cap_limit)
            if excess > max_cap_excess:
                max_cap_excess = excess
        if done_f:
            break

    assert max_cap_excess <= 1e-12, f"UL power exceeded cap limit by {max_cap_excess}"
    return {
        "checked_slots": min(check_slots, trace.slots - 1),
        "backlogged_vt_slots": backlogged,
        "ol_any_feasible_rate": ol_feasible / max(backlogged, 1),
        "ul_any_feasible_rate": ul_feasible / max(backlogged, 1),
        "max_ul_cap_excess_mw": max_cap_excess,
        "passed": True,
    }


def make_agent(method: str, seed: int):
    if method == "adapted_hsac_2026":
        return AdaptedHSACAgent(obs_dim=77, num_channels=10, num_actions=21, seed=seed, device="cpu")
    if method in ("reactive_ddqn", "proposed_ddqn"):
        ag = create_shared_agent(
            "ddqn_no_esn",
            10,
            10,
            seed,
            {"learning_rate": 0.001, "gamma": 0.97},
        )
        ag.device = torch.device("cpu")
        return ag
    raise ValueError(f"Unknown method: {method}")


def agent_param_hash(agent) -> str:
    if hasattr(agent, "parameter_hash"):
        return str(agent.parameter_hash())
    return "unknown"


def train_and_eval_single(
    method: str,
    seed: int,
    train_bundle,
    train_trace,
    eval_bundles: list,
    eval_traces: list,
    entry: dict[str, Any],
    r_ref: float,
    warmup_slots: int = 250,
) -> dict[str, Any]:
    guidance_enabled = method == "proposed_ddqn"
    is_hsac = method == "adapted_hsac_2026"
    agent = make_agent(method, seed=seed * 101 + METHODS.index(method) * 17)

    # ---- Training ----
    t0 = time.perf_counter()
    env = MixedModePanelCEnv(train_trace, make_env_config(entry, guidance_enabled, r_ref), train_bundle, guidance_enabled=guidance_enabled)
    obs, infos = env.reset()
    if is_hsac:
        agent.reset_episode(10)
    else:
        agent.set_eval_mode(False)
        agent.reset_episode()
    done = False
    while not done:
        if is_hsac:
            masks = np.stack([np.asarray(item["action_mask"], bool) for item in infos], axis=0)
            actions, ul_scales = agent.select_actions(obs, masks, evaluate=False)
            next_obs, reward, done, _ = env.step(actions, ul_power_scales=ul_scales)
            next_infos = env.agent_infos()
            next_masks = np.stack([np.asarray(item["action_mask"], bool) for item in next_infos], axis=0)
            agent.observe_batch(obs, actions, ul_scales, reward, next_obs, done, masks, next_masks)
        else:
            actions = agent.select_actions(obs, infos)
            next_obs, reward, done, _ = env.step(actions)
            next_infos = env.agent_infos()
            agent.observe_batch(obs, actions, reward, next_obs, done, infos, next_infos)
        obs, infos = next_obs, next_infos
    train_seconds = time.perf_counter() - t0
    hash_before_eval = agent_param_hash(agent)

    # ---- Evaluation on held-out episodes ----
    t1 = time.perf_counter()
    if not is_hsac:
        agent.set_eval_mode(True)
    ep_metrics = []
    ledger_ok_all = True
    for eb, et in zip(eval_bundles, eval_traces):
        eenv = MixedModePanelCEnv(et, make_env_config(entry, guidance_enabled, r_ref), eb, guidance_enabled=guidance_enabled, score_start=warmup_slots)
        obs, infos = eenv.reset()
        if is_hsac:
            agent.reset_episode(10)
        else:
            agent.reset_episode()

        served_bits = 0.0
        gen_pkts = 0
        drop_pkts = 0
        comp_pkts = 0
        tx_cnt = 0
        att_cnt = 0
        cl_cnt = 0
        pu_acc_viol = 0
        pu_busy_ch_slots = 0
        pu_viol_ch_slots = 0
        ol_tx = 0
        ul_tx = 0
        defer_cnt = 0
        ul_scales_collected = []
        carry_in = 0

        done = False
        while not done:
            slot = eenv.t
            if slot == warmup_slots:
                carry_in = sum(sum(pkt[1] < warmup_slots for pkt in q) for q in eenv.queues)
            if is_hsac:
                masks = np.stack([np.asarray(item["action_mask"], bool) for item in infos], axis=0)
                actions, ul_scales = agent.select_actions(obs, masks, evaluate=True)
                next_obs, _, done, rec = eenv.step(actions, ul_power_scales=ul_scales)
            else:
                actions = agent.select_actions(obs, infos)
                next_obs, _, done, rec = eenv.step(actions)
            next_infos = eenv.agent_infos()

            if slot >= warmup_slots:
                served_bits += float(np.sum(rec["served_bits"]))
                gen_pkts += int(np.sum(rec["packet_generated"]))
                drop_pkts += int(np.sum(rec["packet_dropped"]))
                comp_pkts += int(np.sum(rec["packet_completed"]))
                tx_cnt += int(np.sum(rec["transmitted"]))
                att_cnt += int(np.sum(rec["attempted"]))
                cl_cnt += int(np.sum(rec["contention_lost"]))
                pu_acc_viol += int(np.sum(rec["pu_access_violation"]))
                pu_busy_ch_slots += int(np.sum(rec["pu_busy_channels"]))
                pu_viol_ch_slots += int(np.sum(rec["pu_violation_per_channel"]))
                ol_tx += int(np.sum(rec["overlay_transmitted"]))
                ul_tx += int(np.sum(rec["underlay_transmitted"]))
                defer_cnt += int(np.sum(actions == 0))
                if is_hsac:
                    ul_mask = rec["underlay_transmitted"]
                    if np.any(ul_mask):
                        ul_scales_collected.extend(rec["ul_scale_applied"][ul_mask].tolist())
            obs, infos = next_obs, next_infos

        carry_out = sum(len(q) for q in eenv.queues)
        if gen_pkts + carry_in != drop_pkts + comp_pkts + carry_out:
            ledger_ok_all = False

        scored_slots = max(et.slots - warmup_slots, 1)
        sys_g = served_bits / (scored_slots * 1e-3) / 1e6
        vt_g = sys_g / 10.0
        plr = drop_pkts / max(gen_pkts, 1)
        v_pu = pu_acc_viol / max(tx_cnt, 1)
        pu_act = pu_viol_ch_slots / max(pu_busy_ch_slots, 1)
        cl = cl_cnt / max(att_cnt, 1)
        tot_dec = scored_slots * 10
        ep_metrics.append({
            "per_vt_goodput_mbps": vt_g,
            "system_goodput_mbps": sys_g,
            "plr": plr,
            "pu_access_violation_rate": v_pu,
            "pu_active_interference_rate": pu_act,
            "contention_loss_rate": cl,
            "ol_tx": ol_tx,
            "ul_tx": ul_tx,
            "defer_frac": defer_cnt / max(tot_dec, 1),
            "ul_scale_mean": float(np.mean(ul_scales_collected)) if ul_scales_collected else 1.0,
            "ul_scale_std": float(np.std(ul_scales_collected)) if ul_scales_collected else 0.0,
        })

    eval_seconds = time.perf_counter() - t1
    hash_after_eval = agent_param_hash(agent)
    frozen_ok = hash_before_eval == hash_after_eval

    def mean_key(k: str) -> float:
        return float(np.mean([e[k] for e in ep_metrics]))

    health = {}
    if is_hsac:
        health = {
            "high_updates": agent.high_updates,
            "low_updates": agent.low_updates,
            "last_high_critic_loss": agent.last_high_critic_loss,
            "last_high_actor_loss": agent.last_high_actor_loss,
            "last_low_critic_loss": agent.last_low_critic_loss,
            "last_low_actor_loss": agent.last_low_actor_loss,
            "ul_scale_mean": mean_key("ul_scale_mean"),
            "ul_scale_std": mean_key("ul_scale_std"),
            "defer_frac": mean_key("defer_frac"),
            "param_counts": agent.parameter_counts(),
            "losses_finite": bool(
                np.isfinite(agent.last_high_critic_loss)
                and np.isfinite(agent.last_high_actor_loss)
                and (agent.low_updates == 0 or (np.isfinite(agent.last_low_critic_loss) and np.isfinite(agent.last_low_actor_loss)))
            ),
        }

    res = {
        "method": method,
        "seed": int(seed),
        "train_slots": int(train_trace.slots),
        "eval_episodes": len(eval_traces),
        "eval_slots": int(eval_traces[0].slots),
        "train_seconds": train_seconds,
        "eval_seconds": eval_seconds,
        "per_vt_goodput_mbps": mean_key("per_vt_goodput_mbps"),
        "system_goodput_mbps": mean_key("system_goodput_mbps"),
        "plr": mean_key("plr"),
        "pu_access_violation_rate": mean_key("pu_access_violation_rate"),
        "pu_active_interference_rate": mean_key("pu_active_interference_rate"),
        "contention_loss_rate": mean_key("contention_loss_rate"),
        "ol_tx_mean": mean_key("ol_tx"),
        "ul_tx_mean": mean_key("ul_tx"),
        "defer_frac": mean_key("defer_frac"),
        "ul_scale_mean": mean_key("ul_scale_mean"),
        "ul_scale_std": mean_key("ul_scale_std"),
        "parameter_hash_before": hash_before_eval,
        "parameter_hash_after": hash_after_eval,
        "parameter_hash_frozen": frozen_ok,
        "ledger_ok": ledger_ok_all,
        "hsac_health": health,
    }
    del env, agent
    gc.collect()
    return res


def paired_summary(diffs: list[float]) -> dict[str, Any]:
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n > 1 and sd > 0.0:
        tcrit = float(scipy_stats.t.ppf(0.975, df=n - 1))
        hw = tcrit * sd / math.sqrt(n)
        dz = mean / sd
        _, pt_p = scipy_stats.ttest_1samp(arr, 0.0)
        pt_p = float(pt_p)
    else:
        hw = 0.0
        dz = 0.0
        pt_p = 1.0
    # Exact sign-flip permutation p-value
    obs_abs = abs(mean)
    ge = 0
    total = 2 ** n
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        if abs(float(np.mean(arr * np.asarray(signs)))) >= obs_abs - 1e-12:
            ge += 1
    exact_p = ge / total
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "ci95": [mean - hw, mean + hw],
        "dz": dz,
        "exact_p": exact_p,
        "paired_t_p": pt_p,
        "raw": [float(x) for x in arr],
    }


def aggregate_outputs(out_dir: Path) -> None:
    runs_dir = out_dir / "runs"
    rows = []
    if runs_dir.exists():
        for rdir in sorted(runs_dir.iterdir()):
            rf = rdir / "result.json"
            if rf.exists():
                rows.append(json.loads(rf.read_text(encoding="utf-8")))
    if not rows:
        return

    fieldnames = [
        "method", "seed", "train_slots", "eval_episodes", "eval_slots",
        "train_seconds", "eval_seconds", "per_vt_goodput_mbps", "system_goodput_mbps",
        "plr", "pu_access_violation_rate", "pu_active_interference_rate",
        "contention_loss_rate", "ol_tx_mean", "ul_tx_mean", "defer_frac",
        "ul_scale_mean", "ul_scale_std", "parameter_hash_frozen", "ledger_ok",
    ]
    csv_path = out_dir / "summary_rows.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fieldnames})

    by_ms = {(r["method"], int(r["seed"])): r for r in rows}
    contrasts = {}
    pairs = [
        ("proposed_minus_hsac2026", "proposed_ddqn", "adapted_hsac_2026"),
        ("proposed_minus_reactive", "proposed_ddqn", "reactive_ddqn"),
        ("reactive_minus_hsac2026", "reactive_ddqn", "adapted_hsac_2026"),
    ]
    for cname, ma, mb in pairs:
        seeds = sorted(s for (m, s) in by_ms if m == ma and (mb, s) in by_ms)
        if not seeds:
            continue
        contrasts[cname] = {
            "seeds": seeds,
            "delta_G_mbps": paired_summary([by_ms[(ma, s)]["per_vt_goodput_mbps"] - by_ms[(mb, s)]["per_vt_goodput_mbps"] for s in seeds]),
            "delta_PLR_pp": paired_summary([(by_ms[(ma, s)]["plr"] - by_ms[(mb, s)]["plr"]) * 100.0 for s in seeds]),
            "delta_PU_active_pp": paired_summary([(by_ms[(ma, s)]["pu_active_interference_rate"] - by_ms[(mb, s)]["pu_active_interference_rate"]) * 100.0 for s in seeds]),
            "delta_V_pu_pp": paired_summary([(by_ms[(ma, s)]["pu_access_violation_rate"] - by_ms[(mb, s)]["pu_access_violation_rate"]) * 100.0 for s in seeds]),
            "delta_CL_pp": paired_summary([(by_ms[(ma, s)]["contention_loss_rate"] - by_ms[(mb, s)]["contention_loss_rate"]) * 100.0 for s in seeds]),
        }
    save_json(out_dir / "paired_contrasts.json", contrasts)


def run_experiment(
    mode: str,
    seeds: list[int],
    train_slots: int,
    eval_slots: int,
    eval_episodes: int,
    resume: bool,
) -> None:
    out_dir = THIS_DIR / ("pilot_outputs" if mode == "pilot" else "formal_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    entry = base_entry()
    dqi_model, r_ref, t00_meta = load_frozen_dqi(device="cpu")

    occ_sha = file_hash(OCC_MODEL_PATH)
    assert occ_sha == OCC_EXPECTED_SHA256, f"Occupancy model SHA mismatch: {occ_sha}"

    pilot_report: dict[str, Any] = {"mode": mode, "seeds": seeds, "gates": {}}
    warmup = 100 if mode == "pilot" else 250

    for s in seeds:
        print(f"=== [{mode.upper()}] Preparing shared physical traces for seed={s} (N=10, M=10, Markov PU, train={train_slots}, eval={eval_episodes}x{eval_slots}) ===", flush=True)
        train_b = generate(entry, s, train_slots, 10, f"r5c3_{mode}_train")
        train_tr, _, _ = prepare_trace(train_b, entry, dqi_model)

        eval_bs, eval_trs = [], []
        for ep in range(eval_episodes):
            eb = generate(entry, s * 1000 + ep + 1, eval_slots, 10, f"r5c3_{mode}_eval_{ep}")
            et, _, _ = prepare_trace(eb, entry, dqi_model)
            eval_bs.append(eb)
            eval_trs.append(et)

        if mode == "pilot":
            g1_b = generate(entry, s, 2000, 10, "r5c3_pilot_g1", future_slots=200)
            g1_tr, _, _ = prepare_trace(g1_b, entry, dqi_model)
            g1_pred = evaluate_frozen_predictors(g1_b, g1_tr, dqi_model, entry, r_ref)
            g1_mask = verify_gate1_masks_and_neutralization(eval_bs[0], eval_trs[0], entry, r_ref, check_slots=350)
            del g1_b, g1_tr
            print(
                f"[Gate 1 | seed={s}] Occ Acc={g1_pred['occupancy_acc']:.4f}, Brier={g1_pred['occupancy_brier']:.4f} "
                f"(prior={g1_pred['occupancy_empirical_prior_brier']:.4f}, Markov ref={g1_pred['occupancy_markov_ref_brier']:.4f}) | "
                f"DQI MSE={g1_pred['dqi_mse']:.4f} (prior={g1_pred['dqi_constant_prior_mse']:.4f}, rank_rho={g1_pred['dqi_rank_spearman']:.3f}) | "
                f"Masks bit-exact=True, OL_feas={g1_mask['ol_any_feasible_rate']:.3f}, UL_feas={g1_mask['ul_any_feasible_rate']:.3f}",
                flush=True,
            )
            pilot_report["gates"][f"seed_{s}_gate1"] = {"predictors": g1_pred, "masks": g1_mask}

        for method in METHODS:
            run_dir = out_dir / "runs" / f"{method}__s{s}"
            res_file = run_dir / "result.json"
            if resume and res_file.exists():
                print(f"[SKIP] {method} seed={s} already completed.", flush=True)
                continue
            print(f"[RUN] {method} | seed={s} ...", flush=True)
            res = train_and_eval_single(
                method=method,
                seed=s,
                train_bundle=train_b,
                train_trace=train_tr,
                eval_bundles=eval_bs,
                eval_traces=eval_trs,
                entry=entry,
                r_ref=r_ref,
                warmup_slots=warmup,
            )
            save_json(res_file, res)
            extra = ""
            if method == "adapted_hsac_2026":
                h = res["hsac_health"]
                extra = (
                    f" | H-SAC ul_scale={h['ul_scale_mean']:.2f}+-{h['ul_scale_std']:.2f}, "
                    f"OL/UL={res['ol_tx_mean']:.0f}/{res['ul_tx_mean']:.0f}, "
                    f"upd_H/L={h['high_updates']}/{h['low_updates']}, finite={h['losses_finite']}"
                )
            print(
                f"[DONE] {method:18s} s={s} | G={res['per_vt_goodput_mbps']:.2f} Mbps | "
                f"PLR={res['plr']*100:.2f}% | PU_act={res['pu_active_interference_rate']*100:.2f}% | "
                f"V_PU={res['pu_access_violation_rate']*100:.2f}% | CL={res['contention_loss_rate']*100:.2f}% | "
                f"ledger={res['ledger_ok']} frozen={res['parameter_hash_frozen']} ({res['train_seconds']:.1f}s){extra}",
                flush=True,
            )

        del train_b, train_tr, eval_bs, eval_trs
        gc.collect()
        aggregate_outputs(out_dir)

    if mode == "pilot":
        save_json(out_dir / "pilot_verification_report.json", pilot_report)
    save_json(out_dir / "protocol_meta.json", {
        "mode": mode,
        "methods": list(METHODS),
        "seeds": seeds,
        "train_slots": train_slots,
        "eval_episodes": eval_episodes,
        "eval_slots": eval_slots,
        "dqi_model_id": t00_meta.get("identity", "T00"),
        "occupancy_model_sha256": occ_sha,
        "r_ref_mbps": r_ref,
    })
    print(f"=== [{mode.upper()}] Complete. Outputs aggregated in {out_dir} ===", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["pilot", "formal"], default="pilot")
    p.add_argument("--seeds", type=str, default="")
    p.add_argument("--train-slots", type=int, default=0)
    p.add_argument("--eval-slots", type=int, default=0)
    p.add_argument("--eval-episodes", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--aggregate-only", action="store_true")
    args = p.parse_args()

    if args.aggregate_only:
        out_dir = THIS_DIR / ("pilot_outputs" if args.mode == "pilot" else "formal_outputs")
        aggregate_outputs(out_dir)
        print(f"Aggregated {out_dir}")
        return

    if args.mode == "pilot":
        seeds = [int(x) for x in args.seeds.split(",") if x.strip()] if args.seeds else [901, 902]
        train_slots = args.train_slots or 2000
        eval_slots = args.eval_slots or 1000
        eval_episodes = args.eval_episodes or 2
    else:
        seeds = [int(x) for x in args.seeds.split(",") if x.strip()] if args.seeds else [1, 2, 3, 4, 5]
        train_slots = args.train_slots or 30000
        eval_slots = args.eval_slots or 5000
        eval_episodes = args.eval_episodes or 5

    run_experiment(args.mode, seeds, train_slots, eval_slots, eval_episodes, args.resume)


if __name__ == "__main__":
    main()

