"""R5-C5, R6-C1 & R5-C6 (Part 2): Closed-Loop Measured Delay, Horizon Alignment & Imperfect BS History Runner.

Protocol:
  - N = 10 vehicles, M = 10 channels, 60 km/h 3GPP UMi LOS, p_arr = 0.50 (160 Mbps offered load),
    (Pd, Pfa) = (0.9, 0.1), random-priority MAC, unified 77-dim Eqs. (29)-(30) observation,
    guidance-free 21-action mask (overlay_theta_min=None).
  - Controller: ESN-DDQN (matching Table IX / Sec. V-L stress-test controller).
  - Measured delays from Table IX (N/M=10/10):
      * Occupancy BS processing (0.831 ms) + delivery (2.833 ms) -> delay_occ = 4 slots
      * DQI BS aggregation (1.300 ms) + pred (1.005 ms) + delivery (1.853 ms) -> delay_dqi = 4 slots
      * Cap BS compute (0.201 ms) + delivery (0.608 ms) -> delay_cap = 1 slot
  - Horizon alignment:
      * Unaligned h=1 under 4-slot delay predicts slot t-4 (expired by 4 slots at decision slot t).
      * Aligned h=5 (1 + 4 slots) predicts slot t from BS history ending at t-5 (aligned to decision time t).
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

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from scipy import stats as scipy_stats
import torch
import torch.nn as nn

EXP_REPO = Path(__file__).resolve().parents[2]
if str(EXP_REPO / "src") not in sys.path:
    sys.path.insert(0, str(EXP_REPO / "src"))

THIS_DIR = Path(__file__).resolve().parent

from cvn_rl.agents.shared_multi import create_shared_agent
from cvn_rl.experiments.r5c2_v2.environment import PhysicalAccessEnv, environment_config
from cvn_rl.experiments.r5c2_v2.guidance import fill_dqi
from cvn_rl.experiments.r5c2_v2.physics import generate
from cvn_rl.experiments.r5c2_v2.predictor import FrozenDQIV2
from cvn_rl.experiments.r5c2_v2.protocol import read_json, file_hash
from cvn_rl.predictors.attention_lstm import AttentionLSTMIdlePredictor
from cvn_rl.simulation.traffic import generate_occupancy

R5C2_ROOT = EXP_REPO / "results" / "revision_round2" / "r2_r05c02_dqi_sensitivity_v2"
OCC_H1_PERIODIC_PATH = EXP_REPO / "models" / "attention_lstm_bs_occupancy_h1.pt"
OCC_H1_MARKOV_PATH = EXP_REPO / "results" / "revision_round2" / "r5c1_framework_comparison_v1" / "shared_models" / "PU" / "model.pt"

ARMS_BY_TRAFFIC = {
    "periodic_with_jitter": (
        "ideal_zero_delay",
        "delayed_unaligned_h1",
        "delayed_aligned_h5",
        "bs_err10",
        "bs_miss30",
        "dqi_only_delayed",
    ),
    "fixed_markov": (
        "ideal_zero_delay",
        "delayed_unaligned_h1",
        "delayed_aligned_h5",
        "dqi_only_delayed",
    ),
}


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def base_entry(traffic_family: str) -> dict[str, Any]:
    cfg = read_json(EXP_REPO / "configs" / "r2_r05c02_dqi_sensitivity_v2.json")
    cfg = copy.deepcopy(cfg)
    cfg["num_channels"] = 10
    cfg["rl_num_vehicles"] = 10
    if traffic_family == "periodic_with_jitter":
        cfg["traffic"] = {
            "family": "periodic_with_jitter",
            "period_slots": 50,
            "busy_slots": 20,
            "jitter_slots": 5,
            "sensing_pd": 0.9,
            "sensing_pfa": 0.1,
        }
    elif traffic_family == "fixed_markov":
        cfg["traffic"] = {
            "family": "fixed_markov",
            "p01": 0.2,
            "p10": 0.2,
            "sensing_pd": 0.9,
            "sensing_pfa": 0.1,
        }
    else:
        raise ValueError(traffic_family)
    cfg["packet_traffic"] = {
        "arrival_probability": 0.50,
        "queue_capacity_packets": 10,
        "packet_size_bits": 32000,
    }
    cfg["prediction"]["update_slots"] = 1
    cfg["freshness"]["main_update_slots"] = 10
    return cfg


def load_frozen_dqi() -> tuple[FrozenDQIV2, float]:
    models = read_json(R5C2_ROOT / "model_index.json")
    t00 = models["T00"]
    pre = read_json(R5C2_ROOT / "data" / "preprocessing.json")
    model = FrozenDQIV2(t00["model_path"], t00["identity"], pre, device="cpu")
    meta = read_json(Path(t00["model_path"]).with_suffix(".meta.json"))
    return model, float(meta["r_ref_mbps"])


def train_or_load_h5_predictor(traffic_family: str, model_dir: Path) -> Path:
    """Train or load a frozen h=5 AttentionLSTMIdlePredictor (same 64/64 arch as h=1) for horizon-aligned prediction."""
    model_path = model_dir / f"occ_h5_{traffic_family}.pt"
    if model_path.exists():
        return model_path

    model_dir.mkdir(parents=True, exist_ok=True)
    entry = base_entry(traffic_family)
    torch.manual_seed(20261214)
    rng = np.random.default_rng(20261214)

    # Generate 6 independent 10,000-slot training traces + 2 validation traces
    def build_xy(seeds: list[int], slots: int = 10000) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for s in seeds:
            tr_rng = np.random.default_rng(s)
            occ = generate_occupancy(slots, 10, entry["traffic"], tr_rng).astype(np.float32)
            idle = 1.0 - occ
            # History window [t-50 : t] predicts idle at t + 4 (i.e., horizon h = 5 from last observed slot t-1)
            # Sample every 5 slots for efficiency
            for t in range(50, slots - 5, 5):
                xs.append(idle[t - 50 : t].T)  # (10, 50)
                ys.append(idle[t + 4])          # (10,)
        x_arr = np.concatenate(xs, axis=0)[:, :, None]  # (N_win*10, 50, 1)
        y_arr = np.concatenate(ys, axis=0)[:, None]     # (N_win*10, 1)
        return x_arr, y_arr

    x_tr, y_tr = build_xy([7101, 7102, 7103, 7104, 7105, 7106])
    x_va, y_va = build_xy([7201, 7202])

    model = AttentionLSTMIdlePredictor(1, 64, 1, 64, 0.1, 1)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCELoss()

    best_val = float("inf")
    best_state = None
    batch = 512
    n_tr = len(x_tr)
    for epoch in range(12):
        model.train()
        perm = rng.permutation(n_tr)
        for i in range(0, n_tr, batch):
            idx = perm[i : i + batch]
            xb = torch.from_numpy(x_tr[idx])
            yb = torch.from_numpy(y_tr[idx])
            opt.zero_grad()
            pred = model(xb).clamp(1e-6, 1.0 - 1e-6)
            loss = loss_fn(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            preds = []
            for i in range(0, len(x_va), 1024):
                preds.append(model(torch.from_numpy(x_va[i : i + 1024])).numpy())
            vp = np.concatenate(preds, axis=0)
            vbce = float(-np.mean(y_va * np.log(np.clip(vp, 1e-7, 1 - 1e-7)) + (1 - y_va) * np.log1p(-np.clip(vp, 1e-7, 1 - 1e-7))))
        if vbce < best_val:
            best_val = vbce
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    torch.save(best_state, model_path)
    print(f"[Trained & froze h=5 predictor] {model_path.name} | best_val_BCE={best_val:.4f}", flush=True)
    return model_path


def compute_occ_predictions(
    bundle,
    traffic_family: str,
    model_path: Path,
    model_kind: str,
    seed: int,
    missing_rate: float = 0.0,
    error_rate: float = 0.0,
) -> np.ndarray:
    """Compute per-slot P(idle) from BS observed history (with optional missing/error)."""
    occ = bundle.arrays["occupancy"][: bundle.slots].astype(np.float32)
    idle_true = 1.0 - occ
    bs_obs = idle_true.copy()
    rng = np.random.default_rng(seed * 991 + int(missing_rate * 1000) + int(error_rate * 100))

    if missing_rate > 0.0:
        miss = rng.random(bs_obs.shape) < missing_rate
        for ch in range(bs_obs.shape[1]):
            last_v = 0.5
            for t in range(bs_obs.shape[0]):
                if miss[t, ch]:
                    bs_obs[t, ch] = last_v
                else:
                    last_v = bs_obs[t, ch]
    if error_rate > 0.0:
        flip = rng.random(bs_obs.shape) < error_rate
        bs_obs = np.where(flip, 1.0 - bs_obs, bs_obs)

    h = 50
    slots = bs_obs.shape[0]
    m = bs_obs.shape[1]
    theta = np.full((slots, m), 0.5, dtype=np.float64)
    if slots <= h:
        return theta

    ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
    model = AttentionLSTMIdlePredictor(1, 64, 1, 64, 0.1, 1)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        model.load_state_dict(ckpt["state_dict"])
    else:
        model.load_state_dict(ckpt)
    model.eval().requires_grad_(False)

    # All three models (periodic h=1, Markov h=1, and aligned h=5) take idle history and directly output P(idle)
    x = np.lib.stride_tricks.sliding_window_view(bs_obs, h, axis=0)[:-1]
    n_win = x.shape[0]
    flat_x = np.ascontiguousarray(x).reshape(-1, h, 1)
    preds = np.empty((flat_x.shape[0],), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(flat_x), 512):
            end = min(start + 512, len(flat_x))
            preds[start:end] = model(torch.from_numpy(flat_x[start:end])).numpy().reshape(-1)
    theta[h:] = preds.reshape(n_win, m)
    return theta


class DelayedClosedLoopEnv(PhysicalAccessEnv):
    """77-dim PhysicalAccessEnv with explicit Table IX processing+delivery delays for DQI, theta, and cap."""

    def __init__(
        self,
        trace,
        config,
        bundle,
        *,
        use_theta: bool,
        delay_dqi: int,
        delay_occ: int,
        delay_cap: int,
        score_start: int = 0,
    ) -> None:
        self.use_theta = bool(use_theta)
        self.delay_dqi = int(delay_dqi)
        self.delay_occ = int(delay_occ)
        self.delay_cap = int(delay_cap)
        super().__init__(trace, config, bundle, score_start=score_start)
        self.use_dqi = True
        self.use_prediction = self.use_theta

    def _dqi_at_vt(self, t: int) -> tuple[np.ndarray, np.ndarray, float]:
        t_src = max(0, t - self.delay_dqi)
        avail = float(np.any(self.trace.dqi_source_slot[t_src] >= 0))
        if avail <= 0.0:
            return np.full(self.trace.num_channels, 0.5), np.zeros(self.trace.num_channels), 0.0
        # Account for additional delivery delay in effective freshness age & decay
        raw_age = self.trace.dqi_age[t_src] + float(t - t_src)
        # Re-apply validity decay over extra delay if fresh_dqi already decayed at t_src
        extra_decay = np.exp(-float(t - t_src) / 100.0)
        dqi_val = 0.5 + (self.trace.fresh_dqi[t_src] - 0.5) * extra_decay
        return dqi_val, raw_age / 1000.0, 1.0

    def _theta_at_vt(self, t: int) -> tuple[np.ndarray, float]:
        if not self.use_theta:
            return np.full(self.trace.num_channels, 0.5), 0.0
        t_src = max(0, t - self.delay_occ)
        return self.trace.theta[t_src], 1.0

    def _cap_norm_at_vt(self, t: int) -> np.ndarray:
        t_src = max(0, t - self.delay_cap)
        return self.trace.power_cap[t_src]

    def _observations(self) -> np.ndarray:
        t = min(self.t, self.trace.slots - 1)
        n = self.trace.num_vehicles
        m = self.trace.num_channels
        channel = np.zeros((n, m), dtype=np.float64)
        valid = np.flatnonzero(self.current_channels >= 0)
        channel[valid, self.current_channels[valid]] = 1.0
        reference = self.config["current_cqi_reference_mbps"]
        cqi = np.clip(self.trace.quality_mbps[t - 1] / reference, 0.0, 1.0) if t else np.full((n, m), 0.5)
        shared = lambda a: np.repeat(np.asarray(a, dtype=np.float64)[None, :], n, axis=0)

        dqi_val, dqi_age, dqi_avail = self._dqi_at_vt(t)
        theta_val, pred_avail = self._theta_at_vt(t)
        cap_norm = self._cap_norm_at_vt(t)

        blocks = {
            "fresh_dqi": shared(dqi_val),
            "theta": shared(theta_val),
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
            "power_cap": cap_norm,
            "dqi_age": shared(dqi_age),
        }
        return np.concatenate([blocks[k] for k in self.state_features], axis=1)


def make_env_config(entry: dict[str, Any], use_theta: bool, r_ref: float) -> dict[str, Any]:
    cfg = environment_config(entry, baseline=False, reference=r_ref)
    cfg["num_vehicles"] = 10
    cfg["num_channels"] = 10
    cfg["module_variant"] = "full" if use_theta else "dqi_only"
    cfg["action_mask_thresholds"] = {
        "sensing_idle_min": 0.5,
        "underlay_power_cap_min": 0.2,
        "overlay_theta_min": None,
        "underlay_theta_min": None,
    }
    return cfg


def arm_specs(arm: str, traffic_family: str, h5_path: Path) -> dict[str, Any]:
    h1_path = OCC_H1_PERIODIC_PATH if traffic_family == "periodic_with_jitter" else OCC_H1_MARKOV_PATH
    if arm == "ideal_zero_delay":
        return {"use_theta": True, "delay_dqi": 0, "delay_occ": 0, "delay_cap": 0, "model_path": h1_path, "model_kind": "idle_prob", "miss": 0.0, "err": 0.0}
    if arm == "delayed_unaligned_h1":
        return {"use_theta": True, "delay_dqi": 4, "delay_occ": 4, "delay_cap": 1, "model_path": h1_path, "model_kind": "idle_prob", "miss": 0.0, "err": 0.0}
    if arm == "delayed_aligned_h5":
        return {"use_theta": True, "delay_dqi": 4, "delay_occ": 4, "delay_cap": 1, "model_path": h5_path, "model_kind": "idle_prob", "miss": 0.0, "err": 0.0}
    if arm == "bs_err10":
        return {"use_theta": True, "delay_dqi": 0, "delay_occ": 0, "delay_cap": 0, "model_path": h1_path, "model_kind": "idle_prob", "miss": 0.0, "err": 0.10}
    if arm == "bs_miss30":
        return {"use_theta": True, "delay_dqi": 0, "delay_occ": 0, "delay_cap": 0, "model_path": h1_path, "model_kind": "idle_prob", "miss": 0.30, "err": 0.0}
    if arm == "dqi_only_delayed":
        return {"use_theta": False, "delay_dqi": 4, "delay_occ": 4, "delay_cap": 1, "model_path": h1_path, "model_kind": "idle_prob", "miss": 0.0, "err": 0.0}
    raise ValueError(arm)


def run_single(
    traffic_family: str,
    arm: str,
    seed: int,
    train_bundle,
    train_dqi_trace,
    eval_bundles: list,
    eval_dqi_traces: list,
    entry: dict[str, Any],
    r_ref: float,
    h5_path: Path,
    warmup: int,
) -> dict[str, Any]:
    spec = arm_specs(arm, traffic_family, h5_path)

    def make_tr(b, base_tr, s_off: int):
        if spec["use_theta"]:
            base_tr.theta[:] = compute_occ_predictions(
                b, traffic_family, spec["model_path"], spec["model_kind"],
                seed=seed * 100 + s_off, missing_rate=spec["miss"], error_rate=spec["err"]
            )
        else:
            base_tr.theta[:] = 0.5
        return base_tr

    train_tr = make_tr(train_bundle, train_dqi_trace, 0)
    eval_trs = [make_tr(eb, et, idx + 1) for idx, (eb, et) in enumerate(zip(eval_bundles, eval_dqi_traces))]

    # Measure effective prediction accuracy at the actual decision time t!
    occ_eval = eval_bundles[0].arrays["occupancy"][: eval_bundles[0].slots]
    idle_eval = 1.0 - occ_eval
    theta_used = np.array([eval_trs[0].theta[max(0, t - spec["delay_occ"])] for t in range(warmup, eval_trs[0].slots)])
    idle_target = idle_eval[warmup:]
    eff_occ_acc = float(np.mean((theta_used >= 0.5) == (idle_target >= 0.5)))
    eff_occ_brier = float(np.mean((theta_used - idle_target) ** 2))

    agent = create_shared_agent(
        "proposed_esn_ddqn",
        10,
        10,
        seed,
        {"learning_rate": 0.003, "reservoir_size": 128, "reservoir_leak": 0.35, "reservoir_radius": 0.85, "gamma": 0.97},
    )
    if hasattr(agent, "device"):
        agent.device = torch.device("cpu")

    t0 = time.perf_counter()
    env = DelayedClosedLoopEnv(
        train_tr, make_env_config(entry, spec["use_theta"], r_ref), train_bundle,
        use_theta=spec["use_theta"], delay_dqi=spec["delay_dqi"], delay_occ=spec["delay_occ"], delay_cap=spec["delay_cap"],
    )
    obs, infos = env.reset()
    agent.set_eval_mode(False)
    agent.reset_episode()
    done = False
    while not done:
        actions = agent.select_actions(obs, infos)
        nxt, rew, done, _ = env.step(actions)
        ninf = env.agent_infos()
        agent.observe_batch(obs, actions, rew, nxt, done, infos, ninf)
        obs, infos = nxt, ninf
    train_s = time.perf_counter() - t0
    h_before = agent.parameter_hash()

    agent.set_eval_mode(True)
    ep_metrics = []
    ledger_ok = True
    for eb, et in zip(eval_bundles, eval_trs):
        eenv = DelayedClosedLoopEnv(
            et, make_env_config(entry, spec["use_theta"], r_ref), eb,
            use_theta=spec["use_theta"], delay_dqi=spec["delay_dqi"], delay_occ=spec["delay_occ"], delay_cap=spec["delay_cap"],
            score_start=warmup,
        )
        obs, infos = eenv.reset()
        agent.reset_episode()
        served_bits = 0.0
        gen = drop = comp = tx = att = cl = pu_acc = pu_busy = pu_viol = 0
        carry_in = 0
        done = False
        while not done:
            slot = eenv.t
            if slot == warmup:
                carry_in = sum(sum(pkt[1] < warmup for pkt in q) for q in eenv.queues)
            actions = agent.select_actions(obs, infos)
            nxt, _, done, rec = eenv.step(actions)
            ninf = eenv.agent_infos()
            if slot >= warmup:
                served_bits += float(np.sum(rec["served_bits"]))
                gen += int(np.sum(rec["packet_generated"]))
                drop += int(np.sum(rec["packet_dropped"]))
                comp += int(np.sum(rec["packet_completed"]))
                tx += int(np.sum(rec["transmitted"]))
                att += int(np.sum(rec["attempted"]))
                cl += int(np.sum(rec["contention_lost"]))
                pu_acc += int(np.sum(rec["pu_access_violation"]))
                pu_busy += int(np.sum(rec["pu_busy_channels"]))
                pu_viol += int(np.sum(rec["pu_violation_per_channel"]))
            obs, infos = nxt, ninf
        carry_out = sum(len(q) for q in eenv.queues)
        if gen + carry_in != drop + comp + carry_out:
            ledger_ok = False
        scored = max(et.slots - warmup, 1)
        sys_g = served_bits / (scored * 1e-3) / 1e6
        ep_metrics.append({
            "per_vt_goodput_mbps": sys_g / 10.0,
            "plr": drop / max(gen, 1),
            "pu_access_violation_rate": pu_acc / max(tx, 1),
            "pu_active_interference_rate": pu_viol / max(pu_busy, 1),
            "contention_loss_rate": cl / max(att, 1),
        })
    h_after = agent.parameter_hash()

    def mk(k: str) -> float:
        return float(np.mean([e[k] for e in ep_metrics]))

    res = {
        "traffic": traffic_family,
        "arm": arm,
        "seed": seed,
        "train_seconds": train_s,
        "effective_occ_acc": eff_occ_acc,
        "effective_occ_brier": eff_occ_brier,
        "per_vt_goodput_mbps": mk("per_vt_goodput_mbps"),
        "plr": mk("plr"),
        "pu_access_violation_rate": mk("pu_access_violation_rate"),
        "pu_active_interference_rate": mk("pu_active_interference_rate"),
        "contention_loss_rate": mk("contention_loss_rate"),
        "ledger_ok": ledger_ok,
        "frozen_ok": h_before == h_after,
    }
    del env, agent, train_tr, eval_trs
    gc.collect()
    return res


def paired_summary(diffs: list[float]) -> dict[str, Any]:
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    m = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    hw = float(scipy_stats.t.ppf(0.975, df=n - 1)) * sd / math.sqrt(n) if n > 1 and sd > 0 else 0.0
    return {"n": n, "mean": m, "sd": sd, "ci95": [m - hw, m + hw], "raw": [float(x) for x in arr]}


def aggregate(out_dir: Path) -> None:
    runs_dir = out_dir / "runs"
    rows = []
    if runs_dir.exists():
        for f in sorted(runs_dir.glob("*.json")):
            rows.append(json.loads(f.read_text(encoding="utf-8")))
    if not rows:
        return
    fieldnames = [
        "traffic", "arm", "seed", "train_seconds", "effective_occ_acc", "effective_occ_brier",
        "per_vt_goodput_mbps", "plr", "pu_access_violation_rate", "pu_active_interference_rate",
        "contention_loss_rate", "ledger_ok", "frozen_ok",
    ]
    with (out_dir / "summary_rows.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fieldnames})

    by_tas = {(r["traffic"], r["arm"], int(r["seed"])): r for r in rows}
    contrasts = {}
    for tf, arms in ARMS_BY_TRAFFIC.items():
        contrasts[tf] = {}
        pairs = [
            ("aligned_h5_minus_unaligned_h1", "delayed_aligned_h5", "delayed_unaligned_h1"),
            ("aligned_h5_minus_dqi_only_delayed", "delayed_aligned_h5", "dqi_only_delayed"),
            ("unaligned_h1_minus_ideal", "delayed_unaligned_h1", "ideal_zero_delay"),
            ("aligned_h5_minus_ideal", "delayed_aligned_h5", "ideal_zero_delay"),
        ]
        if "bs_err10" in arms:
            pairs.append(("bs_err10_minus_ideal", "bs_err10", "ideal_zero_delay"))
            pairs.append(("bs_miss30_minus_ideal", "bs_miss30", "ideal_zero_delay"))
        for cname, a1, a2 in pairs:
            seeds = sorted(s for (t, a, s) in by_tas if t == tf and a == a1 and (tf, a2, s) in by_tas)
            if not seeds:
                continue
            contrasts[tf][cname] = {
                "seeds": seeds,
                "delta_G_mbps": paired_summary([by_tas[(tf, a1, s)]["per_vt_goodput_mbps"] - by_tas[(tf, a2, s)]["per_vt_goodput_mbps"] for s in seeds]),
                "delta_V_pu_pp": paired_summary([(by_tas[(tf, a1, s)]["pu_access_violation_rate"] - by_tas[(tf, a2, s)]["pu_access_violation_rate"]) * 100 for s in seeds]),
                "delta_PU_act_pp": paired_summary([(by_tas[(tf, a1, s)]["pu_active_interference_rate"] - by_tas[(tf, a2, s)]["pu_active_interference_rate"]) * 100 for s in seeds]),
            }
    save_json(out_dir / "paired_contrasts.json", contrasts)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["pilot", "formal"], default="pilot")
    p.add_argument("--seeds", type=str, default="")
    p.add_argument("--traffics", type=str, default="periodic_with_jitter,fixed_markov")
    p.add_argument("--train-slots", type=int, default=0)
    p.add_argument("--eval-slots", type=int, default=0)
    p.add_argument("--eval-episodes", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--aggregate-only", action="store_true")
    args = p.parse_args()

    out_dir = THIS_DIR / ("pilot_outputs" if args.mode == "pilot" else "formal_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.aggregate_only:
        aggregate(out_dir)
        return

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()] if args.seeds else ([901, 902] if args.mode == "pilot" else [1, 2, 3, 4, 5])
    train_slots = args.train_slots or (2000 if args.mode == "pilot" else 30000)
    eval_slots = args.eval_slots or (1000 if args.mode == "pilot" else 5000)
    eval_episodes = args.eval_episodes or (2 if args.mode == "pilot" else 5)
    warmup = 100 if args.mode == "pilot" else 250
    traffics = [x.strip() for x in args.traffics.split(",") if x.strip()]

    dqi_model, r_ref = load_frozen_dqi()
    model_dir = (THIS_DIR / "models") if (THIS_DIR / "models").exists() else (EXP_REPO / "models")
    dqi_cfg = {"scale": 1.0, "rule": "exp"}

    for tf in traffics:
        h5_path = train_or_load_h5_predictor(tf, model_dir)
        entry = base_entry(tf)
        for s in seeds:
            print(f"=== [{args.mode.upper()} | {tf}] Generating traces & DQI cache seed={s} ===", flush=True)
            train_b = generate(entry, s, train_slots, 10, f"r5c5_{tf}_{args.mode}_tr")
            train_dqi_tr = train_b.trace()
            fill_dqi(train_b, train_dqi_tr, dqi_model, entry["freshness"]["main_update_slots"], dqi_cfg, entry)
            eval_bs = [generate(entry, s * 1000 + ep + 1, eval_slots, 10, f"r5c5_{tf}_{args.mode}_ev{ep}") for ep in range(eval_episodes)]
            eval_dqi_trs = []
            for eb in eval_bs:
                etr = eb.trace()
                fill_dqi(eb, etr, dqi_model, entry["freshness"]["main_update_slots"], dqi_cfg, entry)
                eval_dqi_trs.append(etr)

            for arm in ARMS_BY_TRAFFIC[tf]:
                tf_short = "pwj" if tf == "periodic_with_jitter" else "fmk"
                rfile = out_dir / "runs" / f"{tf_short}__{arm}__s{s}.json"
                if args.resume and rfile.exists():
                    print(f"[SKIP] {tf} | {arm} | s={s}", flush=True)
                    continue
                res = run_single(tf, arm, s, train_b, train_dqi_tr, eval_bs, eval_dqi_trs, entry, r_ref, h5_path, warmup)
                save_json(rfile, res)
                print(
                    f"[DONE] {tf:20s} | {arm:20s} | s={s} | effAcc={res['effective_occ_acc']*100:5.1f}% | "
                    f"G={res['per_vt_goodput_mbps']:.2f} | V_PU={res['pu_access_violation_rate']*100:5.2f}% | "
                    f"PU_act={res['pu_active_interference_rate']*100:5.2f}% | ok={res['ledger_ok'] and res['frozen_ok']} ({res['train_seconds']:.1f}s)",
                    flush=True,
                )
            del train_b, eval_bs
            gc.collect()
            aggregate(out_dir)


if __name__ == "__main__":
    main()


