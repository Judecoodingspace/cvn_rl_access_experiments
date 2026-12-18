"""R5-C1 (v2, Team-B audited): DQI Target Ablation (Dual-Q vs Single-Q vs Mean Goodput/Rate vs Neutral).

Fixes over v1 (all Team-B BLOCKERs resolved):
  1. current_cqi_reference_mbps is STRICTLY FIXED to T00's r_ref (0.7980265 Mbps) across all 6 arms,
     eliminating the CQI saturation confound; verified bit-exact by preflight non-DQI observation assertion.
  2. Independent held-out evaluation seeds: 600000 + seed*100 + ep (formal) / 690000 + (seed-900)*100 + ep (pilot),
     warmup=500 + scored=5000 (formal), verified disjoint from predictor splits (1001..3005) and RL train seeds.
  3. Variant predictor training aligned with T00 (r5c2_v2/data.py & training.py): exact 99,620 train / 24,905 val
     anchors (np.arange(hist - 1, slots, stride)), Adam optimizer, DataLoader(shuffle=True), shared preprocessing.json.
  4. Shared fill_theta() + CUDA execution path aligned with Fig. 8 & R5-C2 v3, plus weights_only=True checkpoints.
"""
from __future__ import annotations

import argparse
import copy
import csv
import gc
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
import torch.nn as nn
from torch.utils.data import DataLoader

EXP_REPO = Path(__file__).resolve().parents[2]
if str(EXP_REPO / "src") not in sys.path:
    sys.path.insert(0, str(EXP_REPO / "src"))

THIS_DIR = Path(__file__).resolve().parent

from cvn_rl.agents.shared_multi import create_shared_agent
from cvn_rl.experiments.r5c2_v2.data import raw_features
from cvn_rl.experiments.r5c2_v2.environment import PhysicalAccessEnv, environment_config
from cvn_rl.experiments.r5c2_v2.guidance import fill_dqi, fill_theta
from cvn_rl.experiments.r5c2_v2.physics import generate
from cvn_rl.experiments.r5c2_v2.predictor import FrozenDQIV2, build_model
from cvn_rl.experiments.r5c2_v2.protocol import digest, file_hash, read_json
from cvn_rl.experiments.r5c2_v2.training import WindowDataset
from cvn_rl.simulation.dqi_labels import latency_constrained_goodput

R5C2_ROOT = EXP_REPO / "results" / "revision_round2" / "r2_r05c02_dqi_sensitivity_v2"
VARIANT_ARMS = ("single_q_veh", "single_q_time", "mean_goodput", "mean_rate")
ALL_ARMS = ("proposed_dual_q", "single_q_veh", "single_q_time", "mean_goodput", "mean_rate", "neutral_dqi")
SPEEDS = (60, 120)


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def eval_seed_for(seed: int, ep: int, mode: str) -> int:
    if mode == "formal":
        return 600000 + seed * 100 + ep
    return 690000 + (seed - 900) * 100 + ep


def compute_variant_targets(
    rate_mbps: np.ndarray,
    arm: str,
    source_slots: np.ndarray,
    horizon: int = 100,
) -> np.ndarray:
    """Compute unnormalized [len(source_slots), M] future-window targets for an ablation arm."""
    if arm == "mean_rate":
        per_vt = np.asarray(rate_mbps, dtype=np.float64)
    else:
        per_vt = latency_constrained_goodput(rate_mbps, packet_size_bits=32_000.0, delay_max_ms=5.0, delay_beta_ms=2.0)

    if arm == "single_q_veh":
        shared = np.quantile(per_vt, 0.10, axis=1, method="linear")
    elif arm in ("single_q_time", "mean_goodput", "mean_rate"):
        shared = np.mean(per_vt, axis=1)
    else:
        raise ValueError(arm)

    offsets = np.arange(1, horizon + 1)
    z = np.empty((len(source_slots), per_vt.shape[2]), dtype=np.float64)
    for start in range(0, len(source_slots), 256):
        sel = source_slots[start : start + 256]
        win = shared[sel[:, None] + offsets[None, :]]
        if arm == "single_q_time":
            z[start : start + len(sel)] = np.quantile(win, 0.10, axis=1, method="linear")
        else:
            z[start : start + len(sel)] = np.mean(win, axis=1)
    return z


class VariantFrozenDQI:
    """Drop-in predictor matching FrozenDQIV2.predict_windows() with SHA verification."""

    def __init__(self, model_path: Path, preprocessing: dict[str, Any], device: str = "cpu") -> None:
        self.meta = read_json(model_path.with_suffix(".meta.json"))
        if self.meta.get("model_sha256") != file_hash(model_path):
            raise ValueError(f"Model SHA mismatch for {model_path}")
        if self.meta.get("preprocessing_hash") != preprocessing["hash"]:
            raise ValueError(f"Preprocessing hash mismatch for {model_path}")
        self.r_ref = float(self.meta["r_ref_mbps"])
        self.device = torch.device(device)
        self.model = build_model(self.meta["recipe"]).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
        self.model.eval()
        self.mean = np.asarray(preprocessing["mean"], dtype=np.float32)
        self.std = np.asarray(preprocessing["std"], dtype=np.float32)

    def predict_windows(self, features: np.ndarray, updates: np.ndarray, batch_size: int = 128) -> np.ndarray:
        updates = np.asarray(updates, int)
        flat = np.asarray(features).reshape(-1, 40)
        out = []
        with torch.no_grad():
            for i in range(0, len(updates), batch_size):
                x = np.stack([(flat[t - 200 : t] - self.mean) / self.std for t in updates[i : i + batch_size]])
                out.append(self.model(torch.as_tensor(x, dtype=torch.float32, device=self.device)).cpu().numpy())
        return np.concatenate(out) if out else np.empty((0, 10))


def train_or_load_variant_predictors(
    mode: str,
    model_dir: Path,
    cfg: dict[str, Any],
    pre: dict[str, Any],
    device: str,
) -> dict[str, VariantFrozenDQI]:
    """Train or load the 4 ablation DQI predictors using T00's lazy WindowDataset & exact RNG/Adam path."""
    model_dir.mkdir(parents=True, exist_ok=True)
    if mode == "pilot":
        tr_seeds = [1001, 1002, 1003, 1004]
        va_seeds = [2001, 2002]
        slots = 10000
        epochs = 10
    else:
        tr_seeds = list(cfg["label_data"]["split_seeds"]["train"])
        va_seeds = list(cfg["label_data"]["split_seeds"]["val"])
        slots = int(cfg["label_data"]["slots"])
        epochs = int(cfg["predictor_recipe"]["epochs"])

    stride = int(cfg["label_data"]["stride"])
    future = int(cfg["label_data"]["future_slots"])
    hist = int(cfg["history_slots"])
    n_veh = int(cfg["label_num_vehicles"])
    recipe = copy.deepcopy(cfg["predictor_recipe"])
    recipe["epochs"] = epochs

    def arm_identity(a: str) -> str:
        return digest({
            "arm": a, "tr_seeds": tr_seeds, "va_seeds": va_seeds, "slots": slots,
            "stride": stride, "future": future, "hist": hist, "recipe": recipe,
            "preprocessing_hash": pre["hash"], "loader": "WindowDataset_v2",
        })

    needed = []
    for a in VARIANT_ARMS:
        pt_p = model_dir / f"{a}.pt"
        meta_p = pt_p.with_suffix(".meta.json")
        if pt_p.exists() and meta_p.exists():
            m = read_json(meta_p)
            if m.get("identity_hash") == arm_identity(a) and m.get("model_sha256") == file_hash(pt_p):
                continue
        needed.append(a)

    if needed:
        print(f"[R5-C1 v2] Building lazy per-trace arrays ({len(tr_seeds)} tr + {len(va_seeds)} val, slots={slots})...", flush=True)
        # Store only compact per-trace (features_flat_f32, anchors) — < 150 MB total instead of 8 GB!
        tr_feats_anchors: list[tuple[np.ndarray, np.ndarray]] = []
        va_feats_anchors: list[tuple[np.ndarray, np.ndarray]] = []
        z_tr_by_arm: dict[str, list[np.ndarray]] = {a: [] for a in needed}
        z_va_by_arm: dict[str, list[np.ndarray]] = {a: [] for a in needed}

        def extract_split(seeds_list: list[int], split_name: str, fa_out: list, z_out: dict[str, list]):
            for sd in seeds_list:
                b = generate(cfg, sd, slots, n_veh, f"r5c1v2_{split_name}", future_slots=future)
                f_flat = raw_features(b).reshape(-1, 40).astype(np.float32)
                src = np.arange(hist - 1, slots, stride, dtype=int)
                fa_out.append((f_flat, src))
                rates = b.arrays["rate_mbps"]
                for a in needed:
                    # Match T00 data.py float32 storage before normalization
                    z_out[a].append(compute_variant_targets(rates, a, src, horizon=100).astype(np.float32))
                del b
                gc.collect()

        extract_split(tr_seeds, "tr", tr_feats_anchors, z_tr_by_arm)
        extract_split(va_seeds, "va", va_feats_anchors, z_va_by_arm)

        model_device = torch.device(device)
        for a in needed:
            r_ref = float(np.quantile(np.concatenate(z_tr_by_arm[a], axis=0), 0.95))
            tr_rows = [
                (f_flat, src, np.clip(z_arr / max(r_ref, 1e-6), 0.0, 1.0).astype(np.float32))
                for (f_flat, src), z_arr in zip(tr_feats_anchors, z_tr_by_arm[a])
            ]
            va_rows = [
                (f_flat, src, np.clip(z_arr / max(r_ref, 1e-6), 0.0, 1.0).astype(np.float32))
                for (f_flat, src), z_arr in zip(va_feats_anchors, z_va_by_arm[a])
            ]

            # Exact T00 training.py lines 48-64 RNG + model init + Adam + DataLoader(shuffle=True)
            torch.manual_seed(int(recipe["seed"]))
            np.random.seed(int(recipe["seed"]))
            model = build_model(recipe).to(model_device)
            opt = torch.optim.Adam(model.parameters(), lr=float(recipe["learning_rate"]), weight_decay=float(recipe["weight_decay"]))
            dl_tr = DataLoader(WindowDataset(tr_rows, pre), batch_size=int(recipe["batch_size"]), shuffle=True, num_workers=0)
            dl_va = DataLoader(WindowDataset(va_rows, pre), batch_size=int(recipe["batch_size"]), shuffle=False, num_workers=0)

            loss_fn = nn.MSELoss()
            patience = int(recipe["patience"])
            best_val = float("inf")
            best_state = None
            stale = 0
            n_tr = len(dl_tr.dataset)
            n_va = len(dl_va.dataset)
            t0 = time.perf_counter()

            for _ in range(epochs):
                model.train()
                for xb, yb in dl_tr:
                    xb, yb = xb.to(model_device), yb.to(model_device)
                    opt.zero_grad()
                    loss = loss_fn(model(xb), yb)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), float(recipe["gradient_clip"]))
                    opt.step()
                model.eval()
                val_sum = 0.0
                with torch.no_grad():
                    for xb, yb in dl_va:
                        xb, yb = xb.to(model_device), yb.to(model_device)
                        val_sum += float(loss_fn(model(xb), yb).item()) * len(xb)
                val_mse = val_sum / max(n_va, 1)
                if val_mse < best_val:
                    best_val = val_mse
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    stale = 0
                else:
                    stale += 1
                    if stale >= patience:
                        break

            assert best_state is not None
            pt_path = model_dir / f"{a}.pt"
            torch.save(best_state, pt_path)
            save_json(
                pt_path.with_suffix(".meta.json"),
                {
                    "arm": a,
                    "identity_hash": arm_identity(a),
                    "r_ref_mbps": r_ref,
                    "recipe": recipe,
                    "optimizer": "Adam",
                    "loader": "WindowDataset_v2",
                    "preprocessing_hash": pre["hash"],
                    "model_sha256": file_hash(pt_path),
                    "best_val_mse": best_val,
                    "train_samples": int(n_tr),
                    "val_samples": int(n_va),
                    "train_seconds": time.perf_counter() - t0,
                },
            )
            print(f"[Trained v2 lazy predictor] {a:14s} | n={n_tr}/{n_va} | r_ref={r_ref:.4f} | val_mse={best_val:.6f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    return {a: VariantFrozenDQI(model_dir / f"{a}.pt", pre, device=device) for a in VARIANT_ARMS}


def make_rl_entry(cfg: dict[str, Any], speed_kmh: int) -> dict[str, Any]:
    e = copy.deepcopy(cfg)
    e["num_channels"] = 10
    e["rl_num_vehicles"] = 10
    e["physics"]["speed_kmh"] = float(speed_kmh)
    return e


def make_env_config(entry: dict[str, Any], use_dqi: bool, fixed_cqi_ref: float) -> dict[str, Any]:
    """All arms strictly share fixed_cqi_ref = T00's r_ref (0.7980265 Mbps) for current_cqi."""
    cfg = environment_config(entry, baseline=not use_dqi, reference=fixed_cqi_ref)
    cfg["num_vehicles"] = 10
    cfg["num_channels"] = 10
    cfg["module_variant"] = "full" if use_dqi else "no_dqi"
    cfg["action_mask_thresholds"] = {
        "sensing_idle_min": 0.5,
        "underlay_power_cap_min": 0.2,
        "overlay_theta_min": None,
        "underlay_theta_min": None,
    }
    return cfg


def preflight_invariants(
    cfg: dict[str, Any],
    train_seeds: list[int],
    eval_seeds: list[int],
    sample_bundle,
    sample_tr_base,
    predictors: dict[str, Any],
    fixed_cqi_ref: float,
) -> None:
    """Hard assertions proving seed isolation AND bit-exact non-DQI observation identity across ALL 6 arms."""
    assert len(set(train_seeds)) == len(train_seeds), "Duplicate RL train seeds!"
    assert len(set(eval_seeds)) == len(eval_seeds), "Duplicate eval seeds!"
    pred_splits = cfg["label_data"]["split_seeds"]
    pred_all = set(pred_splits["train"]) | set(pred_splits["val"]) | set(pred_splits["test"])
    tr_set, ev_set = set(train_seeds), set(eval_seeds)
    assert ev_set.isdisjoint(pred_all), f"Eval seeds overlap predictor splits: {ev_set & pred_all}"
    assert ev_set.isdisjoint(tr_set), f"Eval seeds overlap RL train seeds: {ev_set & tr_set}"
    assert tr_set.isdisjoint(pred_all), f"RL train seeds overlap predictor splits: {tr_set & pred_all}"

    dqi_cfg = {"scale": 1.0, "rule": "exp"}
    non_dqi_cols = list(range(10, 55)) + [56] + list(range(57, 67))
    envs = {}
    obs_map = {}
    info_map = {}
    for arm in ALL_ARMS:
        use_dqi = arm != "neutral_dqi"
        tr = copy.deepcopy(sample_tr_base)
        if use_dqi:
            fill_dqi(sample_bundle, tr, predictors[arm], cfg["freshness"]["main_update_slots"], dqi_cfg, cfg)
        else:
            tr.fresh_dqi[:] = 0.5
            tr.dqi_predicted[:] = 0.5
            tr.dqi_source_slot[:] = -1
        env = PhysicalAccessEnv(tr, make_env_config(cfg, use_dqi, fixed_cqi_ref), sample_bundle)
        o, inf = env.reset()
        envs[arm], obs_map[arm], info_map[arm] = env, o, inf

    rng = np.random.default_rng(12345)
    for _ in range(min(250, sample_bundle.slots - 1)):
        ref_o = obs_map["proposed_dual_q"]
        ref_i = info_map["proposed_dual_q"]
        for arm in ALL_ARMS[1:]:
            assert np.array_equal(ref_o[:, non_dqi_cols], obs_map[arm][:, non_dqi_cols]), f"Non-DQI observation mismatch between T00 and {arm}!"
            for i1, i2 in zip(ref_i, info_map[arm]):
                assert np.array_equal(i1["action_mask"], i2["action_mask"]), f"Action mask mismatch between T00 and {arm}!"
        acts = np.array([int(rng.choice(np.flatnonzero(inf["action_mask"]))) for inf in ref_i], dtype=int)
        for arm in ALL_ARMS:
            o, _, _, _ = envs[arm].step(acts)
            obs_map[arm], info_map[arm] = o, envs[arm].agent_infos()
    print("[PREFLIGHT PASS] Seed uniqueness/disjointness & 6-arm non-DQI observation (incl. current_cqi) bit-exact identity verified.", flush=True)


def run_single(
    speed_kmh: int,
    arm: str,
    seed: int,
    eval_seeds: list[int],
    train_bundle,
    train_base_tr,
    eval_bundles: list,
    eval_base_trs: list,
    entry: dict[str, Any],
    predictor,
    fixed_cqi_ref: float,
    warmup: int,
    ckpt_path: Path,
) -> dict[str, Any]:
    use_dqi = arm != "neutral_dqi"
    dqi_cfg = {"scale": 1.0, "rule": "exp"}

    def prep_trace(b, base_tr):
        tr = copy.deepcopy(base_tr)
        if use_dqi:
            fill_dqi(b, tr, predictor, entry["freshness"]["main_update_slots"], dqi_cfg, entry)
        else:
            tr.fresh_dqi[:] = 0.5
            tr.dqi_predicted[:] = 0.5
            tr.dqi_source_slot[:] = -1
        return tr

    tr_tr = prep_trace(train_bundle, train_base_tr)
    ev_trs = [prep_trace(eb, et) for eb, et in zip(eval_bundles, eval_base_trs)]

    agent = create_shared_agent(entry["agent"], 10, 10, seed, entry["agent_settings"])

    t0 = time.perf_counter()
    env = PhysicalAccessEnv(tr_tr, make_env_config(entry, use_dqi, fixed_cqi_ref), train_bundle)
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

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "q_state": agent.q_net.state_dict(),
            "target_state": agent.target_net.state_dict(),
            "win": torch.as_tensor(agent.win),
            "wres": torch.as_tensor(agent.wres),
            "input_dim": int(agent.input_dim),
            "speed_kmh": speed_kmh,
            "arm": arm,
            "seed": seed,
            "eval_seeds": eval_seeds,
            "fixed_cqi_ref": fixed_cqi_ref,
        },
        ckpt_path,
    )

    agent.set_eval_mode(True)
    ep_metrics = []
    all_delays: list[int] = []

    for eb, et in zip(eval_bundles, ev_trs):
        eenv = PhysicalAccessEnv(et, make_env_config(entry, use_dqi, fixed_cqi_ref), eb, score_start=warmup)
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
            q_snaps = [[pkt[1] for pkt in q] for q in eenv.queues] if slot >= warmup else None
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
                assert q_snaps is not None
                for v in range(10):
                    for k in range(int(rec["packet_completed"][v])):
                        arr = int(q_snaps[v][k])
                        if arr >= warmup:
                            all_delays.append(slot - arr + 1)
            obs, infos = nxt, ninf
        carry_out = sum(len(q) for q in eenv.queues)
        assert gen + carry_in == drop + comp + carry_out, "Packet ledger conservation failed!"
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
    assert h_before == h_after, "Policy parameters mutated during evaluation!"

    def mk(k: str) -> float:
        return float(np.mean([e[k] for e in ep_metrics]))

    p95_delay = float(np.quantile(all_delays, 0.95)) if all_delays else float("nan")
    res = {
        "speed_kmh": speed_kmh,
        "arm": arm,
        "seed": seed,
        "eval_seeds": eval_seeds,
        "fixed_cqi_ref": fixed_cqi_ref,
        "train_seconds": train_s,
        "per_vt_goodput_mbps": mk("per_vt_goodput_mbps"),
        "plr": mk("plr"),
        "p95_queue_delay_ms": p95_delay,
        "pu_access_violation_rate": mk("pu_access_violation_rate"),
        "pu_active_interference_rate": mk("pu_active_interference_rate"),
        "contention_loss_rate": mk("contention_loss_rate"),
        "ledger_ok": True,
        "frozen_ok": True,
    }
    del env, agent, tr_tr, ev_trs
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
    rows = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(runs_dir.glob("*.json"))] if runs_dir.exists() else []
    if not rows:
        return
    fieldnames = [
        "speed_kmh", "arm", "seed", "fixed_cqi_ref", "train_seconds",
        "per_vt_goodput_mbps", "plr", "p95_queue_delay_ms",
        "pu_access_violation_rate", "pu_active_interference_rate",
        "contention_loss_rate", "ledger_ok", "frozen_ok",
    ]
    with (out_dir / "summary_rows.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fieldnames})

    by_sas = {(int(r["speed_kmh"]), r["arm"], int(r["seed"])): r for r in rows}
    contrasts: dict[str, Any] = {}
    for sp in SPEEDS:
        contrasts[str(sp)] = {}
        for alt in ALL_ARMS:
            if alt == "proposed_dual_q":
                continue
            seeds = sorted(s for (spd, a, s) in by_sas if spd == sp and a == "proposed_dual_q" and (sp, alt, s) in by_sas)
            if not seeds:
                continue
            contrasts[str(sp)][f"proposed_minus_{alt}"] = {
                "seeds": seeds,
                "delta_G_mbps": paired_summary([by_sas[(sp, "proposed_dual_q", s)]["per_vt_goodput_mbps"] - by_sas[(sp, alt, s)]["per_vt_goodput_mbps"] for s in seeds]),
                "delta_PLR_pp": paired_summary([(by_sas[(sp, "proposed_dual_q", s)]["plr"] - by_sas[(sp, alt, s)]["plr"]) * 100 for s in seeds]),
                "delta_p95_delay_ms": paired_summary([by_sas[(sp, "proposed_dual_q", s)]["p95_queue_delay_ms"] - by_sas[(sp, alt, s)]["p95_queue_delay_ms"] for s in seeds]),
                "delta_V_pu_pp": paired_summary([(by_sas[(sp, "proposed_dual_q", s)]["pu_access_violation_rate"] - by_sas[(sp, alt, s)]["pu_access_violation_rate"]) * 100 for s in seeds]),
                "delta_PU_act_pp": paired_summary([(by_sas[(sp, "proposed_dual_q", s)]["pu_active_interference_rate"] - by_sas[(sp, alt, s)]["pu_active_interference_rate"]) * 100 for s in seeds]),
            }
    save_json(out_dir / "paired_contrasts.json", contrasts)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["pilot", "formal"], default="pilot")
    p.add_argument("--seeds", type=str, default="")
    p.add_argument("--speeds", type=str, default="60,120")
    p.add_argument("--train-slots", type=int, default=0)
    p.add_argument("--scored-slots", type=int, default=0)
    p.add_argument("--eval-episodes", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--aggregate-only", action="store_true")
    args = p.parse_args()

    out_dir = THIS_DIR / ("pilot_outputs_v2" if args.mode == "pilot" else "formal_outputs_v2")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.aggregate_only:
        aggregate(out_dir)
        return

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()] if args.seeds else ([901, 902] if args.mode == "pilot" else [1, 2, 3, 4, 5])
    speeds = [int(x) for x in args.speeds.split(",") if x.strip()]
    train_slots = args.train_slots or (2000 if args.mode == "pilot" else 30000)
    warmup = 200 if args.mode == "pilot" else 500
    scored_slots = args.scored_slots or (1000 if args.mode == "pilot" else 5000)
    eval_slots = warmup + scored_slots
    eval_episodes = args.eval_episodes or (2 if args.mode == "pilot" else 5)

    cfg = read_json(EXP_REPO / "configs" / "r2_r05c02_dqi_sensitivity_v2.json")
    torch.set_num_threads(int(cfg["torch_threads"]))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    pre = read_json(R5C2_ROOT / "data" / "preprocessing.json")
    t00 = read_json(R5C2_ROOT / "model_index.json")["T00"]
    t00_pred = FrozenDQIV2(t00["model_path"], t00["identity"], pre, device=device)
    fixed_cqi_ref = float(read_json(Path(t00["model_path"]).with_suffix(".meta.json"))["r_ref_mbps"])

    model_dir = THIS_DIR / ("pilot_models_v2" if args.mode == "pilot" else "formal_models_v2")
    variants = train_or_load_variant_predictors(args.mode, model_dir, cfg, pre, device)

    predictors: dict[str, Any] = {"proposed_dual_q": t00_pred, "neutral_dqi": None}
    for a, pred in variants.items():
        predictors[a] = pred

    all_eval_seeds = [eval_seed_for(s, ep, args.mode) for s in seeds for ep in range(eval_episodes)]
    preflight_done = False

    for sp in speeds:
        entry = make_rl_entry(cfg, sp)
        for s in seeds:
            print(f"=== [{args.mode.upper()} v2 | {sp} km/h | dev={device}] Building traces & occupancy cache seed={s} ===", flush=True)
            train_b = generate(entry, s, train_slots, 10, f"r5c1v2_s{sp}_{args.mode}_tr")
            train_tr_base = train_b.trace()
            fill_theta(train_b, train_tr_base, entry)

            if not preflight_done:
                preflight_invariants(entry, seeds, all_eval_seeds, train_b, train_tr_base, predictors, fixed_cqi_ref)
                preflight_done = True

            ep_seeds = [eval_seed_for(s, ep, args.mode) for ep in range(eval_episodes)]
            eval_bs = [generate(entry, es, eval_slots, 10, f"r5c1v2_s{sp}_{args.mode}_ev{ep}") for ep, es in enumerate(ep_seeds)]
            eval_tr_bases = []
            for eb in eval_bs:
                etr = eb.trace()
                fill_theta(eb, etr, entry)
                eval_tr_bases.append(etr)

            for arm in ALL_ARMS:
                rfile = out_dir / "runs" / f"v{sp}__{arm}__s{s}.json"
                if args.resume and rfile.exists():
                    print(f"[SKIP] v{sp} | {arm} | s={s}", flush=True)
                    continue
                ckpt_path = out_dir / "checkpoints" / f"v{sp}__{arm}__s{s}.pt"
                res = run_single(
                    sp, arm, s, ep_seeds, train_b, train_tr_base, eval_bs, eval_tr_bases,
                    entry, predictors[arm], fixed_cqi_ref, warmup, ckpt_path,
                )
                save_json(rfile, res)
                print(
                    f"[DONE] {sp:3d}km/h | {arm:15s} | s={s} | G={res['per_vt_goodput_mbps']:.2f} | "
                    f"PLR={res['plr']*100:5.2f}% | p95D={res['p95_queue_delay_ms']:5.1f}ms | "
                    f"V_PU={res['pu_access_violation_rate']*100:5.2f}% | PU_act={res['pu_active_interference_rate']*100:5.2f}%",
                    flush=True,
                )
            del train_b, eval_bs
            gc.collect()
            aggregate(out_dir)


if __name__ == "__main__":
    main()
