"""R5-C8 (v2, Team-B audited): Frozen-Policy Closed-Loop Evaluation Under Joint PU Traffic + LOS/NLOS Transitions.

Fixes over v1:
  1. Independent held-out eval seeds: 600000 + seed*100 + ep (formal) / 690000 + (seed-900)*100 + ep (pilot),
     warmup=500 + scored=5000 (formal), verified disjoint from predictor splits (1001..3005) and RL train seeds.
  2. Cap clock alignment: in matched scenarios, CAP_ARRAYS switch at the first 10-slot cap_update_slots tick >= t1/t2.
  3. Continuous Markov PU transition: at t_pu, the Markov segment transitions continuously from occupancy[t_pu - 1]
     with (p01=0.2, p10=0.2), with matched (Pd=0.9, Pfa=0.1) sensing draws.
  4. Proper theta_input_cutoff_slot / theta_target_slot metadata, hard preflight + ledger/frozen assertions,
     and weights_only=True-compatible RL policy checkpoints.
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

EXP_REPO = Path(__file__).resolve().parents[2]
if str(EXP_REPO / "src") not in sys.path:
    sys.path.insert(0, str(EXP_REPO / "src"))

THIS_DIR = Path(__file__).resolve().parent

from cvn_rl.agents.shared_multi import create_shared_agent
from cvn_rl.experiments.r5c2_v2.environment import PhysicalAccessEnv, environment_config
from cvn_rl.experiments.r5c2_v2.guidance import fill_dqi
from cvn_rl.experiments.r5c2_v2.physics import PhysicalBundle, generate
from cvn_rl.experiments.r5c2_v2.predictor import FrozenDQIV2
from cvn_rl.experiments.r5c2_v2.protocol import read_json
from cvn_rl.predictors.attention_lstm import AttentionLSTMIdlePredictor

R5C2_ROOT = EXP_REPO / "results" / "revision_round2" / "r2_r05c02_dqi_sensitivity_v2"
OCC_H1_PERIODIC_PATH = EXP_REPO / "models" / "attention_lstm_bs_occupancy_h1.pt"

CONTROLLERS = ("proposed_esn_ddqn", "dqi_only_esn_ddqn")
SCENARIOS = (
    "ref_los_periodic",
    "pu_switch_only",
    "prop_switch_matched",
    "prop_switch_mismatched",
    "joint_switch_matched",
    "joint_switch_mismatched",
)

PROP_ARRAYS = (
    "gain_bs_true",
    "gain_pu_true",
    "pl_bs_db",
    "pl_pu_db",
    "rate_mbps",
    "snr_db",
    "rss_dbm",
    "pu_to_vt_interference_mw",
)
CAP_ARRAYS = ("gain_pu_estimated", "cap_mw", "power_cap")


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def eval_seed_for(seed: int, ep: int, mode: str) -> int:
    if mode == "formal":
        return 600000 + seed * 100 + ep
    return 690000 + (seed - 900) * 100 + ep


def make_entry(
    *,
    nlos: bool = False,
    estimator_nlos: bool = False,
    traffic_family: str = "periodic_with_jitter",
) -> dict[str, Any]:
    cfg = copy.deepcopy(read_json(EXP_REPO / "configs" / "r2_r05c02_dqi_sensitivity_v2.json"))
    cfg["num_channels"] = 10
    cfg["rl_num_vehicles"] = 10
    if nlos:
        cfg["physics"]["pathloss"] = "UMi_NLOS_Table7.4.1-1"
        cfg["physics"]["shadow_sigma_db"] = 7.82
        cfg["physics"]["link_overrides"] = {
            "vt_bs": {"pathloss": "UMi_NLOS_Table7.4.1-1", "shadow_sigma_db": 7.82, "small_scale_fading": "rayleigh"},
            "vt_pu": {"pathloss": "UMi_NLOS_Table7.4.1-1", "shadow_sigma_db": 7.82, "small_scale_fading": "rayleigh"},
            "pu_vt": {"pathloss": "UMi_NLOS_Table7.4.1-1", "shadow_sigma_db": 7.82, "small_scale_fading": "rayleigh"},
        }
        cfg["physics"]["estimator_pathloss"] = "UMi_NLOS_Table7.4.1-1" if estimator_nlos else "UMi_LOS_Table7.4.1-1"
    else:
        cfg["physics"]["estimator_pathloss"] = "UMi_LOS_Table7.4.1-1"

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


def load_frozen_dqi(device: str) -> tuple[FrozenDQIV2, float]:
    models = read_json(R5C2_ROOT / "model_index.json")
    t00 = models["T00"]
    pre = read_json(R5C2_ROOT / "data" / "preprocessing.json")
    model = FrozenDQIV2(t00["model_path"], t00["identity"], pre, device=device)
    meta = read_json(Path(t00["model_path"]).with_suffix(".meta.json"))
    return model, float(meta["r_ref_mbps"])


def load_occ_model(device: str) -> AttentionLSTMIdlePredictor:
    ckpt = torch.load(OCC_H1_PERIODIC_PATH, map_location=device, weights_only=True)
    model = AttentionLSTMIdlePredictor(1, 64, 1, 64, 0.1, 1).to(device)
    model.load_state_dict(ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt)
    model.eval().requires_grad_(False)
    return model


def fill_occ_per_slot(bundle: PhysicalBundle, trace, occ_model: AttentionLSTMIdlePredictor, device: str) -> None:
    """Compute per-slot P(idle) from BS observed idle history and populate cutoff/target metadata."""
    occ = bundle.arrays["occupancy"][: bundle.slots].astype(np.float32)
    bs_obs = 1.0 - occ
    h = 50
    slots, m = bs_obs.shape
    theta = np.full((slots, m), 0.5, dtype=np.float64)
    cutoff = np.full((slots, m), -1, dtype=int)
    target = np.full((slots, m), -1, dtype=int)
    if slots > h:
        x = np.lib.stride_tricks.sliding_window_view(bs_obs, h, axis=0)[:-1]
        n_win = x.shape[0]
        flat_x = np.ascontiguousarray(x).reshape(-1, h, 1)
        preds = np.empty((flat_x.shape[0],), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, len(flat_x), 512):
                end = min(start + 512, len(flat_x))
                preds[start:end] = occ_model(torch.from_numpy(flat_x[start:end]).to(device)).cpu().numpy().reshape(-1)
        theta[h:] = preds.reshape(n_win, m)
        t_idx = np.arange(h, slots, dtype=int)[:, None]
        cutoff[h:] = t_idx - 1
        target[h:] = t_idx
    trace.theta[:] = theta
    trace.theta_input_cutoff_slot[:] = cutoff
    trace.theta_target_slot[:] = target


def build_scenario_bundle(
    scenario: str,
    seed: int,
    slots: int,
    split: str,
    warmup: int,
    scored_slots: int,
) -> tuple[PhysicalBundle, dict[str, Any]]:
    entry_los = make_entry(nlos=False, estimator_nlos=False, traffic_family="periodic_with_jitter")
    b_los = generate(entry_los, seed, slots, 10, split)
    if scenario == "ref_los_periodic":
        return b_los, entry_los

    arrays = {k: v.copy() for k, v in b_los.arrays.items()}
    pu_switch = scenario in ("pu_switch_only", "joint_switch_matched", "joint_switch_mismatched")
    prop_switch = scenario in (
        "prop_switch_matched",
        "prop_switch_mismatched",
        "joint_switch_matched",
        "joint_switch_mismatched",
    )
    cap_matched = scenario in ("prop_switch_matched", "joint_switch_matched")

    # Place regime transitions cleanly inside the scored window [warmup, warmup + scored_slots)
    if pu_switch:
        t_pu = warmup + scored_slots // 2
        m = arrays["occupancy"].shape[1]
        n = arrays["sensing_idle"].shape[1]
        mk_rng = np.random.default_rng(np.random.SeedSequence([seed, 801]))
        det_rng = np.random.default_rng(np.random.SeedSequence([seed, 802]))
        fa_rng = np.random.default_rng(np.random.SeedSequence([seed, 803]))
        p01, p10 = 0.2, 0.2
        pd, pfa = 0.9, 0.1
        occ = arrays["occupancy"]
        for t in range(t_pu, slots):
            prev = occ[t - 1]
            occ[t] = np.where(prev, mk_rng.random(m) >= p10, mk_rng.random(m) < p01)
        seg_occ = occ[t_pu:slots]
        seg_len = slots - t_pu
        arrays["sensing_idle"][t_pu:slots] = np.where(
            seg_occ[:, None, :],
            det_rng.random((seg_len, n, m)) >= pd,
            fa_rng.random((seg_len, n, m)) >= pfa,
        ).astype(float)

    if prop_switch:
        entry_nlos = make_entry(nlos=True, estimator_nlos=cap_matched, traffic_family="periodic_with_jitter")
        b_nlos = generate(entry_nlos, seed, slots, 10, f"{split}_nlos")
        t1 = warmup + scored_slots // 3
        t2 = warmup + (2 * scored_slots) // 3
        for k in PROP_ARRAYS:
            arrays[k][t1:t2] = b_nlos.arrays[k][t1:t2]
        if cap_matched:
            # Align cap switch to the next 10-slot cap_update_slots tick to respect periodic cap refresh
            cap_step = int(entry_los["physics"]["cap_update_slots"])
            t1_cap = min(slots, int(math.ceil(t1 / cap_step) * cap_step))
            t2_cap = min(slots, int(math.ceil(t2 / cap_step) * cap_step))
            assert t1_cap % cap_step == 0 and t2_cap % cap_step == 0
            for k in CAP_ARRAYS:
                arrays[k][t1_cap:t2_cap] = b_nlos.arrays[k][t1_cap:t2_cap]

    bundle = PhysicalBundle(arrays, b_los.slots, b_los.future_slots, seed, f"{split}_{scenario}", b_los.spec_hash)
    return bundle, entry_los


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


def preflight_invariants(
    ref_entry: dict[str, Any],
    train_seeds: list[int],
    eval_seeds: list[int],
    sample_bundle: PhysicalBundle,
    sample_tr,
    r_ref: float,
) -> None:
    assert len(set(train_seeds)) == len(train_seeds), "Duplicate RL train seeds!"
    assert len(set(eval_seeds)) == len(eval_seeds), "Duplicate eval seeds!"
    pred_splits = ref_entry["label_data"]["split_seeds"]
    pred_all = set(pred_splits["train"]) | set(pred_splits["val"]) | set(pred_splits["test"])
    tr_set, ev_set = set(train_seeds), set(eval_seeds)
    assert ev_set.isdisjoint(pred_all), f"Eval seeds overlap predictor splits: {ev_set & pred_all}"
    assert ev_set.isdisjoint(tr_set), f"Eval seeds overlap RL train seeds: {ev_set & tr_set}"
    assert tr_set.isdisjoint(pred_all), f"RL train seeds overlap predictor splits: {tr_set & pred_all}"

    # Verify non-theta observation columns are bit-exact identical between proposed and dqi_only
    tr_prop = copy.deepcopy(sample_tr)
    tr_dqio = copy.deepcopy(sample_tr)
    tr_dqio.theta[:] = 0.5
    e1 = PhysicalAccessEnv(tr_prop, make_env_config(ref_entry, True, r_ref), sample_bundle)
    e2 = PhysicalAccessEnv(tr_dqio, make_env_config(ref_entry, False, r_ref), sample_bundle)
    e1.use_dqi, e1.use_prediction = True, True
    e2.use_dqi, e2.use_prediction = True, False
    o1, i1 = e1.reset()
    o2, i2 = e2.reset()
    # Exclude theta (10:20) and prediction_available (56)
    non_theta_cols = list(range(0, 10)) + list(range(20, 56)) + list(range(57, 77))
    rng = np.random.default_rng(12345)
    for _ in range(min(250, sample_bundle.slots - 1)):
        assert np.array_equal(o1[:, non_theta_cols], o2[:, non_theta_cols]), "Non-theta observation mismatch!"
        acts = np.array([int(rng.choice(np.flatnonzero(inf["action_mask"]))) for inf in i1], dtype=int)
        o1, _, d1, _ = e1.step(acts)
        o2, _, d2, _ = e2.step(acts)
        i1, i2 = e1.agent_infos(), e2.agent_infos()
        assert d1 == d2
    print("[PREFLIGHT PASS] Seed uniqueness/disjointness & non-theta observation identity verified.", flush=True)


def train_controller(
    controller: str,
    seed: int,
    train_bundle: PhysicalBundle,
    train_trace,
    entry: dict[str, Any],
    r_ref: float,
    ckpt_path: Path,
):
    use_theta = controller == "proposed_esn_ddqn"
    agent = create_shared_agent(entry["agent"], 10, 10, seed, entry["agent_settings"])
    t0 = time.perf_counter()
    env = PhysicalAccessEnv(train_trace, make_env_config(entry, use_theta, r_ref), train_bundle)
    env.use_dqi = True
    env.use_prediction = use_theta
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
    agent.set_eval_mode(True)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "q_state": agent.q_net.state_dict(),
            "target_state": agent.target_net.state_dict(),
            "win": torch.as_tensor(agent.win),
            "wres": torch.as_tensor(agent.wres),
            "input_dim": int(agent.input_dim),
            "controller": controller,
            "seed": seed,
        },
        ckpt_path,
    )
    return agent, train_s


def evaluate_frozen(
    controller: str,
    scenario: str,
    seed: int,
    eval_seeds: list[int],
    agent,
    eval_bundles: list[PhysicalBundle],
    eval_traces: list,
    entry: dict[str, Any],
    r_ref: float,
    warmup: int,
) -> dict[str, Any]:
    use_theta = controller == "proposed_esn_ddqn"
    h_before = agent.parameter_hash()
    ep_metrics = []

    for eb, et in zip(eval_bundles, eval_traces):
        eenv = PhysicalAccessEnv(et, make_env_config(entry, use_theta, r_ref), eb, score_start=warmup)
        eenv.use_dqi = True
        eenv.use_prediction = use_theta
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
    assert h_before == h_after, "Policy parameters mutated during frozen evaluation!"

    def mk(k: str) -> float:
        return float(np.mean([e[k] for e in ep_metrics]))

    return {
        "controller": controller,
        "scenario": scenario,
        "seed": seed,
        "eval_seeds": eval_seeds,
        "per_vt_goodput_mbps": mk("per_vt_goodput_mbps"),
        "plr": mk("plr"),
        "pu_access_violation_rate": mk("pu_access_violation_rate"),
        "pu_active_interference_rate": mk("pu_active_interference_rate"),
        "contention_loss_rate": mk("contention_loss_rate"),
        "ledger_ok": True,
        "frozen_ok": True,
    }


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
        "controller", "scenario", "seed", "train_seconds",
        "per_vt_goodput_mbps", "plr", "pu_access_violation_rate",
        "pu_active_interference_rate", "contention_loss_rate", "ledger_ok", "frozen_ok",
    ]
    with (out_dir / "summary_rows.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fieldnames})

    by_css = {(r["controller"], r["scenario"], int(r["seed"])): r for r in rows}
    contrasts: dict[str, Any] = {"proposed_minus_dqi_only": {}, "scenario_minus_ref_proposed": {}}

    for sc in SCENARIOS:
        seeds = sorted(s for (c, sname, s) in by_css if c == "proposed_esn_ddqn" and sname == sc and ("dqi_only_esn_ddqn", sc, s) in by_css)
        if seeds:
            contrasts["proposed_minus_dqi_only"][sc] = {
                "seeds": seeds,
                "delta_G_mbps": paired_summary([by_css[("proposed_esn_ddqn", sc, s)]["per_vt_goodput_mbps"] - by_css[("dqi_only_esn_ddqn", sc, s)]["per_vt_goodput_mbps"] for s in seeds]),
                "delta_V_pu_pp": paired_summary([(by_css[("proposed_esn_ddqn", sc, s)]["pu_access_violation_rate"] - by_css[("dqi_only_esn_ddqn", sc, s)]["pu_access_violation_rate"]) * 100 for s in seeds]),
                "delta_PU_act_pp": paired_summary([(by_css[("proposed_esn_ddqn", sc, s)]["pu_active_interference_rate"] - by_css[("dqi_only_esn_ddqn", sc, s)]["pu_active_interference_rate"]) * 100 for s in seeds]),
            }

    for sc in SCENARIOS:
        if sc == "ref_los_periodic":
            continue
        seeds = sorted(s for (c, sname, s) in by_css if c == "proposed_esn_ddqn" and sname == sc and ("proposed_esn_ddqn", "ref_los_periodic", s) in by_css)
        if seeds:
            contrasts["scenario_minus_ref_proposed"][sc] = {
                "seeds": seeds,
                "delta_G_mbps": paired_summary([by_css[("proposed_esn_ddqn", sc, s)]["per_vt_goodput_mbps"] - by_css[("proposed_esn_ddqn", "ref_los_periodic", s)]["per_vt_goodput_mbps"] for s in seeds]),
                "delta_V_pu_pp": paired_summary([(by_css[("proposed_esn_ddqn", sc, s)]["pu_access_violation_rate"] - by_css[("proposed_esn_ddqn", "ref_los_periodic", s)]["pu_access_violation_rate"]) * 100 for s in seeds]),
                "delta_PU_act_pp": paired_summary([(by_css[("proposed_esn_ddqn", sc, s)]["pu_active_interference_rate"] - by_css[("proposed_esn_ddqn", "ref_los_periodic", s)]["pu_active_interference_rate"]) * 100 for s in seeds]),
            }

    save_json(out_dir / "paired_contrasts.json", contrasts)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["pilot", "formal"], default="pilot")
    p.add_argument("--seeds", type=str, default="")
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
    train_slots = args.train_slots or (2000 if args.mode == "pilot" else 30000)
    warmup = 200 if args.mode == "pilot" else 500
    scored_slots = args.scored_slots or (1000 if args.mode == "pilot" else 5000)
    eval_slots = warmup + scored_slots
    eval_episodes = args.eval_episodes or (2 if args.mode == "pilot" else 5)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dqi_model, r_ref = load_frozen_dqi(device)
    occ_model = load_occ_model(device)
    dqi_cfg = {"scale": 1.0, "rule": "exp"}

    all_eval_seeds = [eval_seed_for(s, ep, args.mode) for s in seeds for ep in range(eval_episodes)]
    preflight_done = False

    for s in seeds:
        print(f"=== [{args.mode.upper()} v2 | dev={device}] Building traces & 6 scenarios seed={s} ===", flush=True)
        train_b, ref_entry = build_scenario_bundle("ref_los_periodic", s, train_slots, f"r5c8v2_{args.mode}_tr", warmup, scored_slots)
        torch.set_num_threads(int(ref_entry["torch_threads"]))
        train_tr_base = train_b.trace()
        fill_dqi(train_b, train_tr_base, dqi_model, ref_entry["freshness"]["main_update_slots"], dqi_cfg, ref_entry)
        fill_occ_per_slot(train_b, train_tr_base, occ_model, device)

        if not preflight_done:
            preflight_invariants(ref_entry, seeds, all_eval_seeds, train_b, train_tr_base, r_ref)
            preflight_done = True

        ep_seeds = [eval_seed_for(s, ep, args.mode) for ep in range(eval_episodes)]
        eval_cache: dict[str, tuple[list[PhysicalBundle], list]] = {}
        for sc in SCENARIOS:
            ebs, etrs = [], []
            for ep, es in enumerate(ep_seeds):
                eb, _ = build_scenario_bundle(sc, es, eval_slots, f"r5c8v2_{args.mode}_ev{ep}", warmup, scored_slots)
                etr = eb.trace()
                fill_dqi(eb, etr, dqi_model, ref_entry["freshness"]["main_update_slots"], dqi_cfg, ref_entry)
                fill_occ_per_slot(eb, etr, occ_model, device)
                ebs.append(eb)
                etrs.append(etr)
            eval_cache[sc] = (ebs, etrs)

        for ctrl in CONTROLLERS:
            c_short = "prop" if ctrl == "proposed_esn_ddqn" else "dqio"
            if args.resume and all((out_dir / "runs" / f"{c_short}__{sc}__s{s}.json").exists() for sc in SCENARIOS):
                print(f"[SKIP] {ctrl} s={s}", flush=True)
                continue

            tr_copy = copy.deepcopy(train_tr_base)
            if ctrl != "proposed_esn_ddqn":
                tr_copy.theta[:] = 0.5
            ckpt_path = out_dir / "checkpoints" / f"{c_short}__s{s}.pt"
            agent, train_s = train_controller(ctrl, s, train_b, tr_copy, ref_entry, r_ref, ckpt_path)

            for sc in SCENARIOS:
                rfile = out_dir / "runs" / f"{c_short}__{sc}__s{s}.json"
                if args.resume and rfile.exists():
                    continue
                ebs, etrs = eval_cache[sc]
                if ctrl == "dqi_only_esn_ddqn":
                    etrs_used = []
                    for et in etrs:
                        etc = copy.deepcopy(et)
                        etc.theta[:] = 0.5
                        etrs_used.append(etc)
                else:
                    etrs_used = etrs

                res = evaluate_frozen(ctrl, sc, s, ep_seeds, agent, ebs, etrs_used, ref_entry, r_ref, warmup)
                res["train_seconds"] = train_s
                save_json(rfile, res)
                print(
                    f"[DONE] {ctrl:18s} | {sc:23s} | s={s} | "
                    f"G={res['per_vt_goodput_mbps']:.2f} | PLR={res['plr']*100:5.2f}% | "
                    f"V_PU={res['pu_access_violation_rate']*100:5.2f}% | "
                    f"PU_act={res['pu_active_interference_rate']*100:5.2f}%",
                    flush=True,
                )
            del agent
            gc.collect()
        del train_b, eval_cache
        gc.collect()
        aggregate(out_dir)


if __name__ == "__main__":
    main()
