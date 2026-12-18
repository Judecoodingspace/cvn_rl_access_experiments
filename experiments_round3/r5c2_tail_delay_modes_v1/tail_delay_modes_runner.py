"""R5-C2 (v3, Team-B GO-ready): Upper-Tail Packet Delays & Deadline-Miss Rates Under Both Access Modes.

Fixes over v2:
  1. Mode restriction uses native config["action"]["enabled_modes"] (["overlay"] / ["underlay"] / ["overlay","underlay"])
     instead of broken action-index slicing (actions.py encodes 1 + 2*ch + mode_idx: odd=overlay, even=underlay).
     Preflight + runtime hard assertions verify zero forbidden-mode feasible actions and zero forbidden-mode transmissions.
  2. Execution path aligned with Fig. 8 (r5c2_v2/runner.py): shared fill_theta() with SHA verification, auto CUDA device
     for FrozenDQIV2 and agent, and torch.set_num_threads(cfg["torch_threads"]).
  3. Hard assertions on seed uniqueness, seed disjointness, non-DQI observation identity, ledger_ok, cohort_ok, frozen_ok.
  4. Terciles record n_samples & binning status; checkpoints store win/wres as tensors (weights_only=True compatible).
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
R5C2_ROOT = EXP_REPO / "results" / "revision_round2" / "r2_r05c02_dqi_sensitivity_v2"

from cvn_rl.agents.shared_multi import create_shared_agent
from cvn_rl.experiments.r5c2_v2.environment import PhysicalAccessEnv, environment_config
from cvn_rl.experiments.r5c2_v2.guidance import fill_dqi, fill_theta
from cvn_rl.experiments.r5c2_v2.physics import generate
from cvn_rl.experiments.r5c2_v2.predictor import FrozenDQIV2
from cvn_rl.experiments.r5c2_v2.protocol import read_json
from cvn_rl.simulation.actions import decode_action

MODES = ("overlay_only", "underlay_only", "mixed")
ENABLED_MODES = {
    "overlay_only": ["overlay"],
    "underlay_only": ["underlay"],
    "mixed": ["overlay", "underlay"],
}
ARMS = ("dqi_guided", "neutral_dqi")
DRAIN_SLOTS = 100


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def eval_seed_for(seed: int, ep: int, mode: str) -> int:
    if mode == "formal":
        return 600000 + seed * 100 + ep
    return 690000 + (seed - 900) * 100 + ep


def make_env_config(entry: dict[str, Any], use_dqi: bool, r_ref: float, access_mode: str) -> dict[str, Any]:
    cfg = environment_config(entry, baseline=not use_dqi, reference=r_ref)
    cfg["num_vehicles"] = 10
    cfg["num_channels"] = 10
    cfg["module_variant"] = "full" if use_dqi else "no_dqi"
    cfg["action"] = {"enabled_modes": list(ENABLED_MODES[access_mode])}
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
    r_ref: float,
) -> None:
    """Hard assertions executed before any training starts."""
    # Assertion 1: Seed uniqueness and disjointness across predictor splits, RL training, and evaluation
    assert len(set(train_seeds)) == len(train_seeds), "Duplicate RL train seeds!"
    assert len(set(eval_seeds)) == len(eval_seeds), "Duplicate eval seeds!"
    pred_splits = cfg["label_data"]["split_seeds"]
    pred_all = set(pred_splits["train"]) | set(pred_splits["val"]) | set(pred_splits["test"])
    tr_set = set(train_seeds)
    ev_set = set(eval_seeds)
    assert ev_set.isdisjoint(pred_all), f"Eval seeds overlap predictor split seeds: {ev_set & pred_all}"
    assert ev_set.isdisjoint(tr_set), f"Eval seeds overlap RL train seeds: {ev_set & tr_set}"
    assert tr_set.isdisjoint(pred_all), f"RL train seeds overlap predictor split seeds: {tr_set & pred_all}"

    # Assertion 2: Bit-exact identity of all non-DQI observation features & strict mode mask legality across 250 slots
    non_dqi_cols = list(range(10, 55)) + [56] + list(range(57, 67))
    for md in MODES:
        allowed = set(ENABLED_MODES[md]) | {"no_access"}
        tr_dqi = copy.deepcopy(sample_tr_base)
        tr_neu = copy.deepcopy(sample_tr_base)
        tr_neu.fresh_dqi[:] = 0.5
        tr_neu.dqi_predicted[:] = 0.5
        tr_neu.dqi_source_slot[:] = -1

        e1 = PhysicalAccessEnv(tr_dqi, make_env_config(cfg, True, r_ref, md), sample_bundle)
        e2 = PhysicalAccessEnv(tr_neu, make_env_config(cfg, False, r_ref, md), sample_bundle)
        o1, i1 = e1.reset()
        o2, i2 = e2.reset()
        rng = np.random.default_rng(12345)
        for _ in range(min(250, sample_bundle.slots - 1)):
            assert np.array_equal(o1[:, non_dqi_cols], o2[:, non_dqi_cols]), f"Non-DQI observation mismatch in {md}!"
            acts = np.zeros(10, dtype=int)
            for v, (inf1, inf2) in enumerate(zip(i1, i2)):
                assert np.array_equal(inf1["action_mask"], inf2["action_mask"]), f"Action mask mismatch in {md}!"
                feas = np.flatnonzero(inf1["action_mask"])
                for a in feas:
                    dec = decode_action(int(a), 10)
                    assert dec.mode in allowed, f"Forbidden mode {dec.mode} feasible in {md} (action={a})!"
                acts[v] = int(rng.choice(feas))
            o1, _, d1, _ = e1.step(acts)
            o2, _, d2, _ = e2.step(acts)
            i1, i2 = e1.agent_infos(), e2.agent_infos()
            assert d1 == d2
    print("[PREFLIGHT PASS] Seed uniqueness/disjointness, mode masks, & non-DQI observation identity verified.", flush=True)


def compute_terciles(dq_list: list[float], rt_list: list[float]) -> dict[str, Any]:
    n = len(dq_list)
    if n < 30:
        return {"n_samples": n, "status": "too_few_samples", "low": float("nan"), "mid": float("nan"), "high": float("nan"), "n_low": 0, "n_mid": 0, "n_high": 0}
    if np.std(dq_list) <= 1e-6:
        return {"n_samples": n, "status": "constant_dqi", "low": float("nan"), "mid": float("nan"), "high": float("nan"), "n_low": 0, "n_mid": 0, "n_high": 0}
    dq = np.asarray(dq_list, dtype=float)
    rt = np.asarray(rt_list, dtype=float)
    q33, q67 = np.quantile(dq, [1 / 3, 2 / 3])
    m1 = dq <= q33
    m2 = (dq > q33) & (dq <= q67)
    m3 = dq > q67
    return {
        "n_samples": n,
        "status": "ok",
        "low": float(np.mean(rt[m1])) if np.any(m1) else float("nan"),
        "mid": float(np.mean(rt[m2])) if np.any(m2) else float("nan"),
        "high": float(np.mean(rt[m3])) if np.any(m3) else float("nan"),
        "n_low": int(np.sum(m1)),
        "n_mid": int(np.sum(m2)),
        "n_high": int(np.sum(m3)),
    }


def run_single(
    mode: str,
    arm: str,
    seed: int,
    train_bundle,
    train_tr_base,
    eval_bundles: list,
    eval_tr_bases: list,
    eval_seeds: list[int],
    entry: dict[str, Any],
    r_ref: float,
    warmup: int,
    scored_slots: int,
    ckpt_path: Path,
) -> dict[str, Any]:
    use_dqi = arm == "dqi_guided"
    allowed_tx_modes = set(ENABLED_MODES[mode])

    def prep_tr(base_tr):
        tr = copy.deepcopy(base_tr)
        if not use_dqi:
            tr.fresh_dqi[:] = 0.5
            tr.dqi_predicted[:] = 0.5
            tr.dqi_source_slot[:] = -1
        return tr

    tr_tr = prep_tr(train_tr_base)
    ev_trs = [prep_tr(et) for et in eval_tr_bases]

    agent = create_shared_agent(entry["agent"], 10, 10, seed, entry["agent_settings"])

    t0 = time.perf_counter()
    env = PhysicalAccessEnv(tr_tr, make_env_config(entry, use_dqi, r_ref, mode), train_bundle)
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
            "agent": entry["agent"],
            "agent_settings": entry["agent_settings"],
            "mode": mode,
            "arm": arm,
            "seed": seed,
            "eval_seeds": eval_seeds,
            "device": str(getattr(agent, "device", "unknown")),
        },
        ckpt_path,
    )

    agent.set_eval_mode(True)
    score_end = warmup + scored_slots
    ep_metrics = []
    cohort_completed_delays: list[int] = []
    cohort_gen_total = 0
    cohort_drop_total = 0
    cohort_unfinished_total = 0

    tx_dqi_all, tx_rt_all = [], []
    tx_dqi_ol, tx_rt_ol = [], []
    tx_dqi_ul, tx_rt_ul = [], []

    for eb, et in zip(eval_bundles, ev_trs):
        assert et.slots == score_end + DRAIN_SLOTS
        eenv = PhysicalAccessEnv(et, make_env_config(entry, use_dqi, r_ref, mode), eb, score_start=warmup)
        obs, infos = eenv.reset()
        agent.reset_episode()
        served_bits = 0.0
        gen = drop = comp = tx = att = cl = pu_acc = pu_busy = pu_viol = 0
        carry_in = 0
        carry_out_score = 0

        ep_cohort_gen = 0
        ep_cohort_drop = 0
        ep_cohort_comp = 0
        done = False

        while not done:
            slot = eenv.t
            if slot == warmup:
                carry_in = sum(sum(pkt[1] < warmup for pkt in q) for q in eenv.queues)
            q_snaps = [[pkt[1] for pkt in q] for q in eenv.queues] if slot >= warmup else None
            actions = agent.select_actions(obs, infos)
            nxt, _, done, rec = eenv.step(actions)
            ninf = eenv.agent_infos()

            if warmup <= slot < score_end:
                served_bits += float(np.sum(rec["served_bits"]))
                g_now = int(np.sum(rec["packet_generated"]))
                d_now = int(np.sum(rec["packet_dropped"]))
                gen += g_now
                drop += d_now
                ep_cohort_gen += g_now
                ep_cohort_drop += d_now
                comp += int(np.sum(rec["packet_completed"]))
                tx += int(np.sum(rec["transmitted"]))
                att += int(np.sum(rec["attempted"]))
                cl += int(np.sum(rec["contention_lost"]))
                pu_acc += int(np.sum(rec["pu_access_violation"]))
                pu_busy += int(np.sum(rec["pu_busy_channels"]))
                pu_viol += int(np.sum(rec["pu_violation_per_channel"]))

                for v in range(10):
                    if rec["transmitted"][v]:
                        dec = decode_action(int(actions[v]), 10)
                        assert dec.mode in allowed_tx_modes, f"Forbidden transmission mode {dec.mode} in {mode}!"
                        if dec.channel >= 0:
                            dq_v = float(et.fresh_dqi[slot, dec.channel])
                            rt_v = float(rec["vt_throughput_per_vehicle"][v])
                            tx_dqi_all.append(dq_v)
                            tx_rt_all.append(rt_v)
                            if dec.mode == "overlay":
                                tx_dqi_ol.append(dq_v)
                                tx_rt_ol.append(rt_v)
                            elif dec.mode == "underlay":
                                tx_dqi_ul.append(dq_v)
                                tx_rt_ul.append(rt_v)

                if slot == score_end - 1:
                    carry_out_score = sum(sum(pkt[1] < score_end for pkt in q) for q in eenv.queues)

            if slot >= warmup:
                assert q_snaps is not None
                for v in range(10):
                    for k in range(int(rec["packet_completed"][v])):
                        arr = int(q_snaps[v][k])
                        if warmup <= arr < score_end:
                            cohort_completed_delays.append(slot - arr + 1)
                            ep_cohort_comp += 1
            obs, infos = nxt, ninf

        assert gen + carry_in == drop + comp + carry_out_score, "Scored-window packet ledger conservation failed!"
        ep_cohort_unfin = sum(sum(warmup <= pkt[1] < score_end for pkt in q) for q in eenv.queues)
        assert ep_cohort_gen == ep_cohort_drop + ep_cohort_comp + ep_cohort_unfin, "Arrival-cohort conservation failed!"

        cohort_gen_total += ep_cohort_gen
        cohort_drop_total += ep_cohort_drop
        cohort_unfinished_total += ep_cohort_unfin

        sys_g = served_bits / (scored_slots * 1e-3) / 1e6
        ep_metrics.append({
            "per_vt_goodput_mbps": sys_g / 10.0,
            "plr": drop / max(gen, 1),
            "pu_access_violation_rate": pu_acc / max(tx, 1),
            "pu_active_interference_rate": pu_viol / max(pu_busy, 1),
            "contention_loss_rate": cl / max(att, 1),
        })
    h_after = agent.parameter_hash()
    assert h_before == h_after, "Policy parameters mutated during evaluation!"

    if mode == "overlay_only":
        assert len(tx_dqi_ul) == 0, f"overlay_only had {len(tx_dqi_ul)} underlay transmissions!"
    if mode == "underlay_only":
        assert len(tx_dqi_ol) == 0, f"underlay_only had {len(tx_dqi_ol)} overlay transmissions!"

    d_arr = np.asarray(cohort_completed_delays, dtype=float)
    p50_d = float(np.quantile(d_arr, 0.50)) if len(d_arr) else float("nan")
    p95_d = float(np.quantile(d_arr, 0.95)) if len(d_arr) else float("nan")
    p99_d = float(np.quantile(d_arr, 0.99)) if len(d_arr) else float("nan")
    miss_50 = float((cohort_drop_total + np.sum(d_arr > 50.0) + cohort_unfinished_total) / max(cohort_gen_total, 1))
    miss_100 = float((cohort_drop_total + np.sum(d_arr > 100.0) + cohort_unfinished_total) / max(cohort_gen_total, 1))
    assert 0.0 <= miss_100 <= miss_50 <= 1.0

    t_all = compute_terciles(tx_dqi_all, tx_rt_all)
    t_ol = compute_terciles(tx_dqi_ol, tx_rt_ol)
    t_ul = compute_terciles(tx_dqi_ul, tx_rt_ul)

    def mk(k: str) -> float:
        return float(np.mean([e[k] for e in ep_metrics]))

    res = {
        "mode": mode,
        "arm": arm,
        "seed": seed,
        "eval_seeds": eval_seeds,
        "train_seconds": train_s,
        "per_vt_goodput_mbps": mk("per_vt_goodput_mbps"),
        "plr": mk("plr"),
        "p50_delay_ms": p50_d,
        "p95_delay_ms": p95_d,
        "p99_delay_ms": p99_d,
        "miss_50ms_rate": miss_50,
        "miss_100ms_rate": miss_100,
        "cohort_generated": cohort_gen_total,
        "cohort_dropped": cohort_drop_total,
        "cohort_completed": len(cohort_completed_delays),
        "cohort_unfinished": cohort_unfinished_total,
        "pu_access_violation_rate": mk("pu_access_violation_rate"),
        "pu_active_interference_rate": mk("pu_active_interference_rate"),
        "contention_loss_rate": mk("contention_loss_rate"),
        "terciles_all": t_all,
        "terciles_ol": t_ol,
        "terciles_ul": t_ul,
        "ledger_ok": True,
        "cohort_ok": True,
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
        "mode", "arm", "seed", "train_seconds", "per_vt_goodput_mbps", "plr",
        "p50_delay_ms", "p95_delay_ms", "p99_delay_ms", "miss_50ms_rate", "miss_100ms_rate",
        "cohort_generated", "cohort_dropped", "cohort_completed", "cohort_unfinished",
        "pu_access_violation_rate", "pu_active_interference_rate", "contention_loss_rate",
        "ledger_ok", "cohort_ok", "frozen_ok",
    ]
    with (out_dir / "summary_rows.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fieldnames})

    by_mas = {(r["mode"], r["arm"], int(r["seed"])): r for r in rows}
    contrasts = {}
    for md in MODES:
        seeds = sorted(s for (m, a, s) in by_mas if m == md and a == "dqi_guided" and (md, "neutral_dqi", s) in by_mas)
        if not seeds:
            continue
        contrasts[md] = {
            "seeds": seeds,
            "delta_G_mbps": paired_summary([by_mas[(md, "dqi_guided", s)]["per_vt_goodput_mbps"] - by_mas[(md, "neutral_dqi", s)]["per_vt_goodput_mbps"] for s in seeds]),
            "delta_p95_delay_ms": paired_summary([by_mas[(md, "dqi_guided", s)]["p95_delay_ms"] - by_mas[(md, "neutral_dqi", s)]["p95_delay_ms"] for s in seeds]),
            "delta_p99_delay_ms": paired_summary([by_mas[(md, "dqi_guided", s)]["p99_delay_ms"] - by_mas[(md, "neutral_dqi", s)]["p99_delay_ms"] for s in seeds]),
            "delta_miss_50ms_pp": paired_summary([(by_mas[(md, "dqi_guided", s)]["miss_50ms_rate"] - by_mas[(md, "neutral_dqi", s)]["miss_50ms_rate"]) * 100 for s in seeds]),
            "delta_miss_100ms_pp": paired_summary([(by_mas[(md, "dqi_guided", s)]["miss_100ms_rate"] - by_mas[(md, "neutral_dqi", s)]["miss_100ms_rate"]) * 100 for s in seeds]),
            "delta_PLR_pp": paired_summary([(by_mas[(md, "dqi_guided", s)]["plr"] - by_mas[(md, "neutral_dqi", s)]["plr"]) * 100 for s in seeds]),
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

    out_dir = THIS_DIR / ("pilot_outputs_v3" if args.mode == "pilot" else "formal_outputs_v3")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.aggregate_only:
        aggregate(out_dir)
        return

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()] if args.seeds else ([901, 902] if args.mode == "pilot" else [1, 2, 3, 4, 5])
    train_slots = args.train_slots or (2000 if args.mode == "pilot" else 30000)
    warmup = 200 if args.mode == "pilot" else 500
    scored_slots = args.scored_slots or (1000 if args.mode == "pilot" else 5000)
    eval_total_slots = warmup + scored_slots + DRAIN_SLOTS
    eval_episodes = args.eval_episodes or (2 if args.mode == "pilot" else 5)

    cfg = copy.deepcopy(read_json(EXP_REPO / "configs" / "r2_r05c02_dqi_sensitivity_v2.json"))
    cfg["num_channels"] = 10
    cfg["rl_num_vehicles"] = 10
    torch.set_num_threads(int(cfg["torch_threads"]))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pre = read_json(R5C2_ROOT / "data" / "preprocessing.json")
    t00 = read_json(R5C2_ROOT / "model_index.json")["T00"]
    dqi_pred = FrozenDQIV2(t00["model_path"], t00["identity"], pre, device=device)
    r_ref = float(read_json(Path(t00["model_path"]).with_suffix(".meta.json"))["r_ref_mbps"])
    dqi_cfg = {"scale": 1.0, "rule": "exp"}

    all_eval_seeds = [eval_seed_for(s, ep, args.mode) for s in seeds for ep in range(eval_episodes)]
    preflight_done = False

    for s in seeds:
        print(f"=== [{args.mode.upper()} v3 | dev={device}] Building traces & frozen guidance cache seed={s} ===", flush=True)
        train_b = generate(cfg, s, train_slots, 10, f"r5c2v3_{args.mode}_tr")
        train_tr_base = train_b.trace()
        fill_dqi(train_b, train_tr_base, dqi_pred, cfg["freshness"]["main_update_slots"], dqi_cfg, cfg)
        fill_theta(train_b, train_tr_base, cfg)

        if not preflight_done:
            preflight_invariants(cfg, seeds, all_eval_seeds, train_b, train_tr_base, r_ref)
            preflight_done = True

        ep_seeds = [eval_seed_for(s, ep, args.mode) for ep in range(eval_episodes)]
        eval_bs = [generate(cfg, es, eval_total_slots, 10, f"r5c2v3_{args.mode}_ev{ep}") for ep, es in enumerate(ep_seeds)]
        eval_tr_bases = []
        for eb in eval_bs:
            etr = eb.trace()
            fill_dqi(eb, etr, dqi_pred, cfg["freshness"]["main_update_slots"], dqi_cfg, cfg)
            fill_theta(eb, etr, cfg)
            eval_tr_bases.append(etr)

        for md in MODES:
            for arm in ARMS:
                rfile = out_dir / "runs" / f"{md}__{arm}__s{s}.json"
                if args.resume and rfile.exists():
                    print(f"[SKIP] {md} | {arm} | s={s}", flush=True)
                    continue
                ckpt_path = out_dir / "checkpoints" / f"{md}__{arm}__s{s}.pt"
                res = run_single(md, arm, s, train_b, train_tr_base, eval_bs, eval_tr_bases, ep_seeds, cfg, r_ref, warmup, scored_slots, ckpt_path)
                save_json(rfile, res)
                ta = res["terciles_all"]
                print(
                    f"[DONE] {md:13s} | {arm:11s} | s={s} | G={res['per_vt_goodput_mbps']:.2f} | "
                    f"p95/99={res['p95_delay_ms']:.0f}/{res['p99_delay_ms']:.0f}ms | "
                    f"miss100={res['miss_100ms_rate']*100:5.1f}% | "
                    f"OL/UL={res['terciles_ol']['n_samples']}/{res['terciles_ul']['n_samples']} | "
                    f"T1/2/3={ta['low']:.1f}/{ta['mid']:.1f}/{ta['high']:.1f}",
                    flush=True,
                )
        del train_b, eval_bs
        gc.collect()
        aggregate(out_dir)


if __name__ == "__main__":
    main()
