"""R6-C3 & R5-C6 (v2, unified Model A): Frozen Predictor Ranking & Imperfect BS History Evaluation.

Unifies Table III by evaluating the exact selected Model A checkpoints and 12 confirmation
trajectories (81284001..81284012) from results/predictor_generalization_20261028_v2/:
  - DQI: single_bounded_s1701 (SHA256 verified against study_frozen.json)
  - Occupancy: mixed_causal_readout_s1703 (SHA256 verified against study_frozen.json)
Condition names and parameters are loaded directly from configs/predictor_generalization_20261028.json
with strict identity assertions so condition-label mismatches cannot occur.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.stats import rankdata
import torch

EXP_REPO = Path(__file__).resolve().parents[2]
if str(EXP_REPO / "src") not in sys.path:
    sys.path.insert(0, str(EXP_REPO / "src"))

from cvn_rl.experiments.predictor_generalization_20261028 import data as gen_data
from cvn_rl.experiments.predictor_generalization_20261028 import models as gen_models

GEN_CFG_PATH = EXP_REPO / "configs" / "predictor_generalization_20261028.json"
GEN_ROOT = EXP_REPO / "results" / "predictor_generalization_20261028_v2"
OUT_JSON = Path(__file__).resolve().parent / "summary" / "predictor_checks_v2_modelA.json"

EXPECTED_DQI_SHA = "9b767957182a8a1a066ef6dbd48cf1977c87131b3698439df579ce2f2f9d3d58"
EXPECTED_OCC_SHA = "1f4c7266583f1c171655423b77f422e32b2e96c1e4761fafec662c5e89b893b4"

TABLE3_DQI_CONDITIONS = [
    ("covered_60", "60 km/h (ref.)"),
    ("unseen_45", "45 km/h"),
    ("unseen_90", "90 km/h"),
    ("unseen_15", "15 km/h"),
    ("unseen_150", "150 km/h"),
    ("speed_switch", "90->45->150 km/h"),
    ("covered_30", "30 km/h (covered)"),
    ("covered_120", "120 km/h (covered)"),
]

TABLE3_OCC_CONDITIONS = [
    ("covered_periodic_50", "50/20/+-5 (ref.)"),
    ("unseen_periodic_70", "70/21/+-7"),
    ("unseen_periodic_110", "110/66/+-11"),
    ("unseen_markov_008_012", "Markov (0.08, 0.12)"),
    ("unseen_markov_003_017", "Markov (0.03, 0.17)"),
    ("unseen_semimarkov", "Semi-Markov"),
    ("pu_switch", "Periodic->Markov"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def listnet_prob_loss(p: np.ndarray, y: np.ndarray) -> float:
    """ListNet cross-entropy with unit temperature on normalized scores in [0, 1]."""
    p_shift = p - np.max(p, axis=1, keepdims=True)
    y_shift = y - np.max(y, axis=1, keepdims=True)
    py = np.exp(y_shift)
    py = py / np.sum(py, axis=1, keepdims=True)
    log_pp = p_shift - np.log(np.sum(np.exp(p_shift), axis=1, keepdims=True))
    return float(-np.mean(np.sum(py * log_pp, axis=1)))


def eval_ranking(p: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    mse = float(np.mean((p - y) ** 2))
    lnet = listnet_prob_loss(p, y)
    # Match frozen generalization benchmark (r5c4_ood_v2/metrics.py): ptp > 1e-8
    y_var = np.ptp(y, axis=1) > 1e-8
    p_var = np.ptp(p, axis=1) > 1e-8
    valid_y = y_var
    valid_rho = y_var & p_var

    n_valid_y = int(np.sum(valid_y))
    n_valid_rho = int(np.sum(valid_rho))
    if n_valid_y == 0:
        return {
            "mse": mse,
            "listnet": lnet,
            "spearman": float("nan"),
            "ndcg3": float("nan"),
            "top1": float("nan"),
            "uniform_ndcg3": float("nan"),
            "uniform_top1": float("nan"),
            "valid_rows": 0,
            "valid_rho_rows": 0,
        }

    # Spearman on rows where both y and p have non-zero ptp > 1e-8
    rhos = []
    for i in np.flatnonzero(valid_rho):
        rp = rankdata(p[i])
        ry = rankdata(y[i])
        rp -= rp.mean()
        ry -= ry.mean()
        denom = np.sqrt(np.sum(rp * rp) * np.sum(ry * ry))
        if denom > 1e-12:
            rhos.append(float(np.sum(rp * ry) / denom))

    # NDCG@3 and tie-aware Top-1 on all rows where ptp(y) > 1e-8
    discounts = 1.0 / np.log2(np.arange(2, 5))
    ndcg3_vals = []
    uni_ndcg3_vals = []
    top1_vals = []
    uni_top1_vals = []
    for i in np.flatnonzero(valid_y):
        yi = y[i]
        pi = p[i]
        order = np.argsort(-pi, kind="mergesort")[:3]
        ideal = np.sort(yi)[::-1][:3]
        idcg = float(np.sum(ideal * discounts))
        if idcg > 1e-12:
            ndcg3_vals.append(float(np.sum(yi[order] * discounts) / idcg))
            uni_ndcg3_vals.append(float(np.mean(yi) * np.sum(discounts) / idcg))
        y_max = np.max(yi)
        top_set = np.abs(yi - y_max) <= 1e-8
        p_max = np.max(pi)
        pred_top = np.abs(pi - p_max) <= 1e-12
        top1_vals.append(float(np.mean(top_set[pred_top])))
        uni_top1_vals.append(float(np.mean(top_set)))

    return {
        "mse": mse,
        "listnet": lnet,
        "spearman": float(np.mean(rhos)) if rhos else float("nan"),
        "ndcg3": float(np.mean(ndcg3_vals)) if ndcg3_vals else float("nan"),
        "top1": float(np.mean(top1_vals)) if top1_vals else float("nan"),
        "uniform_ndcg3": float(np.mean(uni_ndcg3_vals)) if uni_ndcg3_vals else float("nan"),
        "uniform_top1": float(np.mean(uni_top1_vals)) if uni_top1_vals else float("nan"),
        "valid_rows": n_valid_y,
        "valid_rho_rows": len(rhos),
    }


def run_dqi_model_a(cfg: dict[str, Any], frozen: dict[str, Any]) -> dict[str, Any]:
    sel = frozen["selected"]["dqi"]
    model_key = f"{sel['family']}_s{sel['training_seed']}"
    assert model_key == "single_bounded_s1701", f"Unexpected selected DQI model: {model_key}"
    dqi_path = GEN_ROOT / sel["model_path"]
    dqi_sha = sha256_file(dqi_path)
    assert dqi_sha == EXPECTED_DQI_SHA, f"DQI SHA mismatch: {dqi_sha}"

    cfg_cond_map = {c["name"]: c for c in cfg["dqi_confirmation"]}
    seeds = [int(s) for s in cfg["confirmation_environment_seeds"]]
    assert len(seeds) == 12, f"Expected 12 confirmation seeds, got {len(seeds)}"

    print("=== Model A DQI Ranking (single_bounded_s1701, 12 confirmation trajectories) ===")
    hdr = (
        f"{'Condition':20s} | {'Tr':5s} | {'MSE':6s} {'ListNet':7s} | "
        f"{'DQI rho':7s} {'Pers rho':8s} | {'DQI NDCG3':9s} {'Pers NDCG3':10s} {'Uni NDCG3':9s} | "
        f"{'DQI Top1':8s} {'Pers Top1':9s} {'Uni Top1':8s}"
    )
    print(hdr)
    print("-" * len(hdr))

    results: dict[str, Any] = {
        "model_key": model_key,
        "model_path": sel["model_path"],
        "model_sha256": dqi_sha,
        "seeds": seeds,
        "conditions": {},
    }

    for cname, label in TABLE3_DQI_CONDITIONS:
        assert cname in cfg_cond_map, f"Condition {cname} missing from config"
        per_trace = []
        for s in seeds:
            npz_path = GEN_ROOT / "predictions" / "dqi" / f"{cname}_s{s}.npz"
            assert npz_path.exists(), f"Missing prediction NPZ: {npz_path}"
            with np.load(npz_path, allow_pickle=False) as z:
                y = z["y"].astype(np.float64)
                p_dqi = z[model_key].astype(np.float64)
                p_pers = z["causal_past100ms"].astype(np.float64)
            m_dqi = eval_ranking(p_dqi, y)
            m_pers = eval_ranking(p_pers, y)
            per_trace.append({"seed": s, "dqi": m_dqi, "persistence": m_pers})

        valid_traces = [x for x in per_trace if x["dqi"]["valid_rows"] > 0]

        def avg_all(branch: str, key: str) -> float:
            return float(np.mean([x[branch][key] for x in per_trace]))

        def avg_valid(branch: str, key: str) -> float:
            vals = [x[branch][key] for x in valid_traces if np.isfinite(x[branch][key])]
            return float(np.mean(vals)) if vals else float("nan")

        row = {
            "label": label,
            "config_spec": cfg_cond_map[cname],
            "n_trajectories": len(per_trace),
            "n_valid_trajectories": len(valid_traces),
            "valid_rows_total": sum(x["dqi"]["valid_rows"] for x in per_trace),
            "dqi_mse": avg_all("dqi", "mse"),
            "dqi_listnet": avg_all("dqi", "listnet"),
            "pers_mse": avg_all("persistence", "mse"),
            "dqi_spearman": avg_valid("dqi", "spearman"),
            "pers_spearman": avg_valid("persistence", "spearman"),
            "dqi_ndcg3": avg_valid("dqi", "ndcg3"),
            "pers_ndcg3": avg_valid("persistence", "ndcg3"),
            "uni_ndcg3": avg_valid("dqi", "uniform_ndcg3"),
            "dqi_top1": avg_valid("dqi", "top1"),
            "pers_top1": avg_valid("persistence", "top1"),
            "uni_top1": avg_valid("dqi", "uniform_top1"),
        }
        results["conditions"][cname] = row
        print(
            f"{label:20s} | {row['n_valid_trajectories']:2d}/{row['n_trajectories']:2d} | "
            f"{row['dqi_mse']:6.4f} {row['dqi_listnet']:7.4f} | "
            f"{row['dqi_spearman']:7.3f} {row['pers_spearman']:8.3f} | "
            f"{row['dqi_ndcg3']:9.3f} {row['pers_ndcg3']:10.3f} {row['uni_ndcg3']:9.3f} | "
            f"{row['dqi_top1']*100:7.1f}% {row['pers_top1']*100:8.1f}% {row['uni_top1']*100:7.1f}%"
        )

    # Hard check against published Table III MSE & ListNet AND frozen condition_summary.csv valid rows & Spearman
    expected_t3 = {
        "covered_60": (0.0209, 2.3015),
        "unseen_45": (0.0291, 2.3013),
        "unseen_90": (0.0129, 2.3019),
        "unseen_15": (0.0531, 2.3001),
        "unseen_150": (0.0077, 2.3022),
        "speed_switch": (0.0162, 2.3017),
    }
    for k, (exp_mse, exp_ln) in expected_t3.items():
        got_mse = results["conditions"][k]["dqi_mse"]
        got_ln = results["conditions"][k]["dqi_listnet"]
        assert abs(round(got_mse, 4) - exp_mse) <= 1e-4, f"{k} MSE mismatch: {got_mse} vs {exp_mse}"
        assert abs(round(got_ln, 4) - exp_ln) <= 1e-4, f"{k} ListNet mismatch: {got_ln} vs {exp_ln}"

    csv_path = GEN_ROOT / "tables" / "condition_summary.csv"
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        csv_rows = {
            r["condition"]: r
            for r in csv.DictReader(f)
            if r["task"] == "dqi" and r["model"] == model_key and "::" not in r["condition"]
        }
    for cname, _ in TABLE3_DQI_CONDITIONS:
        cr = csv_rows[cname]
        got = results["conditions"][cname]
        assert got["n_valid_trajectories"] == int(cr["spearman_valid_trajectories"]) == 8, (
            f"{cname} valid trajectories mismatch: {got['n_valid_trajectories']} vs {cr['spearman_valid_trajectories']}"
        )
        assert got["valid_rows_total"] == int(cr["ranking_valid_rows_total"]), (
            f"{cname} valid rows mismatch: {got['valid_rows_total']} vs {cr['ranking_valid_rows_total']}"
        )
        assert abs(got["dqi_spearman"] - float(cr["spearman_mean"])) <= 1e-6, (
            f"{cname} Spearman mismatch: {got['dqi_spearman']} vs {cr['spearman_mean']}"
        )
    print("-> DQI Table III MSE/ListNet & condition_summary.csv valid-row/Spearman assertions PASSED.")
    return results


def score_occ(p: np.ndarray, y_idle: np.ndarray) -> dict[str, float]:
    clipped = np.clip(p, 1e-7, 1.0 - 1e-7)
    bce = float(-np.mean(y_idle * np.log(clipped) + (1.0 - y_idle) * np.log1p(-clipped)))
    brier = float(np.mean((p - y_idle) ** 2))
    acc = float(np.mean((p >= 0.5) == (y_idle >= 0.5)))
    return {"acc": acc, "bce": bce, "brier": brier}


def corrupt_history(idle_true: np.ndarray, cspec: dict[str, Any], seed: int, cond_idx: int) -> tuple[np.ndarray, int]:
    bs_obs = idle_true.astype(np.float64).copy()
    delay = 0
    kind = cspec["kind"]
    if kind == "clean":
        return bs_obs, 0
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 60506, int(cond_idx)]))
    if kind == "missing":
        miss = rng.random(bs_obs.shape) < float(cspec["rate"])
        for ch in range(bs_obs.shape[1]):
            last_val = 0.5
            for t_idx in range(bs_obs.shape[0]):
                if miss[t_idx, ch]:
                    bs_obs[t_idx, ch] = last_val
                else:
                    last_val = bs_obs[t_idx, ch]
    elif kind == "error":
        flip = rng.random(bs_obs.shape) < float(cspec["rate"])
        bs_obs = np.where(flip, 1.0 - bs_obs, bs_obs)
    elif kind == "delay":
        delay = int(cspec["slots"])
    else:
        raise ValueError(f"Unknown corruption kind: {kind}")
    return bs_obs, delay


def run_occ_model_a(cfg: dict[str, Any], frozen: dict[str, Any]) -> dict[str, Any]:
    sel = frozen["selected"]["occupancy"]
    model_key = f"{sel['family']}_s{sel['training_seed']}"
    assert model_key == "mixed_causal_readout_s1703", f"Unexpected selected Occ model: {model_key}"
    occ_path = GEN_ROOT / sel["model_path"]
    occ_sha = sha256_file(occ_path)
    assert occ_sha == EXPECTED_OCC_SHA, f"Occ SHA mismatch: {occ_sha}"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = gen_models.build("occupancy", sel["family"]).to(device)
    model.load_state_dict(torch.load(occ_path, map_location=device, weights_only=True))
    state_hash = gen_models.freeze(model)

    cfg_cond_map = {c["name"]: c for c in cfg["occupancy_confirmation"]}
    seeds = [int(s) for s in cfg["confirmation_environment_seeds"]]
    updates = gen_data.UPDATES

    corruptions = [
        ("clean", {"kind": "clean"}),
        ("miss_10pct", {"kind": "missing", "rate": 0.10}),
        ("miss_30pct", {"kind": "missing", "rate": 0.30}),
        ("err_5pct", {"kind": "error", "rate": 0.05}),
        ("err_10pct", {"kind": "error", "rate": 0.10}),
        ("delay_1slot", {"kind": "delay", "slots": 1}),
        ("delay_2slot", {"kind": "delay", "slots": 2}),
        ("delay_4slot", {"kind": "delay", "slots": 4}),
    ]

    print(f"\n=== Model A Occupancy Imperfect BS History (mixed_causal_readout_s1703, device={device}, 12 trajectories) ===")
    hdr = f"{'PU Condition':22s} | {'Imperfection':12s} | {'Acc (%)':8s} | {'BCE':7s} | {'Brier':7s}"
    print(hdr)
    print("-" * len(hdr))

    results: dict[str, Any] = {
        "model_key": model_key,
        "model_path": sel["model_path"],
        "model_sha256": occ_sha,
        "device": device,
        "seeds": seeds,
        "conditions": {},
    }

    t0 = time.perf_counter()
    for c_idx, (cname, label) in enumerate(TABLE3_OCC_CONDITIONS):
        assert cname in cfg_cond_map, f"Condition {cname} missing from config"
        # Load all 12 confirmation traces once
        traces = []
        for s in seeds:
            tpath = GEN_ROOT / "data" / "occupancy" / "confirmation" / f"{cname}_s{s}.npz"
            assert tpath.exists(), f"Missing Occ trace: {tpath}"
            traces.append((s, gen_data.load_trace(tpath)))

        cond_out: dict[str, Any] = {"label": label, "config_spec": cfg_cond_map[cname], "corruptions": {}}
        for k_idx, (kname, kspec) in enumerate(corruptions):
            trace_scores = []
            for s, tr in traces:
                bs_obs, delay = corrupt_history(tr["idle"], kspec, s, c_idx * 100 + k_idx)
                x = gen_data.windows(bs_obs, 50, updates=updates - delay)
                p = gen_models.infer(model, x, device=device, batch=4096).reshape(len(updates), 10).astype(np.float64)
                y_true = tr["y"].astype(np.float64)
                trace_scores.append(score_occ(p, y_true))
            agg = {
                "acc_mean": float(np.mean([r["acc"] for r in trace_scores])),
                "acc_sd": float(np.std([r["acc"] for r in trace_scores], ddof=1)),
                "bce_mean": float(np.mean([r["bce"] for r in trace_scores])),
                "brier_mean": float(np.mean([r["brier"] for r in trace_scores])),
            }
            cond_out["corruptions"][kname] = agg
            print(
                f"{label:22s} | {kname:12s} | {agg['acc_mean']*100:7.2f}% | "
                f"{agg['bce_mean']:7.4f} | {agg['brier_mean']:7.4f}"
            )
        print("-" * len(hdr))
        results["conditions"][cname] = cond_out

    gen_models.assert_frozen(model, state_hash)

    # Hard check against published Table III clean BCE & Accuracy
    expected_occ_t3 = {
        "covered_periodic_50": (0.1091, 95.54),
        "unseen_periodic_70": (0.1361, 97.15),
        "unseen_periodic_110": (0.1202, 96.13),
        "unseen_markov_008_012": (0.3390, 90.49),
        "unseen_markov_003_017": (0.2303, 94.83),
        "unseen_semimarkov": (0.1351, 96.44),
        "pu_switch": (0.2288, 92.82),
    }
    for k, (exp_bce, exp_acc) in expected_occ_t3.items():
        got = results["conditions"][k]["corruptions"]["clean"]
        assert abs(round(got["bce_mean"], 4) - exp_bce) <= 2e-4, f"{k} BCE mismatch: {got['bce_mean']} vs {exp_bce}"
        assert abs(round(got["acc_mean"] * 100.0, 2) - exp_acc) <= 0.02, f"{k} Acc mismatch: {got['acc_mean']*100} vs {exp_acc}"
    print(f"-> Occupancy Table III clean BCE & Acc assertions PASSED in {time.perf_counter()-t0:.1f}s.")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dqi-only", action="store_true", help="Recompute only DQI ranking branch and preserve existing Occupancy branch.")
    args = parser.parse_args()

    cfg = json.loads(GEN_CFG_PATH.read_text(encoding="utf-8"))
    frozen = json.loads((GEN_ROOT / "study_frozen.json").read_text(encoding="utf-8"))
    assert cfg == frozen["config"], "Config JSON does not match study_frozen.json"
    assert cfg["confirmation_environment_seeds"] == list(range(81284001, 81284013)), "Unexpected confirmation seeds"

    dqi_res = run_dqi_model_a(cfg, frozen)
    if args.dqi_only and OUT_JSON.exists():
        existing = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        occ_res = existing["occ_imperfect_bs_modelA"]
        print("\n-> Preserved existing Occupancy JSON branch (--dqi-only).")
    else:
        occ_res = run_occ_model_a(cfg, frozen)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps({"dqi_ranking_modelA": dqi_res, "occ_imperfect_bs_modelA": occ_res}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved unified Model A summary to: {OUT_JSON}")


if __name__ == "__main__":
    main()
