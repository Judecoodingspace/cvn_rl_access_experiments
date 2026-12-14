"""R6-C3 & R5-C6 (Part 1): Frozen Predictor Ranking & Imperfect BS History Evaluation.

Reuses the exact frozen Attention-LSTM predictors and exact 5-seed OOD evaluation traces
from results/revision_round2/r5c4_predictor_ood_v2/ (Table III).
"""
from __future__ import annotations

import csv
import json
import os
import sys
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

from cvn_rl.predictors.frozen_predictor import FrozenPredictor
from cvn_rl.experiments.r5c4_ood_v2.data import occupancy as ood_occupancy
from cvn_rl.experiments.r5c4_ood_v2.protocol import context as ood_context

OOD_ROOT = EXP_REPO / "results" / "revision_round2" / "r5c4_predictor_ood_v2"
OCC_MODEL_PATH = EXP_REPO / "models" / "attention_lstm_bs_occupancy_h1.pt"
OCC_SHA256 = "c0d645858adf54bdcd04b9c0956629a9b11968a60013ff7d21ec5d8381cb7732"

SEEDS = (941401, 941402, 941403, 941404, 941405)
DQI_CASES = [
    ("R0", "60 km/h (Ref)"),
    ("C1", "45 km/h"),
    ("C2", "90 km/h"),
    ("M1", "15 km/h"),
    ("M2", "150 km/h"),
    ("M3", "90->45->150 km/h"),
    ("J1", "Joint (150->45 + P->M)"),
]
OCC_CASES = [
    ("R0", "50/20/+-5 (Ref)"),
    ("P1", "70/21/+-7"),
    ("P2", "110/66/+-11"),
    ("P3", "Markov (0.08, 0.12)"),
    ("J1", "Periodic->Markov"),
]

UPDATES = np.arange(200, 5200, 10)  # 500 update slots


def ndcg_at_k(scores: np.ndarray, y_true: np.ndarray, k: int = 3) -> np.ndarray:
    """Row-wise NDCG@k with exponential/linear relevance y_true in [0, 1]."""
    n_rows, m = y_true.shape
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    out = np.empty(n_rows, dtype=np.float64)
    for i in range(n_rows):
        rel = y_true[i]
        # Ideal DCG@k
        ideal_rel = np.sort(rel)[::-1][:k]
        idcg = float(np.sum(ideal_rel * discounts))
        if idcg <= 1e-12:
            out[i] = 1.0
            continue
        order = np.argsort(-scores[i], kind="mergesort")[:k]
        dcg = float(np.sum(rel[order] * discounts))
        out[i] = dcg / idcg
    return out


def eval_dqi_ranking(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Evaluate MSE, Spearman rho, NDCG@3, and tie-aware Top-1 on non-constant target rows."""
    mse = float(np.mean((p - y) ** 2))
    valid = np.ptp(y, axis=1) > 1e-8
    n_valid = int(np.sum(valid))
    if n_valid == 0:
        return {"mse": mse, "spearman": float("nan"), "ndcg3": float("nan"), "top1": float("nan"), "valid_rows": 0}

    pv, yv = p[valid], y[valid]
    top1 = np.abs(yv[np.arange(n_valid), np.argmax(pv, axis=1)] - yv.max(axis=1)) <= 1e-8
    ndcg3 = ndcg_at_k(pv, yv, k=3)

    # Spearman (0 if predictor is constant on a row)
    rhos = np.zeros(n_valid, dtype=np.float64)
    nonconst_p = np.ptp(pv, axis=1) > 1e-8
    if np.any(nonconst_p):
        rp = rankdata(pv[nonconst_p], axis=1)
        ry = rankdata(yv[nonconst_p], axis=1)
        rp -= rp.mean(axis=1, keepdims=True)
        ry -= ry.mean(axis=1, keepdims=True)
        denom = np.sqrt((rp * rp).sum(axis=1) * (ry * ry).sum(axis=1))
        rhos[nonconst_p] = (rp * ry).sum(axis=1) / np.maximum(denom, 1e-12)

    # Expected uniform random baseline on the exact same valid rows
    # Uniform top1 = mean fraction of channels tied at row max; uniform ndcg3 = mean(row_mean_y * sum(discounts)) / idcg
    discounts = 1.0 / np.log2(np.arange(2, 5))
    uni_top1 = float(np.mean(np.mean(np.abs(yv - yv.max(axis=1, keepdims=True)) <= 1e-8, axis=1)))
    uni_ndcg3_vals = []
    for i in range(n_valid):
        idcg = float(np.sum(np.sort(yv[i])[::-1][:3] * discounts))
        uni_ndcg3_vals.append(float(np.mean(yv[i]) * np.sum(discounts) / idcg) if idcg > 1e-12 else 1.0)

    return {
        "mse": mse,
        "spearman": float(np.mean(rhos)),
        "ndcg3": float(np.mean(ndcg3)),
        "top1": float(np.mean(top1)),
        "uniform_ndcg3": float(np.mean(uni_ndcg3_vals)),
        "uniform_top1": uni_top1,
        "valid_rows": n_valid,
    }


def run_r6c3_dqi_ranking() -> dict[str, Any]:
    results = {}
    print("=== R6-C3: Frozen DQI Ranking vs Persistence (10-ms lag) & Uniform Baselines ===")
    hdr = f"{'Case':24s} | {'Valid':5s} | {'DQI rho':8s} {'Pers rho':8s} | {'DQI NDCG3':9s} {'Pers NDCG3':10s} {'Uni NDCG3':9s} | {'DQI Top1':8s} {'Pers Top1':9s}"
    print(hdr)
    print("-" * len(hdr))
    for cid, label in DQI_CASES:
        per_seed = []
        for s in SEEDS:
            pred_npz = np.load(OOD_ROOT / "predictions" / "dqi" / f"{cid}_s{s}" / "arrays.npz")
            targ_npz = np.load(OOD_ROOT / "targets" / f"{cid}_s{s}" / "arrays.npz")
            # predictions: (500, 10) at UPDATES [200, 210, ..., 5190]
            # targets['y']: (5000, 10) at DECISIONS [200..5199] -> y[::10] aligns with UPDATES
            p_fresh = pred_npz["p"].astype(np.float64)
            y_fresh = targ_npz["y"][::10].astype(np.float64)
            # Causal persistence: latest *realized* 100-ms future-window DQI (finished by time t, i.e., 110 ms earlier: k-11)
            # Align Frozen DQI and Causal Persistence on t_idx = 11..499 (489 update rows)
            p_eval = p_fresh[11:]
            p_pers = y_fresh[:-11]
            y_eval = y_fresh[11:]

            m_dqi = eval_dqi_ranking(p_eval, y_eval)
            m_pers = eval_dqi_ranking(p_pers, y_eval)
            per_seed.append({"seed": s, "dqi": m_dqi, "persistence": m_pers})

        valid_seeds = [x for x in per_seed if x["dqi"]["valid_rows"] > 0]
        def avg(branch: str, key: str) -> float:
            vals = [x[branch][key] for x in valid_seeds if np.isfinite(x[branch][key])]
            return float(np.mean(vals)) if vals else float("nan")

        row = {
            "label": label,
            "valid_rows_total": sum(x["dqi"]["valid_rows"] for x in per_seed),
            "dqi_mse": float(np.mean([x["dqi"]["mse"] for x in per_seed])),
            "pers_mse": float(np.mean([x["persistence"]["mse"] for x in per_seed])),
            "dqi_spearman": avg("dqi", "spearman"),
            "pers_spearman": avg("persistence", "spearman"),
            "dqi_ndcg3": avg("dqi", "ndcg3"),
            "pers_ndcg3": avg("persistence", "ndcg3"),
            "uni_ndcg3": avg("dqi", "uniform_ndcg3"),
            "dqi_top1": avg("dqi", "top1"),
            "pers_top1": avg("persistence", "top1"),
            "uni_top1": avg("dqi", "uniform_top1"),
        }
        results[cid] = row
        print(
            f"{cid + ' ' + label:24s} | {row['valid_rows_total']:5d} | "
            f"{row['dqi_spearman']:8.4f} {row['pers_spearman']:8.4f} | "
            f"{row['dqi_ndcg3']:9.4f} {row['pers_ndcg3']:10.4f} {row['uni_ndcg3']:9.4f} | "
            f"{row['dqi_top1']*100:7.2f}% {row['pers_top1']*100:8.2f}%"
        )
    return results


def score_occ(p: np.ndarray, y_idle: np.ndarray) -> dict[str, float]:
    clipped = np.clip(p, 1e-7, 1.0 - 1e-7)
    bce = float(-np.mean(y_idle * np.log(clipped) + (1.0 - y_idle) * np.log1p(-clipped)))
    brier = float(np.mean((p - y_idle) ** 2))
    acc = float(np.mean((p >= 0.5) == (y_idle >= 0.5)))
    return {"acc": acc, "bce": bce, "brier": brier}


def predict_occ_from_history(occ_model: FrozenPredictor, bs_idle_obs: np.ndarray, updates: np.ndarray, delay_slots: int = 0) -> np.ndarray:
    """Predict P(idle at t) using BS observed idle history ending at t - 1 - delay_slots."""
    n_u = len(updates)
    x = np.empty((n_u * 10, 50, 1), dtype=np.float32)
    for idx, t in enumerate(updates):
        end = int(t) - delay_slots
        start = end - 50
        x[idx * 10 : (idx + 1) * 10, :, 0] = bs_idle_obs[start:end].T
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), 512):
            outs.append(occ_model.model(torch.from_numpy(x[i : i + 512])).numpy())
    del x
    return np.concatenate(outs).reshape(-1, 10).astype(np.float64)


def run_r5c6_imperfect_bs() -> dict[str, Any]:
    ctx = ood_context()
    occ_pred = FrozenPredictor(OCC_MODEL_PATH, device="cpu", expected_sha256=OCC_SHA256)
    occ_pred.model.eval()

    conditions = [
        ("clean", {"kind": "clean"}),
        ("miss_10pct", {"kind": "missing", "rate": 0.10}),
        ("miss_30pct", {"kind": "missing", "rate": 0.30}),
        ("err_5pct", {"kind": "error", "rate": 0.05}),
        ("err_10pct", {"kind": "error", "rate": 0.10}),
        ("delay_1slot", {"kind": "delay", "slots": 1}),
        ("delay_2slot", {"kind": "delay", "slots": 2}),
        ("delay_4slot", {"kind": "delay", "slots": 4}),
    ]

    results = {}
    print("\n=== R5-C6 (Part 1): Frozen Occupancy Predictor under Imperfect BS History (5 seeds) ===")
    hdr = f"{'PU Condition':22s} | {'Imperfection':12s} | {'Acc (%)':8s} | {'BCE':7s} | {'Brier':7s}"
    print(hdr)
    print("-" * len(hdr))

    for cid, label in OCC_CASES:
        results[cid] = {"label": label, "conditions": {}}
        for cname, cspec in conditions:
            seed_scores = []
            for s in SEEDS:
                occ_dict, _ = ood_occupancy(ctx, s, cid)
                idle_true = occ_dict["idle"].astype(np.float64)  # (5300, 10)
                y_target = idle_true[UPDATES]  # (500, 10)

                rng = np.random.default_rng(s * 100 + hash(cname) % 997)
                bs_obs = idle_true.copy()
                delay = 0
                if cspec["kind"] == "missing":
                    miss = rng.random(bs_obs.shape) < cspec["rate"]
                    # Causal last-observation-carried-forward (0.5 before first observation)
                    for ch in range(bs_obs.shape[1]):
                        last_val = 0.5
                        for t_idx in range(bs_obs.shape[0]):
                            if miss[t_idx, ch]:
                                bs_obs[t_idx, ch] = last_val
                            else:
                                last_val = bs_obs[t_idx, ch]
                elif cspec["kind"] == "error":
                    flip = rng.random(bs_obs.shape) < cspec["rate"]
                    bs_obs = np.where(flip, 1.0 - bs_obs, bs_obs)
                elif cspec["kind"] == "delay":
                    delay = int(cspec["slots"])

                p = predict_occ_from_history(occ_pred, bs_obs, UPDATES, delay_slots=delay)
                seed_scores.append(score_occ(p, y_target))

            agg = {
                "acc_mean": float(np.mean([x["acc"] for x in seed_scores])),
                "acc_sd": float(np.std([x["acc"] for x in seed_scores], ddof=1)),
                "bce_mean": float(np.mean([x["bce"] for x in seed_scores])),
                "brier_mean": float(np.mean([x["brier"] for x in seed_scores])),
            }
            results[cid]["conditions"][cname] = agg
            print(
                f"{cid + ' ' + label:22s} | {cname:12s} | {agg['acc_mean']*100:7.2f}% | "
                f"{agg['bce_mean']:7.4f} | {agg['brier_mean']:7.4f}"
            )
        print("-" * len(hdr))
    return results


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    r6c3 = run_r6c3_dqi_ranking()
    r5c6 = run_r5c6_imperfect_bs()
    payload = {"r6c3_dqi_ranking": r6c3, "r5c6_imperfect_bs_history": r5c6}
    (out_dir / "predictor_checks_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved full summary to {out_dir / 'predictor_checks_summary.json'}")


if __name__ == "__main__":
    main()

