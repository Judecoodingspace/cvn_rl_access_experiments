"""Zero-retraining 3-stage offline audit for R5-C1 (raw z -> normalized y -> predictor y_hat -> closed-loop summary)."""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.stats import spearmanr

EXP_REPO = Path(__file__).resolve().parents[2]
if str(EXP_REPO / "src") not in sys.path:
    sys.path.insert(0, str(EXP_REPO / "src"))

THIS_DIR = Path(__file__).resolve().parent
R5C2_ROOT = EXP_REPO / "results" / "revision_round2" / "r2_r05c02_dqi_sensitivity_v2"

from cvn_rl.experiments.r5c2_v2.data import raw_features
from cvn_rl.experiments.r5c2_v2.physics import generate
from cvn_rl.experiments.r5c2_v2.predictor import FrozenDQIV2
from cvn_rl.experiments.r5c2_v2.protocol import read_json
from cvn_rl.simulation.dqi_labels import compute_unnormalized_dqi

sys.path.insert(0, str(THIS_DIR))
from dqi_target_ablation_runner import VariantFrozenDQI, compute_variant_targets, make_rl_entry


def mean_spearman(a: np.ndarray, b: np.ndarray) -> float:
    vals = []
    for i in range(len(a)):
        if np.std(a[i]) < 1e-9 or np.std(b[i]) < 1e-9:
            continue
        r = spearmanr(a[i], b[i]).statistic
        if np.isfinite(r):
            vals.append(float(r))
    return float(np.mean(vals)) if vals else float("nan")


def main() -> None:
    cfg = read_json(EXP_REPO / "configs" / "r2_r05c02_dqi_sensitivity_v2.json")
    pre = read_json(R5C2_ROOT / "data" / "preprocessing.json")
    t00 = read_json(R5C2_ROOT / "model_index.json")["T00"]
    t00_pred = FrozenDQIV2(t00["model_path"], t00["identity"], pre, device="cpu")
    t00_r_ref = float(read_json(Path(t00["model_path"]).with_suffix(".meta.json"))["r_ref_mbps"])

    model_dir = THIS_DIR / "formal_models"
    predictors = {"proposed_dual_q": (t00_pred, t00_r_ref)}
    for arm in ("single_q_veh", "single_q_time", "mean_goodput", "mean_rate"):
        p = VariantFrozenDQI(model_dir / f"{arm}.pt", pre)
        predictors[arm] = (p, p.r_ref)

    bw_vec = np.resize(np.asarray(cfg["physics"]["bandwidth_mhz"], dtype=float), 10)
    bw_5 = bw_vec == 5.0
    bw_10 = bw_vec == 10.0
    bw_20 = bw_vec == 20.0

    audit_out: dict = {"stage1_and_2": {}, "stage3_formal_summary": {}}

    for sp in (60, 120):
        entry = make_rl_entry(cfg, sp)
        # Use 2 formal eval traces (seed 1001, 1002 style: 1*1000+1, 2*1000+1) with 200 future slots
        bundles = [generate(entry, s * 1000 + 1, 3000, 10, f"audit_s{sp}_{s}", future_slots=200) for s in (1, 2)]
        audit_out["stage1_and_2"][str(sp)] = {}

        for arm, (pred, r_ref) in predictors.items():
            z_all, y_all, yhat_all, fleet_all = [], [], [], []
            for b in bundles:
                updates = np.arange(200, b.slots, 10, dtype=int)
                src = updates - 1  # causal anchor a = t - 1
                rates = b.arrays["rate_mbps"]
                if arm == "proposed_dual_q":
                    z, _ = compute_unnormalized_dqi(rates, horizon_samples=100, vehicle_quantile=0.10, time_quantile=0.10, source_indices=src)
                else:
                    z = compute_variant_targets(rates, arm, src, horizon=100)
                fleet = compute_variant_targets(rates, "mean_rate", src, horizon=100)
                y = np.clip(z / max(r_ref, 1e-6), 0.0, 1.0)
                yhat = pred.predict_windows(raw_features(b)[: b.slots], updates, 128)
                z_all.append(z)
                y_all.append(y)
                yhat_all.append(yhat)
                fleet_all.append(fleet)

            z_cat = np.concatenate(z_all, axis=0)
            y_cat = np.concatenate(y_all, axis=0)
            yhat_cat = np.concatenate(yhat_all, axis=0)
            fleet_cat = np.concatenate(fleet_all, axis=0)

            y_sorted = np.sort(y_cat, axis=1)
            yhat_sorted = np.sort(yhat_cat, axis=1)

            row = {
                "r_ref_mbps": r_ref,
                "z_sat_all": float(np.mean(z_cat >= r_ref)),
                "z_sat_5mhz": float(np.mean(z_cat[:, bw_5] >= r_ref)),
                "z_sat_10mhz": float(np.mean(z_cat[:, bw_10] >= r_ref)),
                "z_sat_20mhz": float(np.mean(z_cat[:, bw_20] >= r_ref)),
                "z_zero_rate": float(np.mean(z_cat <= 1e-6)),
                "y_top1_tie_rate": float(np.mean((y_sorted[:, -1] - y_sorted[:, -2]) < 1e-4)),
                "y_top1_minus_top2": float(np.mean(y_sorted[:, -1] - y_sorted[:, -2])),
                "rho_z_vs_fleet": mean_spearman(z_cat, fleet_cat),
                "rho_y_vs_fleet": mean_spearman(y_cat, fleet_cat),
                "yhat_mean": float(np.mean(yhat_cat)),
                "yhat_std": float(np.std(yhat_cat)),
                "yhat_ge_099": float(np.mean(yhat_cat >= 0.99)),
                "yhat_top1_minus_top2": float(np.mean(yhat_sorted[:, -1] - yhat_sorted[:, -2])),
                "rho_yhat_vs_y": mean_spearman(yhat_cat, y_cat),
                "rho_yhat_vs_fleet": mean_spearman(yhat_cat, fleet_cat),
            }
            audit_out["stage1_and_2"][str(sp)][arm] = row
            print(
                f"[{sp:3d}km/h | {arm:15s}] Rref={r_ref:5.2f} | "
                f"sat(all/5/10/20)={row['z_sat_all']*100:4.1f}/{row['z_sat_5mhz']*100:4.1f}/{row['z_sat_10mhz']*100:4.1f}/{row['z_sat_20mhz']*100:4.1f}% | "
                f"y_tie={row['y_top1_tie_rate']*100:4.1f}% | rho(z,fl)={row['rho_z_vs_fleet']:.3f} rho(y,fl)={row['rho_y_vs_fleet']:.3f} | "
                f"yhat_gap={row['yhat_top1_minus_top2']:.4f} | rho(yhat,y)={row['rho_yhat_vs_y']:.3f} rho(yhat,fl)={row['rho_yhat_vs_fleet']:.3f}",
                flush=True,
            )

    # Stage 3: aggregate logged closed-loop metrics from formal_outputs/summary_rows.csv
    rows = list(csv.DictReader((THIS_DIR / "formal_outputs" / "summary_rows.csv").open(encoding="utf-8")))
    for sp in ("60", "120"):
        audit_out["stage3_formal_summary"][sp] = {}
        for arm in ("proposed_dual_q", "single_q_veh", "single_q_time", "mean_goodput", "mean_rate", "neutral_dqi"):
            sub = [r for r in rows if r["speed_kmh"] == sp and r["arm"] == arm]
            audit_out["stage3_formal_summary"][sp][arm] = {
                "G_mbps": float(np.mean([float(r["per_vt_goodput_mbps"]) for r in sub])),
                "PLR_pct": float(np.mean([float(r["plr"]) * 100 for r in sub])),
                "CL_pct": float(np.mean([float(r["contention_loss_rate"]) * 100 for r in sub])),
                "p95D_ms": float(np.mean([float(r["p95_queue_delay_ms"]) for r in sub])),
                "V_PU_pct": float(np.mean([float(r["pu_access_violation_rate"]) * 100 for r in sub])),
                "PU_act_pct": float(np.mean([float(r["pu_active_interference_rate"]) * 100 for r in sub])),
            }

    out_path = THIS_DIR / "formal_outputs" / "three_stage_audit.json"
    out_path.write_text(json.dumps(audit_out, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
