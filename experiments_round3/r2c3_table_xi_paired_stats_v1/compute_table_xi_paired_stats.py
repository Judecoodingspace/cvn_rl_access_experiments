"""Compute exact 5-seed paired statistics (95% paired-t CI, Cohen's dz, exact two-sided sign-flip p)
for Table XI (Section V-K, Competitive M=10 and Abundant M=15) from formal per-seed CSVs.
Includes hard assertions reproducing published Table XI Means +/- SDs.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

EXP_REPO = Path(r"D:\Publishingpaper\Master_2ndpoint\cvn_rl_access_experiments")
E4_CSV = (
    EXP_REPO
    / "results"
    / "e4_n10_pilot"
    / "20260805_232538_multi_vehicle_baseline_comparison_run"
    / "tables"
    / "final_checkpoint_results.csv"
)
DYNA_CSV = (
    EXP_REPO
    / "results"
    / "revision_round2"
    / "r2c3_dyna_esn_legacy_append_v5"
    / "tables"
    / "dyna_per_seed.csv"
)
OUT_DIR = Path(__file__).resolve().parent

PUBLISHED_CHECK = {
    ("M10_N10_competitive", "independent_ddqn"): (15.62, 0.42, 2.34, 0.77, 29.98),
    ("M10_N10_competitive", "lstm_ddqn"): (14.89, 0.88, 6.87, 0.63, 41.92),
    ("M10_N10_competitive", "ddqn_no_esn"): (13.67, 0.99, 14.41, 0.91, 58.63),
    ("M10_N10_competitive", "proposed_esn_ddqn"): (13.41, 1.62, 16.07, 0.69, 59.41),
    ("M10_N10_competitive", "dyna_esn"): (9.57, 2.28, 39.93, 1.02, 76.53),
    ("M15_N10_abundant", "independent_ddqn"): (6.37, 0.02, 0.11, 1.09, 10.09),
    ("M15_N10_abundant", "lstm_ddqn"): (6.38, 0.01, 0.00, 0.79, 27.03),
    ("M15_N10_abundant", "ddqn_no_esn"): (6.27, 0.20, 1.65, 1.19, 62.29),
    ("M15_N10_abundant", "proposed_esn_ddqn"): (6.27, 0.21, 1.58, 0.99, 52.51),
    ("M15_N10_abundant", "dyna_esn"): (6.01, 0.69, 5.67, 0.50, 69.49),
}


def paired_stats(x: np.ndarray, y: np.ndarray) -> dict:
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    n = len(d)
    mean = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / np.sqrt(n)
    tcrit = float(stats.t.ppf(0.975, df=n - 1))
    ci = [mean - tcrit * se, mean + tcrit * se]
    dz = float(mean / sd) if sd > 0 else float("inf")
    obs = abs(mean)
    flips = [abs(float(np.mean(d * np.array(s)))) for s in itertools.product([-1, 1], repeat=n)]
    exact_p = float(sum(v >= obs - 1e-12 for v in flips) / len(flips))
    t_res = stats.ttest_rel(x, y)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "ci95": ci,
        "dz": dz,
        "exact_sign_flip_p": exact_p,
        "paired_t_p": float(t_res.pvalue),
        "raw": [float(v) for v in d],
    }


def main() -> None:
    e4 = pd.read_csv(E4_CSV)
    dy = pd.read_csv(DYNA_CSV)

    e4_u = pd.DataFrame(
        {
            "scenario": e4["scenario"],
            "agent": e4["agent"],
            "seed": e4["seed"].astype(int),
            "G_vt": e4["served_goodput_mbps"] / e4["num_vehicles"],
            "PLR": e4["plr"] * 100.0,
            "V_PU": e4["pu_access_violation_rate"] * 100.0,
            "CL": e4["contention_loss_rate"] * 100.0,
        }
    )
    dy_u = pd.DataFrame(
        {
            "scenario": dy["scenario"],
            "agent": "dyna_esn",
            "seed": dy["training_seed"].astype(int),
            "G_vt": dy["per_vt_goodput_mbps"],
            "PLR": dy["plr"] * 100.0,
            "V_PU": dy["pu_access_violation_rate"] * 100.0,
            "CL": dy["contention_loss_rate"] * 100.0,
        }
    )
    df = pd.concat([e4_u, dy_u], ignore_index=True)

    print("=== TABLE XI REPRODUCTION CHECK ===")
    for (sc, ag), (g_m, g_s, plr_m, vpu_m, cl_m) in PUBLISHED_CHECK.items():
        a = df[(df["scenario"] == sc) & (df["agent"] == ag)].sort_values("seed")
        assert list(a["seed"]) == [1, 2, 3, 4, 5], f"seed mismatch: {sc} {ag}"
        assert abs(round(a["G_vt"].mean(), 2) - g_m) <= 0.011, (sc, ag, a["G_vt"].mean(), g_m)
        assert abs(round(a["G_vt"].std(ddof=1), 2) - g_s) <= 0.011, (sc, ag, a["G_vt"].std(ddof=1), g_s)
        assert abs(round(a["PLR"].mean(), 2) - plr_m) <= 0.011, (sc, ag, a["PLR"].mean(), plr_m)
        assert abs(round(a["V_PU"].mean(), 2) - vpu_m) <= 0.011, (sc, ag, a["V_PU"].mean(), vpu_m)
        assert abs(round(a["CL"].mean(), 2) - cl_m) <= 0.011, (sc, ag, a["CL"].mean(), cl_m)
        print(
            f"  OK {sc:19s} | {ag:18s}: G={a.G_vt.mean():.2f}+/-{a.G_vt.std(ddof=1):.2f} | "
            f"PLR={a.PLR.mean():.2f}% | V_PU={a.V_PU.mean():.2f}% | CL={a.CL.mean():.2f}%"
        )

    pairs = [
        ("proposed_esn_ddqn", "dyna_esn"),
        ("independent_ddqn", "proposed_esn_ddqn"),
        ("lstm_ddqn", "proposed_esn_ddqn"),
        ("ddqn_no_esn", "proposed_esn_ddqn"),
        ("proposed_esn_ddqn", "dqn"),
        ("independent_ddqn", "dyna_esn"),
    ]

    out: dict = {"source_e4": str(E4_CSV.relative_to(EXP_REPO)), "source_dyna": str(DYNA_CSV.relative_to(EXP_REPO)), "regimes": {}}
    print("\n=== PAIRED CONTRASTS (n=5 paired seeds) ===")
    for sc in ["M10_N10_competitive", "M15_N10_abundant"]:
        out["regimes"][sc] = {}
        sub = df[df["scenario"] == sc]
        print(f"\n--- {sc} ---")
        for a1, a2 in pairs:
            key = f"{a1}_minus_{a2}"
            d1 = sub[sub["agent"] == a1].sort_values("seed")
            d2 = sub[sub["agent"] == a2].sort_values("seed")
            out["regimes"][sc][key] = {}
            for m in ["G_vt", "PLR", "V_PU", "CL"]:
                out["regimes"][sc][key][m] = paired_stats(d1[m].values, d2[m].values)
            g = out["regimes"][sc][key]["G_vt"]
            p = out["regimes"][sc][key]["PLR"]
            v = out["regimes"][sc][key]["V_PU"]
            cl = out["regimes"][sc][key]["CL"]
            print(
                f"{key:36s} | G: {g['mean']:+6.2f} [{g['ci95'][0]:+6.2f},{g['ci95'][1]:+6.2f}] dz={g['dz']:+5.2f} p_sf={g['exact_sign_flip_p']:.4f}"
                f" | PLR: {p['mean']:+6.2f} [{p['ci95'][0]:+6.2f},{p['ci95'][1]:+6.2f}] dz={p['dz']:+5.2f} p_sf={p['exact_sign_flip_p']:.4f}"
                f" | V_PU: {v['mean']:+5.2f} [{v['ci95'][0]:+5.2f},{v['ci95'][1]:+5.2f}] dz={v['dz']:+5.2f} p_sf={v['exact_sign_flip_p']:.4f}"
                f" | CL: {cl['mean']:+6.2f} [{cl['ci95'][0]:+6.2f},{cl['ci95'][1]:+6.2f}] dz={cl['dz']:+5.2f} p_sf={cl['exact_sign_flip_p']:.4f}"
            )

    out_path = OUT_DIR / "table_xi_paired_stats.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
