"""Pure-stdlib progress & summary viewer for R5-C5 / R6-C1 / R5-C6 closed-loop runs."""
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "formal_outputs"
CSV_PATH = ROOT / "summary_rows.csv"
CONTRAST_PATH = ROOT / "paired_contrasts.json"

if not CSV_PATH.exists():
    print(f"No formal summary yet at {CSV_PATH}")
    raise SystemExit(0)

rows = list(csv.DictReader(CSV_PATH.open(encoding="utf-8")))
by_ta = defaultdict(list)
for r in rows:
    by_ta[(r["traffic"], r["arm"])].append(r)

print(f"=== R5-C5/R6-C1/R5-C6 Formal Progress: {len(rows)} / 50 ({len(rows)/50*100:.1f}%) ===")
print(f"{'Traffic':20s} {'Arm':21s} | {'n':3s} | {'effAcc':7s} | {'G_VT (Mbps)':13s} | {'V_PU (%)':13s} | {'PU_act (%)':13s}")
print("-" * 102)
for tf in ("periodic_with_jitter", "fixed_markov"):
    arms = (
        ("ideal_zero_delay", "delayed_unaligned_h1", "delayed_aligned_h5", "bs_err10", "bs_miss30", "dqi_only_delayed")
        if tf == "periodic_with_jitter"
        else ("ideal_zero_delay", "delayed_unaligned_h1", "delayed_aligned_h5", "dqi_only_delayed")
    )
    for arm in arms:
        rs = by_ta[(tf, arm)]
        if not rs:
            print(f"{tf:20s} {arm:21s} | 0/5 |    -    |       -       |       -       |       -")
            continue
        def fmt(k, scale=1.0):
            vals = [float(x[k]) * scale for x in rs]
            if len(vals) == 1:
                return f"{vals[0]:6.2f}"
            return f"{statistics.mean(vals):5.2f}+-{statistics.stdev(vals):4.2f}"
        acc = statistics.mean([float(x["effective_occ_acc"]) * 100 for x in rs])
        print(
            f"{tf:20s} {arm:21s} | {len(rs)}/5 | {acc:6.1f}% | {fmt('per_vt_goodput_mbps'):13s} | "
            f"{fmt('pu_access_violation_rate',100):13s} | {fmt('pu_active_interference_rate',100):13s}"
        )
    print("-" * 102)

if CONTRAST_PATH.exists():
    c = json.loads(CONTRAST_PATH.read_text(encoding="utf-8"))
    print("\n=== Key Paired Contrasts ===")
    for tf, cmap in c.items():
        print(f"[{tf}]")
        for k, v in cmap.items():
            dg = v["delta_G_mbps"]
            dv = v["delta_V_pu_pp"]
            print(
                f"  {k:34s} (n={dg['n']}): dG={dg['mean']:+.2f} [{dg['ci95'][0]:+.2f}, {dg['ci95'][1]:+.2f}] | "
                f"dV_PU={dv['mean']:+.2f} [{dv['ci95'][0]:+.2f}, {dv['ci95'][1]:+.2f}]"
            )

