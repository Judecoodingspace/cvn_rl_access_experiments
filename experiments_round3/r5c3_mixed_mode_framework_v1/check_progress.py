"""Pure-stdlib progress & summary viewer for R5-C3 Panel C runs."""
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
by_m = defaultdict(list)
for r in rows:
    by_m[r["method"]].append(r)

print(f"=== R5-C3 Panel C Progress: {len(rows)} / 15 ({len(rows)/15*100:.1f}%) ===")
print(f"{'Method':20s} | {'Done':5s} | {'G_VT (Mbps)':14s} | {'PLR (%)':14s} | {'PU_act (%)':14s} | {'V_PU (%)':14s}")
print("-" * 92)
for m in ("adapted_hsac_2026", "reactive_ddqn", "proposed_ddqn"):
    rs = by_m[m]
    if not rs:
        print(f"{m:20s} |  0/5  | {'-':14s} | {'-':14s} | {'-':14s} | {'-':14s}")
        continue
    def fmt(k, scale=1.0):
        vals = [float(x[k]) * scale for x in rs]
        if len(vals) == 1:
            return f"{vals[0]:6.2f}"
        return f"{statistics.mean(vals):6.2f} +- {statistics.stdev(vals):4.2f}"
    print(
        f"{m:20s} |  {len(rs)}/5  | {fmt('per_vt_goodput_mbps'):14s} | {fmt('plr',100):14s} | "
        f"{fmt('pu_active_interference_rate',100):14s} | {fmt('pu_access_violation_rate',100):14s}"
    )

if CONTRAST_PATH.exists():
    c = json.loads(CONTRAST_PATH.read_text(encoding="utf-8"))
    print("\n=== Paired Contrasts ===")
    for k, v in c.items():
        dg = v["delta_G_mbps"]
        dp = v["delta_PU_active_pp"]
        dv = v["delta_V_pu_pp"]
        print(
            f"  {k:25s} (n={dg['n']}): dG={dg['mean']:+.2f} [{dg['ci95'][0]:+.2f}, {dg['ci95'][1]:+.2f}] | "
            f"dPU_act={dp['mean']:+.2f} [{dp['ci95'][0]:+.2f}, {dp['ci95'][1]:+.2f}] | "
            f"dV_PU={dv['mean']:+.2f} [{dv['ci95'][0]:+.2f}, {dv['ci95'][1]:+.2f}]"
        )

