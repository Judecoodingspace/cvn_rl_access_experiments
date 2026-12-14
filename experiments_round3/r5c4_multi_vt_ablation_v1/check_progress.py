"""Live progress and paired-contrast viewer for R5-C4 Multi-VT Ablation formal runs."""
from __future__ import annotations

import json
from pathlib import Path

CONTROLLERS = ("proposed_esn_ddqn", "ddqn_no_esn", "lstm_ddqn", "independent_ddqn")
ARMS = ("full", "dqi_only", "prediction_only", "none")
SEEDS = (1, 2, 3, 4, 5)


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "formal_outputs"
    runs_dir = out_dir / "runs"
    done = {}
    if runs_dir.exists():
        for p in runs_dir.glob("*/result.json"):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                done[(d["controller"], d["arm"], int(d["seed"]))] = d
            except Exception:
                pass

    total = len(CONTROLLERS) * len(ARMS) * len(SEEDS)
    print(f"=== R5-C4 Multi-VT Ablation (N=15, M=10) Progress: {len(done)} / {total} ({len(done)/total*100:.1f}%) ===")
    print(f"{'Controller':20s} | {'full':6s} | {'dqi_on':6s} | {'pred_o':6s} | {'none':6s} | Mean G_Full | Mean V_Full")
    print("-" * 82)
    for c in CONTROLLERS:
        counts = [sum((c, a, s) in done for s in SEEDS) for a in ARMS]
        full_rows = [done[(c, "full", s)] for s in SEEDS if (c, "full", s) in done]
        g_str = f"{sum(r['per_vt_goodput_mbps'] for r in full_rows)/len(full_rows):7.2f}" if full_rows else "    ---"
        v_str = f"{sum(r['pu_access_violation_rate']*100 for r in full_rows)/len(full_rows):6.2f}%" if full_rows else "    ---"
        print(f"{c:20s} | {counts[0]:2d}/5   | {counts[1]:2d}/5   | {counts[2]:2d}/5   | {counts[3]:2d}/5   | {g_str:11s} | {v_str}")

    contrasts_path = out_dir / "paired_contrasts.json"
    if contrasts_path.is_file():
        contrasts = json.loads(contrasts_path.read_text(encoding="utf-8"))
        print("\n=== Paired Contrasts (so far) ===")
        for c in CONTROLLERS:
            if c not in contrasts or not contrasts[c]:
                continue
            print(f"[{c}]")
            for k, val in contrasts[c].items():
                n = len(val["seeds"])
                dg = val["delta_G_mbps"]
                dv = val["delta_V_pu_pp"]
                g_ci = f"[{dg['ci95'][0]:+.2f}, {dg['ci95'][1]:+.2f}]" if dg["ci95"] else "n=1"
                v_ci = f"[{dv['ci95'][0]:+.2f}, {dv['ci95'][1]:+.2f}]" if dv["ci95"] else "n=1"
                print(
                    f"  {k:22s} (n={n}): dG={dg['mean']:+.2f} Mbps {g_ci:16s} | "
                    f"dV_PU={dv['mean']:+.2f} pp {v_ci}"
                )


if __name__ == "__main__":
    main()

