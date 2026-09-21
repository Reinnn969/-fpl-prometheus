#!/usr/bin/env python3
"""
HORIZON COMPARISON — apples-to-apples across horizons 4..16 with the CURRENT
(post-fix) production path (honest labeling + auto-shrink pool for H>=10 +
per-code time limits: 120s for H<10, auto-300s for H>=10).

Uses the SAME forecast (forecast_gw4_to_gw19.csv, sliced per horizon), SAME
live squad and SAME budget. Calls run_plan() directly (the real entry point).
To guarantee the same forecast file is selected for every horizon, the only
exact-match competitor (forecast_gw4_to_gw11.csv, which would hijack H=8) is
temporarily renamed away for the duration of the run and restored afterwards
(try/finally).

Per horizon it reports: honest status, solve time (s), total plan objective,
per-GW objective (total / horizon length) and recommended transfer count.

REPORT-ONLY: nothing in production is changed; the one data file is restored.
Usage: python3 scripts/core_insights/horizon_compare.py
"""

import os, sys, json
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

from transfer_planner import run_plan

HORIZONS = [4, 6, 8, 10, 12, 14, 16]
PROCESSED = os.path.join(ROOT, "data", "processed")
CONFLICT = os.path.join(PROCESSED, "forecast_gw4_to_gw11.csv")
CONFLICT_HIDDEN = CONFLICT + ".compare_backup"


def main():
    assert os.path.exists(CONFLICT), "expected forecast_gw4_to_gw11.csv present"
    os.rename(CONFLICT, CONFLICT_HIDDEN)
    rows = []
    try:
        for H in HORIZONS:
            pl = run_plan(8089312, 1, H, 1, 4, None, time_limit=120,
                          print_out=False)
            n_tr = sum(r["n_transfers"] for r in pl["results"])
            rows.append({
                "horizon": H,
                "status": pl["status"],
                "solve_s": round(pl["solve_time"], 1),
                "obj_total": round(pl["obj"], 2),
                "obj_per_gw": round(pl["obj"] / H, 2),
                "n_transfers": n_tr,
                "pool_size": int(len(pl["pool"])),
                "time_limit_used": pl["time_limit_used"],
                "fc": os.path.basename(pl["fc_path"]),
            })
            print(f"  H={H:>2} | {pl['status']:>9} | solve={pl['solve_time']:6.1f}s "
                  f"| obj={pl['obj']:8.2f} | per-GW={pl['obj']/H:7.2f} "
                  f"| tr={n_tr:>2} | pool={len(pl['pool'])} "
                  f"(tl={pl['time_limit_used']}s)")
    finally:
        if os.path.exists(CONFLICT_HIDDEN):
            os.rename(CONFLICT_HIDDEN, CONFLICT)

    df = pd.DataFrame(rows)
    out = os.path.join(ROOT, "data", "experimental", "horizon_compare.csv")
    df.to_csv(out, index=False)
    with open(os.path.join(ROOT, "data", "experimental",
                           "horizon_compare.json"), "w") as f:
        json.dump(df.to_dict("records"), f, indent=2)

    print("\n" + "=" * 84)
    print(f"{'H':<4}{'status':<10}{'solve_s':>9}{'obj_total':>12}"
          f"{'obj_per_GW':>11}{'n_tr':>6}{'pool':>7}{'time_limit':>12}")
    print("-" * 84)
    for _, r in df.iterrows():
        print(f"{int(r['horizon']):<4}{r['status']:<10}{r['solve_s']:>9.1f}"
              f"{r['obj_total']:>12.2f}{r['obj_per_gw']:>11.2f}"
              f"{int(r['n_transfers']):>6}{int(r['pool_size']):>7}"
              f"{int(r['time_limit_used']):>12}")
    print("=" * 84)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()