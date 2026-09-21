#!/usr/bin/env python3
"""
TIMING-PLATEAU CHECK — does a longer time limit on the auto-shrunk pool
(horizon 16, top-25/posisision) actually improve the plan, or just burn wall
time?

Runs the SAME transfer-plan MILP (same squad, same budget, same pool 115,
same horizon cols gw4..gw19) at time limits [300, 600, 900] seconds and
compares:
  1. total plan objective (xi+captain points minus hits)
  2. objective gain vs the 300s baseline (pts and %)
  3. honest status (Feasible vs Optimal) at each limit
  4. best-incumbent progression from the CBC log (was the extra time spent
     actually improving the incumbent, or was the incumbent found early and
     the remaining time just B&B not closing the gap?)

REPORT-ONLY: changes nothing in production. Usage:
  python3 scripts/core_insights/timing_plateau.py [--time-limits 300 600 900]
"""

import os, sys, time, json, argparse
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

from transfer_planner import build_pool, solve_milp
from utils import load_bootstrap, fetch_squad, find_forecast
from diagnose_transfer_milp import parse_cbc_log

DEFAULT_LIMITS = [300, 600, 900]
HORIZON = 16
TOP_N = 25   # matches the auto-mitigation for horizon >= 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team-id", type=int, default=8089312)
    ap.add_argument("--gw", type=int, default=4)
    ap.add_argument("--time-limits", type=int, nargs="+", default=DEFAULT_LIMITS)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "data", "experimental"))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"=== TIMING-PLATEAU DATA H={HORIZON} pool top-{TOP_N} ===")
    print(f"time limits: {args.time_limits}s (same squad/budget/forecast)")

    bootstrap = load_bootstrap()
    next_gw = args.gw
    current_gw = max(next_gw - 1, 1)
    processed = os.path.join(ROOT, "data", "processed")
    forecast, fc_path = find_forecast(processed, next_gw, HORIZON)

    pred_by_id = dict(zip(forecast["element_id"], forecast["gw" + str(next_gw)]))
    name_by_id = dict(zip(forecast["element_id"], forecast["name"]))
    price_by_id = dict(zip(forecast["element_id"], forecast["value"] / 10.0))
    squad, meta = fetch_squad(args.team_id, current_gw, bootstrap,
                              pred_by_id, name_by_id, price_by_id)
    budget = meta["value_total"] + meta["bank"]
    squad_ids = list(squad["element_id"])
    forecast_cols = [f"gw{next_gw + i}" for i in range(HORIZON)]
    print(f"budget {budget:.1f}m | squad {len(squad_ids)} | {fc_path}")

    pool = build_pool(bootstrap, forecast, squad_ids, forecast_cols, top_n=TOP_N)
    print(f"pool: {len(pool)} players "
          f"({(pool['position']==1).sum()} GK / {(pool['position']==2).sum()} DEF / "
          f"{(pool['position']==3).sum()} MID / {(pool['position']==4).sum()} FWD)")

    rows = []
    for tl in args.time_limits:
        log_path = os.path.join(args.out_dir, f"plateau_H16_top25_tl{tl}.log")
        t0 = time.time()
        status, obj, results, solve_time = solve_milp(
            pool, forecast, budget, 1, HORIZON, 1, squad_ids,
            forecast_cols, time_limit=tl, log_path=log_path)
        wall = time.time() - t0
        f = parse_cbc_log(log_path)
        n_gw = len(results)
        row = {"time_limit_s": tl, "status": status, "wall_s": round(wall, 1),
               "obj": obj, "n_first_incumbent": f["first_incumbent"],
               "first_incumbent_time_s": f["first_incumbent_time"],
               "best_incumbent": f["best_incumbent"],
               "best_incumbent_time_s": f["best_incumbent_time"],
               "nodes": f["nodes"], "n_gw_results": n_gw}
        rows.append(row)
        print(f"  tl={tl:>4}s | {status:>9} | obj={obj:8.2f} | wall={wall:6.1f}s | "
              f"best_inc={f['best_incumbent']} @{f['best_incumbent_time']}s | "
              f"nodes={f['nodes']} | n_gw={n_gw}")

    df = pd.DataFrame(rows)
    base = df[df["time_limit_s"] == min(args.time_limits)].iloc[0]["obj"]
    df["delta_pts"] = df["obj"] - base
    df["delta_pct"] = 100.0 * (df["obj"] - base) / max(base, 1e-9)
    df = df.sort_values("time_limit_s")

    out_csv = os.path.join(args.out_dir, "timing_plateau_H16.csv")
    df.to_csv(out_csv, index=False)
    with open(os.path.join(args.out_dir, "timing_plateau_H16.json"), "w") as f:
        json.dump({"horizon": HORIZON, "top_n": TOP_N, "budget": budget,
                   "base_300s_obj": base, "rows": df.to_dict("records")},
                  f, indent=2)

    print("\n=== SUMMARY ===")
    print(f"baseline = {min(args.time_limits)}s obj {base:.2f}")
    for _, r in df.iterrows():
        note = ""
        if r["status"] == "Optimal":
            note = "  -> PROVEN OPTIMAL"
        print(f"  tl={int(r['time_limit_s']):>4}s  obj {r['obj']:8.2f} "
              f"({r['delta_pts']:+.2f} pts, {r['delta_pct']:+.2f}%)  "
              f"status={r['status']}{note}")
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()