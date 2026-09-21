#!/usr/bin/env python3
"""
POOL CUT-OFF SWEEP for horizon 16 — what is the most sensible candidate-pool
size for horizon >= 10?

Runs the SAME transfer-plan MILP (same squad, budget, forecast gw4..gw19,
horizon 16) for per-position pool sizes [15, 20, 25, 30, 35, 40] at the
production auto time limit for big horizons (300s), and reports per size:
honest status, wall solve time, and total plan objective.

Larger pools are supersets, so their OPTIMUM can only be >=; the question is
whether top-30/35/40 actually DELIVER a better plan within 300s (or end up
worse / unsolvable because B&B drowns in the bigger binary space), i.e. the
best trade-off of "smallest pool that still lands >= top-25 objective".

Each pool cut is solved in its OWN process (fresh RAM) so an OOM/crash in one
cut cannot poison the next. Results accumulate in pool_cutoff_H16_rows.jsonl.

REPORT-ONLY: changes nothing; a changed BIG_HORIZON_POOL_TOP is only proposed
after the numbers justify it.
Usage:
    python3 scripts/core_insights/pool_cutoff.py --cut 20   # one cut
    python3 scripts/core_insights/pool_cutoff.py            # all cuts
"""

import os, sys, json, argparse
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

from transfer_planner import build_pool, solve_milp
from utils import load_bootstrap, fetch_squad, find_forecast
from diagnose_transfer_milp import parse_cbc_log

HORIZON = 16
TIME_LIMIT = 300   # production auto limit for horizon >= 10
CUTS = [15, 20, 25, 30, 35, 40]


def run_one(top_n, bootstrap, forecast, squad_ids, budget, horizon_cols):
    """Solve a single pool cut and return its result row."""
    pool = build_pool(bootstrap, forecast, squad_ids, horizon_cols, top_n=top_n)
    log_path = os.path.join(ROOT, "data", "experimental",
                            f"poolcut_H16_top{top_n}.log")
    status, obj, results, solve_time = solve_milp(
        pool, forecast, budget, 1, HORIZON, 1, squad_ids,
        horizon_cols, time_limit=TIME_LIMIT, log_path=log_path)
    f = parse_cbc_log(log_path)
    row = {
        "top_n": top_n, "pool_size": int(len(pool)),
        "status": status, "solve_s": round(solve_time, 1),
        "obj": obj, "obj_per_gw": round(obj / HORIZON, 2),
        "n_results": len(results),
        "best_incumbent": f["best_incumbent"],
        "best_incumbent_time_s": f["best_incumbent_time"],
        "nodes": f["nodes"],
    }
    print(f"  top-{top_n:>2} pool={len(pool):>3} | {status:>9} | "
          f"solve={solve_time:6.1f}s | obj={obj:8.2f} "
          f"(per-GW {obj/HORIZON:6.2f}) | best_inc={f['best_incumbent']} "
          f"@{f['best_incumbent_time']}s | nodes={f['nodes']}")
    return row


def collect_rows(jsonl_path):
    rows = []
    if os.path.exists(jsonl_path):
        for line in open(jsonl_path):
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_report(rows):
    df = pd.DataFrame(rows).sort_values("top_n")
    has25 = bool(len(df)) and (df["top_n"] == 25).any()
    base25 = df[df["top_n"] == 25]["obj"].iloc[0] if has25 else float("nan")
    df["delta_vs_top25"] = df["obj"] - base25
    out_csv = os.path.join(ROOT, "data", "experimental", "pool_cutoff_H16.csv")
    df.to_csv(out_csv, index=False)
    with open(os.path.join(ROOT, "data", "experimental",
                           "pool_cutoff_H16.json"), "w") as f:
        json.dump(df.to_dict("records"), f, indent=2)
    print("\n" + "=" * 96)
    print(f"{'cut':<6}{'pool':<7}{'status':<10}{'solve_s':>9}"
          f"{'obj':>11}{'perGW':>8}{'delta25':>10}{'n_tr':>6}")
    print("-" * 96)
    for _, r in df.iterrows():
        print(f"{int(r['top_n']):<6}{int(r['pool_size']):<7}{r['status']:<10}"
              f"{r['solve_s']:>9.1f}{r['obj']:>11.2f}{r['obj_per_gw']:>8.2f}"
              f"{r['delta_vs_top25']:>10.2f}{int(r['n_results']):>6}")
    print("=" * 96)
    print(f"Saved: {out_csv}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cut", type=int, default=None,
                    help="Run a single pool cut (appends to result file); "
                         "omit to run all cuts.")
    ap.add_argument("--no-skip", action="store_true",
                    help="Do not skip already-solved cuts (for replicate runs).")
    args = ap.parse_args()
    jsonl = os.path.join(ROOT, "data", "experimental",
                         "pool_cutoff_H16_rows.jsonl")
    cuts = [args.cut] if args.cut is not None else list(CUTS)

    print(f"=== POOL CUT-OFF SWEEP H={HORIZON}, time_limit={TIME_LIMIT}s ===")
    print(f"cuts: {cuts}")

    bootstrap = load_bootstrap()
    next_gw = 4
    current_gw = max(next_gw - 1, 1)
    processed = os.path.join(ROOT, "data", "processed")
    forecast, fc_path = find_forecast(processed, next_gw, HORIZON)

    pred_by_id = dict(zip(forecast["element_id"], forecast["gw" + str(next_gw)]))
    name_by_id = dict(zip(forecast["element_id"], forecast["name"]))
    price_by_id = dict(zip(forecast["element_id"], forecast["value"] / 10.0))
    squad, meta = fetch_squad(8089312, current_gw, bootstrap,
                              pred_by_id, name_by_id, price_by_id)
    budget = meta["value_total"] + meta["bank"]
    squad_ids = list(squad["element_id"])
    horizon_cols = [f"gw{next_gw + i}" for i in range(HORIZON)]
    print(f"budget {budget:.1f}m | squad {len(squad_ids)} | {fc_path}")

    fresh = {r["top_n"] for r in collect_rows(jsonl)} if not args.no_skip else set()
    ran_any = False
    for top_n in cuts:
        if top_n in fresh:
            print(f"  top-{top_n} already solved, skipping")
            continue
        row = run_one(top_n, bootstrap, forecast, squad_ids, budget,
                      horizon_cols)
        with open(jsonl, "a") as f:
            f.write(json.dumps(row) + "\n")
        ran_any = True

    save_report(collect_rows(jsonl))


if __name__ == "__main__":
    main()