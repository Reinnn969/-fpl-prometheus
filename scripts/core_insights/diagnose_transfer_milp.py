#!/usr/bin/env python3
"""
DIAGNOSIS — MILP transfer plan scaling (horizon vs solve success).

Reproduces the transfer-planner MILP for the SAME squad & budget across a
horizon sweep (4..16 GW) under a FIXED CBC time limit, and captures the full
CBC log per run to answer the key question:

  * Feasible-but-not-optimal (CBC found an incumbent, gap never closed), or
  * genuinely no feasible solution found.

Also runs an OPTIONAL pool-shrink probe (--shrink-test) to estimate whether
a smaller candidate pool (top-N per position) still solves in time and how
much objective it costs relative to the full pool.

REPORT-ONLY. Does not change any default, time limit, or production behavior.
Usage:
  python3 scripts/core_insights/diagnose_transfer_milp.py \
      --team-id 8089312 --gw 4 --time-limit 120
  python3 scripts/core_insights/diagnose_transfer_milp.py --shrink-test
"""

import os, sys, re, time, argparse, json
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

from transfer_planner import build_pool, solve_milp
from optimizer_engine import DEFAULT_GAP_REL
from utils import (load_bootstrap, detect_next_gw, fetch_squad,
                   load_manual_squad, find_forecast)

DEFAULT_HORIZONS = [4, 6, 8, 10, 12, 14, 16]


def parse_cbc_log(log_path):
    """Extract diagnosable facts from a CBC log file."""
    facts = {"final": None, "first_incumbent": None,
             "first_incumbent_time": None, "best_incumbent": None,
             "best_incumbent_time": None, "n_incumbents": None,
             "nodes": None}
    if not log_path or not os.path.exists(log_path):
        return facts
    text = open(log_path, encoding="utf-8", errors="replace").read()

    m = re.search(r"Result - (.+)", text)
    if m:
        facts["final"] = m.group(1).strip()

    # CBC 2.10:  "Cbc0012I Integer solution of X found by HEUR after N iters
    #              and M nodes (S seconds)"  (time in parentheses)
    pat_b = (r"Integer solution of ([\d.+-]+) found by \w+ after \d+ iterations"
             r" and \d+ nodes \(([\d.]+) seconds\)")
    # CBC 2.10 Cbc0004I: "Integer solution of X found after N iterations and
    #              M nodes (S seconds)"  (no "found by")
    pat_c = (r"Integer solution of ([\d.+-]+) found after \d+ iterations "
             r"and \d+ nodes \(([\d.]+) seconds\)")
    # Older CBC: "Integer solution of X found after N iterations and S seconds"
    pat_a = (r"Integer solution of ([\d.+-]+) found after \d+ iterations "
             r"and ([\d.]+) seconds\b")
    inc = [(float(a), float(t)) for a, t in
           re.findall(pat_b, text)] or \
          [(float(a), float(t)) for a, t in re.findall(pat_c, text)] or \
          [(float(a), float(t)) for a, t in re.findall(pat_a, text)]
    if inc:
        _, t0 = inc[0]
        facts["first_incumbent"] = inc[0][0]
        facts["first_incumbent_time"] = t0
        best_a, best_t = max(inc, key=lambda r: r[0])
        facts["best_incumbent"] = best_a
        facts["best_incumbent_time"] = best_t
        facts["n_incumbents"] = len(inc)

    nodes = re.findall(r"After (\d+) nodes", text)
    if nodes:
        facts["nodes"] = int(nodes[-1])
    return facts


def fetch_state(args):
    bootstrap = load_bootstrap()
    next_gw = args.gw if args.gw else detect_next_gw(bootstrap)
    current_gw = max(next_gw - 1, 1)
    max_h = max(args.horizons)
    if args.focus:
        max_h = max(max_h, max(int(s.split(":")[0].strip()) for s in args.focus))
    gw_end = next_gw + max_h - 1
    processed = os.path.join(ROOT, "data", "processed")
    forecast, fc_path = find_forecast(processed, next_gw, max_h)

    pred_by_id = dict(zip(forecast["element_id"], forecast["gw" + str(next_gw)]))
    name_by_id = dict(zip(forecast["element_id"], forecast["name"]))
    price_by_id = dict(zip(forecast["element_id"], forecast["value"] / 10.0))

    if args.squad_override:
        squad, meta = load_manual_squad(args.squad_override, bootstrap,
                                        pred_by_id, name_by_id, price_by_id)
    else:
        squad, meta = fetch_squad(args.team_id, current_gw, bootstrap,
                                  pred_by_id, name_by_id, price_by_id)
    budget = meta["value_total"] + meta["bank"]
    squad_ids = list(squad["element_id"])
    print(f"next_gw={next_gw} current_gw={current_gw} | budget={budget:.1f}m "
          f"(value {meta['value_total']:.1f}m + bank {meta['bank']:.1f}m) | "
          f"squad={len(squad_ids)} | forecast={fc_path}")
    return dict(bootstrap=bootstrap, next_gw=next_gw, current_gw=current_gw,
                forecast=forecast, fc_path=fc_path, budget=budget,
                squad_ids=squad_ids, meta=meta,
                pred_by_id=pred_by_id, name_by_id=name_by_id,
                price_by_id=price_by_id)


def one_run(st, args, H, top_n=None, label="", gap_rel=None):
    st_next_gw = st["next_gw"]
    horizon_cols = [f"gw{st_next_gw + i}" for i in range(H)]
    fc = st["forecast"].copy()
    fc["horizon_total"] = fc[horizon_cols].sum(axis=1)
    avail = set(fc[fc["horizon_total"].notna()]["element_id"])
    squad_ids = st["squad_ids"]
    if top_n is None:
        pool = build_pool(st["bootstrap"], fc, squad_ids, horizon_cols)
    else:
        in_squad = set(squad_ids) & avail
        pool_ids = set(in_squad)
        for pos in [1, 2, 3, 4]:
            pos_fc = fc[(fc["position"] == pos) & (~fc["element_id"].isin(in_squad))]
            pool_ids.update(pos_fc.nlargest(top_n, "horizon_total")["element_id"])
        pool = fc[fc["element_id"].isin(pool_ids)].copy()
        pool = pool.sort_values(["position", "horizon_total"],
                                ascending=[True, False]).reset_index(drop=True)

    if gap_rel is None:
        gap_rel = args.gap_rel
        gr_tag = f"gap=default" if args.gap_rel is None else f"gap={args.gap_rel}"
    else:
        gr_tag = f"gap={gap_rel}"

    # "default" must mean the repo's default. Passing None through would drop
    # the ratio flag and quietly probe CBC's looser built-in gap instead,
    # making every "gap=default" row incomparable with the rest.
    if gap_rel is None:
        gap_rel = DEFAULT_GAP_REL

    N_bin = H * (5 * len(pool) + 2)
    gr_sfx = f"_gap{str(gap_rel).replace('.','p')}" if gap_rel is not None else ""
    log_path = os.path.join(args.out_dir,
                            f"cbc_log_H{H}_top{top_n if top_n else '40'}{gr_sfx}.log")
    tag = f"H={H:>2} pool={len(pool):>3} top_n={top_n if top_n is not None else 40} {gr_tag}"
    t0 = time.time()
    status, obj, results, solve_time = solve_milp(
        pool, fc, st["budget"], args.free_transfers, H, args.max_hit_per_gw,
        squad_ids, horizon_cols, time_limit=args.time_limit, log_path=log_path,
        gap_rel=gap_rel)
    facts = parse_cbc_log(log_path)
    rec = {"label": label, "horizon": H, "top_n": top_n if top_n is not None else 40,
           "pool_size": len(pool), "n_binaries": N_bin,
           "status": status, "obj": obj, "wall_s": round(solve_time, 1),
           "cbc_final": facts["final"],
           "first_incumbent": facts["first_incumbent"],
           "first_incumbent_time_s": facts["first_incumbent_time"],
           "best_incumbent": facts["best_incumbent"],
           "best_incumbent_time_s": facts["best_incumbent_time"],
           "n_incumbents": facts["n_incumbents"], "nodes": facts["nodes"]}
    print(f"  {tag} | {status:>9} | wall={solve_time:6.1f}s | "
          f"cbc='{facts['final']}' | first_inc={facts['first_incumbent']} "
          f"@{facts['first_incumbent_time']}s | best={facts['best_incumbent']} "
          f"@ {facts['best_incumbent_time']}s ({facts['n_incumbents']} incs) | "
          f"nodes={facts['nodes']}")
    return rec


def reparse_logs(args):
    """Re-read existing CBC logs and refresh the summary tables."""
    rows = []
    for p in sorted(os.listdir(args.out_dir)):
        m = re.match(r"cbc_log_H(\d+)_top(\d+)(_gap\w+)?\.log$", p)
        if not m:
            continue
        H, top_n = int(m.group(1)), int(m.group(2))
        g = float(m.group(3).replace("_gap", "").replace("p", ".")) \
            if m.group(3) else None
        facts = parse_cbc_log(os.path.join(args.out_dir, p))
        rows.append({"horizon": H, "top_n": top_n, "gap_rel": g,
                     "cbc_final": facts["final"],
                     "first_incumbent": facts["first_incumbent"],
                     "first_incumbent_time_s": facts["first_incumbent_time"],
                     "best_incumbent": facts["best_incumbent"],
                     "best_incumbent_time_s": facts["best_incumbent_time"],
                     "n_incumbents": facts["n_incumbents"], "nodes": facts["nodes"]})
    df = pd.DataFrame(rows).sort_values(["horizon", "top_n"])
    df.to_csv(os.path.join(args.out_dir, "diagnose_transfer_milp_reparse.csv"),
              index=False)
    print(df.to_string(index=False))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team-id", type=int, default=8089312)
    ap.add_argument("--gw", type=int, default=4,
                    help="next_gw (planning starts here). Default 4.")
    ap.add_argument("--free-transfers", type=int, default=1)
    ap.add_argument("--max-hit-per-gw", type=int, default=1)
    ap.add_argument("--time-limit", type=int, default=120)
    ap.add_argument("--horizons", type=int, nargs="+", default=DEFAULT_HORIZONS)
    ap.add_argument("--squad-override", default=None)
    ap.add_argument("--shrink-test", action="store_true",
                    help="Also probe H=12/16 with top-25 and top-15 pools.")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "data", "experimental"))
    ap.add_argument("--gap-rel", type=float, default=None,
                    help="CBC relative gap to stop at (e.g. 0.01 = within 1 percent). "
                         f"Unset probes against the repo default ({DEFAULT_GAP_REL}), "
                         "not CBC's looser built-in one.")
    ap.add_argument("--focus", nargs="+", default=None,
                    help="Extra runs as H[:top_n[:gap_rel]], e.g. '16:25:0.01'.")
    ap.add_argument("--logs-only", action="store_true",
                    help="Re-parse existing cbc_log_*.log files, no solving.")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.logs_only:
        print("=== Re-parsing saved CBC logs ===")
        reparse_logs(args)
        return
    print("=== MILP TRANSFER-PLAN DIAGNOSIS (horizon scaling) ===")
    print(f"time_limit={args.time_limit}s fixed across all horizons | "
          f"horizons={args.horizons}")
    st = fetch_state(args)

    rows = []
    for H in args.horizons:
        rows.append(one_run(st, args, H))

    if args.shrink_test:
        print("\n--- pool shrink probe (top-N per position) ---")
        for H in (12, 16):
            if H not in args.horizons:
                continue
            for top_n in (25, 15):
                rows.append(one_run(st, args, H, top_n=top_n))

    if args.focus:
        print("\n--- focused probe (H:top_n[:gap_rel]) ---")
        for spec in args.focus:
            parts = [p.strip() for p in spec.split(":")]
            H = int(parts[0])
            top_n = int(parts[1]) if len(parts) > 1 and parts[1] else None
            gap = float(parts[2]) if len(parts) > 2 and parts[2] else None
            rows.append(one_run(st, args, H, top_n=top_n, gap_rel=gap))

    out_csv = os.path.join(args.out_dir, "diagnose_transfer_milp.csv")
    out_json = os.path.join(args.out_dir, "diagnose_transfer_milp.json")
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    with open(out_json, "w") as f:
        json.dump({"meta": {"time_limit": args.time_limit,
                            "horizons": args.horizons,
                            "team_id": args.team_id, "gw": st["next_gw"]},
                   "rows": rows}, f, indent=2)

    print("\n=== SUMMARY ===")
    print(df.to_string(index=False))
    print(f"\nSaved: {out_csv} / {out_json}")


if __name__ == "__main__":
    main()