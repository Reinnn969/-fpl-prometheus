"""
wildcard_optimizer.py — Full 15-player squad rebuild using a Wildcard chip.

Unlike transfer_planner.py (greedy/heuristic single or double swap), a
Wildcard lets you replace ALL 15 players at once with no per-transfer cost, as
long as the total cost of the 15 stays within your budget.

Multi-GW optimisation: squad is rebuilt once, then XI + captain are optimised
independently per gameweek across the full horizon (4-8 GWs). This is solved
as a single ILP with `solve_milp(free_start=True)` — squad stays fixed after
the initial rebuild, XI/captain vary per GW.

Objective (maximise):
    sum over all GW [ XI base pts + captain pts ]  (no hit penalty — wildcard)

Constraints (per GW):
    - Total cost of the 15 <= budget (squad value + bank)
    - Exactly 2 GK, 5 DEF, 5 MID, 3 FWD
    - Max 3 players per club
    - Starting XI of 11 (formation valid): 1 GK, 3-5 DEF, 2-5 MID, 1-3 FWD
    - Squad continuity: s[t] = s[t-1] (no transfers after initial rebuild)
    - Captain subset of XI, exactly 1

Usage:
    python src/wildcard_optimizer.py [--team-id 8089312] [--horizon 8]
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from inference import _project_root
from utils import (POS_SHORT, load_bootstrap,
                   detect_next_gw, fetch_squad, load_manual_squad, find_forecast)

BENCH_WEIGHT = 0.1
UNAVAILABLE_STATUS = {"i", "s", "u"}

POS_SHORT_MAP = POS_SHORT   # {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
POS_NUM_ORDER = ["GKP", "DEF", "MID", "FWD"]


# ---------------------------------------------------------------------------
# Pool building (kept for backward-compat with transfer_planner import)
# ---------------------------------------------------------------------------

def build_player_pool(bootstrap, preds):
    """
    Build candidate pool from single-GW predictions. Kept for backward
    compatibility with transfer_planner.py which imports this function.
    For multi-GW wildcard, use _build_wildcard_pool() instead.
    """
    elem_meta = {e["id"]: e for e in bootstrap["elements"]}
    teams_map = {t["id"]: t["name"] for t in bootstrap["teams"]}
    rows = []
    for e in bootstrap["elements"]:
        eid = e["id"]
        status = e.get("status")
        chance = e.get("chance_of_playing_next_round")
        if status in UNAVAILABLE_STATUS:
            continue
        if chance is not None and chance <= 0:
            continue
        pos = e.get("element_type", 0)
        rows.append({
            "element_id": eid,
            "position": pos,
            "pos_short": POS_SHORT.get(pos, "???"),
            "team": teams_map.get(e.get("team"), "?"),
            "club": e.get("team"),
            "now_cost": e.get("now_cost", 0) / 10.0,
        })
    pool = pd.DataFrame(rows)
    pool = pool.merge(
        preds[["element_id", "name", "predicted_points"]],
        on="element_id", how="left")
    pool = pool.dropna(subset=["predicted_points"])
    return pool


def _build_wildcard_pool(bootstrap, forecast, top_per_pos=40):
    """
    Build the candidate pool for a wildcard: all available players from
    the multi-GW forecast, limited to top-N per position by horizon total.
    This keeps the ILP tractable while still giving enough candidates.
    """
    fc = forecast.copy()
    fc["horizon_total"] = fc.select_dtypes(include=[np.number]).drop(
        columns=["element_id", "position", "value"], errors="ignore"
    ).sum(axis=1)

    # Filter unavailable players
    elem_map = {e["id"]: e for e in bootstrap["elements"]}
    available_ids = set()
    for eid in fc["element_id"]:
        e = elem_map.get(eid, {})
        status = e.get("status")
        chance = e.get("chance_of_playing_next_round")
        if status in UNAVAILABLE_STATUS:
            continue
        if chance is not None and chance <= 0:
            continue
        available_ids.add(eid)

    fc = fc[fc["element_id"].isin(available_ids)].copy()

    # Top-N per position by horizon total
    pool_ids = set()
    for pos in [1, 2, 3, 4]:
        pos_fc = fc[fc["position"] == pos]
        top = pos_fc.nlargest(top_per_pos, "horizon_total")["element_id"]
        pool_ids.update(top)

    pool = fc[fc["element_id"].isin(pool_ids)].copy()
    pool = pool.sort_values(["position", "horizon_total"],
                            ascending=[True, False]).reset_index(drop=True)
    return pool


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

def _fmt_gw(g):
    """Normalize a GW key ('gw3' or 3) to int for display."""
    if g is None:
        return ""
    s = str(g)
    if s.startswith("gw"):
        s = s[2:]
    try:
        return int(s)
    except ValueError:
        return g


def print_wildcard_results(results, status_str, obj_val, solve_time, budget,
                           current_squad_pts, horizon_cols):
    """
    Print multi-GW wildcard results. Shows:
    - Rebuilt squad (15 players, fixed across all GWs)
    - Per-GW starting XI + captain (rotation allowed)
    - Total horizon points
    """
    is_feasible = status_str in ("Optimal", "Feasible")

    print("\n" + "=" * 72)
    print(f"WILDCARD OPTIMIZER — multi-GW rebuild ({len(horizon_cols)} gameweeks)")
    print("=" * 72)

    if not is_feasible:
        print(f"\nSolver status: {status_str} — no feasible solution found.")
        return

    opt_tag = "" if status_str == "Optimal" else \
        ("\n  BELUM TENTU OPTIMAL GLOBAL — ini solusi terbaik yang "
         "ditemukan dalam batas waktu.")

    print(f"\nSolver: {status_str}{opt_tag}")
    print(f"Solve time: {solve_time:.1f}s | Budget: {budget:.1f}m | "
          f"Horizon: {horizon_cols[0]}..{horizon_cols[-1]}")

    # --- Rebuilt squad (fixed across all GWs) ---
    if results:
        first = results[0]
        squad_ids = first["squad"]
        xi_ids = set(first["xi_ids"])
        # Build lookup from results
        name_map = {}
        for r in results:
            for item in r.get("xi_list", []):
                name_map[item["id"]] = item
            for item in r.get("bench_list", []):
                name_map[item["id"]] = item

        # Categorise: XI players (appear in GW1 XI) vs bench
        xi_players = [name_map[i] for i in first["xi_ids"] if i in name_map]
        bench_players = [name_map[i] for i in squad_ids
                         if i not in xi_ids and i in name_map]

        def _render_squad_table(title, rows):
            print(f"\n  {title}")
            print(f"  {'POS':<5}{'NAME':<22}{'PRED':>7}  {'COST':>7}")
            print("  " + "-" * 45)
            for r in rows:
                pts_str = f"{r['pred']:.2f}"
                cost_str = f"{r.get('cost', 0):.1f}"
                flag = "[C]" if r["captain"] else ""
                print(f"  {r['pos']:<5}{r['name']:<22}{pts_str:>7}  {cost_str:>7}  {flag}")

        _render_squad_table("REBUILT SQUAD — Starting XI (GW1)", xi_players)
        _render_squad_table("BENCH (4)", bench_players)

    # --- Per-GW XI + captain ---
    total_xi_capt = 0
    total_baseline = 0

    print("\n  " + "=" * 68)
    print("  PER-GAMEWEEK XI + CAPTAIN (squad fixed, XI/captain vary)")
    print("  " + "=" * 68)

    for r in results:
        gc = r["gw"]
        gw_int = _fmt_gw(gc)
        total_xi_capt += r["xi_capt"]

        # Formation
        xi_rows = r.get("xi_list", [])
        n_gk = sum(1 for x in xi_rows if x["pos"] == "GKP")
        n_df = sum(1 for x in xi_rows if x["pos"] == "DEF")
        n_md = sum(1 for x in xi_rows if x["pos"] == "MID")
        n_fw = sum(1 for x in xi_rows if x["pos"] == "FWD")
        formation = f"{n_gk}-{n_df}-{n_md}-{n_fw}"

        print(f"\n  --- {gc} ({formation}) ---")
        print(f"  {'POS':<5}{'NAME':<22}{'PRED':>7}  {'FLAG':<4}")
        print("  " + "-" * 40)
        for item in xi_rows:
            pts_str = f"{item['pred']:.2f}"
            flag = "[C]" if item["captain"] else ""
            print(f"  {item['pos']:<5}{item['name']:<22}{pts_str:>7}  {flag:<4}")

        print(f"  XI base: {r['xi_base']:.2f} | XI + captain: {r['xi_capt']:.2f}")

    # --- Baseline comparison ---
    if current_squad_pts:
        total_baseline = sum(current_squad_pts.get(gc, 0) for gc in horizon_cols)

    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)
    print(f"  Optimized total XI (captain x2): {total_xi_capt:.2f}")
    if total_baseline > 0:
        diff = total_xi_capt - total_baseline
        print(f"  Baseline total XI (no transfers): {total_baseline:.2f}")
        print(f"  Net gain over baseline: {diff:+.2f} pts "
              f"({(diff/max(total_baseline,1e-9))*100:+.1f}%)")

    print("\n  LIMITATION:")
    print("  - Harga pemain diasumsikan tetap (tidak ada price rise/fall).")
    print("  - Squad dipilih berdasarkan total prediksi di seluruh horison.")
    print("  - XI dan captain dioptimasi per-GW (rotasi diperbolehkan).")
    print("  - Akurasi menurun makin jauh gameweek-nya (limitasi model).")
    print("=" * 72)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_wildcard(team_id, gw, squad_override=None, horizon=8,
                 forecast_path=None, print_out=True):
    """
    Run the full wildcard optimisation across multiple gameweeks.

    Returns a dict with keys:
      bootstrap, next_gw, current_gw, forecast, fc_path, horizon_cols,
      budget, meta, pool, status, obj, results, solve_time,
      baseline_base, baseline_capt, team_name.
    """
    proc_dir = os.path.join(_project_root(), "data", "processed")

    bootstrap = load_bootstrap()
    next_gw = gw if gw else detect_next_gw(bootstrap)
    current_gw = max(next_gw - 1, 1)
    if print_out:
        print(f"Current GW (last deadline passed): GW{current_gw} | "
              f"Wildcard for GW{next_gw}..GW{next_gw+horizon-1}")

    # Load multi-GW forecast
    if forecast_path:
        forecast = pd.read_csv(forecast_path)
        fc_path = forecast_path
    else:
        forecast, fc_path = find_forecast(proc_dir, next_gw, horizon)
    horizon_cols = [f"gw{next_gw + i}" for i in range(horizon)]
    if print_out:
        print(f"Forecast: {fc_path}")

    # Squad + budget
    pred_by_id = dict(zip(forecast["element_id"], forecast["gw" + str(next_gw)]))
    name_by_id = dict(zip(forecast["element_id"], forecast["name"]))
    price_by_id = dict(zip(forecast["element_id"], forecast["value"] / 10.0))
    if squad_override:
        if print_out:
            print(f"📋 Menggunakan squad manual dari {squad_override} "
                  "(bukan fetch API) — pastikan datanya sesuai kondisi terkini.")
        squad, meta = load_manual_squad(squad_override, bootstrap,
                                        pred_by_id, name_by_id, price_by_id,
                                        team_id=team_id)
    else:
        squad, meta = fetch_squad(team_id, current_gw, bootstrap,
                                  pred_by_id, name_by_id, price_by_id)
    budget = meta["value_total"] + meta["bank"]
    if print_out:
        print(f"Squad value {meta['value_total']:.1f}m + bank {meta['bank']:.1f}m "
              f"= budget {budget:.1f}m")

    # Horizon-scaling mitigations for big manual horizons (see diagnosis):
    # shrink candidate pool to top-25/position and raise the solve limit.
    from transfer_planner import (solve_milp, greedy_xi_from_squad,
                                  BIG_HORIZON_MIN, BIG_HORIZON_POOL_TOP,
                                  BIG_HORIZON_TIME_LIMIT)
    big_horizon = horizon >= BIG_HORIZON_MIN
    top_per_pos = BIG_HORIZON_POOL_TOP if big_horizon else 40
    eff_time_limit = max(120, BIG_HORIZON_TIME_LIMIT) if big_horizon else 120

    # Build candidate pool (top-N per position by horizon total)
    pool = _build_wildcard_pool(bootstrap, forecast, top_per_pos=top_per_pos)
    if print_out:
        auto_note = (f"  [AUTO mitigasi horizon>=10: pool top-{top_per_pos}/posisi, "
                     f"time limit {eff_time_limit}s]") if big_horizon else ""
        print(f"Candidate pool: {len(pool)} players "
              f"({(pool['position']==1).sum()} GK / {(pool['position']==2).sum()} DEF / "
              f"{(pool['position']==3).sum()} MID / {(pool['position']==4).sum()} FWD)"
              f"{auto_note}")

    # Baseline: greedy XI from current squad across horizon
    fc_map = {r["element_id"]: r for _, r in forecast.iterrows()}
    baseline_base, baseline_capt = greedy_xi_from_squad(
        list(squad["element_id"]), fc_map, horizon_cols)

    # Solve multi-GW ILP with free_start=True (wildcard = free rebuild)
    if print_out:
        print(f"\n--- Solving multi-GW ILP (time limit {eff_time_limit}s) ---")
    status_str, obj_val, results, solve_time = solve_milp(
        pool, forecast, budget, ft_start=0, horizon=horizon,
        max_hit_per_gw=0, squad_ids=list(squad["element_id"]),
        horizon_cols=horizon_cols, time_limit=eff_time_limit,
        free_start=True)

    # Current squad's greedy XI pts per GW (for comparison)
    current_squad_pts = baseline_capt  # dict: gw_col -> xi_capt

    if print_out:
        print_wildcard_results(results, status_str, obj_val, solve_time,
                               budget, current_squad_pts, horizon_cols)

    return {
        "bootstrap": bootstrap, "next_gw": next_gw, "current_gw": current_gw,
        "forecast": forecast, "fc_path": fc_path, "horizon_cols": horizon_cols,
        "budget": budget, "meta": meta, "pool": pool,
        "status": status_str, "obj": obj_val,
        "results": results, "solve_time": solve_time,
        "baseline_base": baseline_base, "baseline_capt": baseline_capt,
        "team_name": meta["team_name"],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Wildcard multi-GW squad optimizer (MILP, free_start=True).")
    parser.add_argument("--team-id", type=int, default=8089312,
                        help="FPL team/manager ID (default 8089312).")
    parser.add_argument("--gw", type=int, default=None,
                        help="Override current gameweek (auto if omitted).")
    parser.add_argument("--horizon", type=int, default=8,
                        help="Number of gameweeks to plan (default 8, min 4).")
    parser.add_argument("--forecast", default=None,
                        help="Path to specific forecast CSV (auto-detect if omitted).")
    parser.add_argument("--squad-override", default=None, metavar="PATH",
                        help="Use a manual squad JSON instead of the FPL API.")
    args = parser.parse_args()

    horizon = max(args.horizon, 4)
    print(f"=== WILDCARD OPTIMIZER (multi-GW, {horizon} gameweeks, ILP) ===\n")

    run_wildcard(args.team_id, args.gw, squad_override=args.squad_override,
                 horizon=horizon, forecast_path=args.forecast)


if __name__ == "__main__":
    main()
