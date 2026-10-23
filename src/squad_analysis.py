"""
squad_analysis.py — Read the user's own FPL squad, rate it, and compute its
predicted points using the latest predictions from inference.py.

Flow:
1. Fetch squad data from the FPL API:
   - entry/{team_id}/                  -> manager info (overall rank, etc.)
   - entry/{team_id}/event/{current_gw}/picks/ -> 15 players (XI vs bench,
     captain/vice-captain), bank, team value
   where current_gw = the last gameweek whose deadline has already passed
   (i.e. the gameweek before the next_gw used by inference.py).
2. Load the latest predictions_gwN.csv (from inference.py) to get each
   squad player's predicted points.
3. Compute predicted points for the starting XI (captain x2), total squad,
   and total value + bank.
4. Compute a temporary squad rating (1-100) against the best-possible XI
   in the whole league (position ceilings, ignoring budget).

Usage:
    python src/squad_analysis.py [--team-id 8089312] [--gw N]
"""

import os
import sys
import re
import argparse
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from inference import _project_root
from utils import (load_bootstrap, detect_next_gw, fetch_squad,
                   load_manual_squad, find_latest_predictions)


def analyze_squad(team_id, current_gw, bootstrap, processed_dir, squad_override=None,
                  predictions=None, verbose=True, preds_df=None):
    """
    Compute the full squad analysis for `current_gw` (the locked squad).

    Returns a dict with: squad, meta, starting, bench, base_starting_total,
    starting_total, squad_total, raw_squad_total, rating, formation_counts,
    preds, team_name, manager_name, overall_rank, bank, value_total.
    """
    # ---- Load predictions ----
    if preds_df is not None:
        preds = preds_df
        pred_gw = None
        preds_path = "<in-memory predictions from run_prediction>"
    elif predictions:
        preds_path = predictions
        m = re.search(r"predictions_gw(\d+)\.csv$", preds_path)
        pred_gw = int(m.group(1)) if m else None
        preds = pd.read_csv(preds_path)
    else:
        preds_path, pred_gw = find_latest_predictions(processed_dir)
        preds = pd.read_csv(preds_path)
    print("Using predictions: " + preds_path + (f" (GW{pred_gw})" if pred_gw else ""))
    pred_by_id = dict(zip(preds["element_id"], preds["predicted_points"]))
    name_by_id = dict(zip(preds["element_id"], preds["name"]))
    price_by_id = dict(zip(preds["element_id"], preds["price_m"]))

    # ---- Fetch squad (shared) ----
    if squad_override:
        print(f"📋 Menggunakan squad manual dari {squad_override} "
              "(bukan fetch API) — pastikan datanya sesuai kondisi terkini.")
        squad, meta = load_manual_squad(squad_override, bootstrap,
                                        pred_by_id, name_by_id, price_by_id,
                                        team_id=team_id)
    else:
        squad, meta = fetch_squad(team_id, current_gw, bootstrap,
                                  pred_by_id, name_by_id, price_by_id)
    bank = meta["bank"]
    value_total = meta["value_total"]
    manager_name = meta["manager_name"]
    team_name = meta["team_name"]
    overall_rank = meta["overall_rank"]

    # ---- Starting XI vs bench ----
    starting = squad[squad["multiplier"] > 0].copy()
    bench = squad[squad["multiplier"] == 0].copy()
    starting = starting.sort_values(
        ["pos_num", "pred"], ascending=[True, False]
    ).reset_index(drop=True)

    # ---- Totals ----
    def predicted_total(df, captain_mult=True):
        total = 0.0
        for _, r in df.iterrows():
            pts = r["pred"]
            if pd.isna(pts):
                continue
            mult = r["multiplier"] if (r["multiplier"] > 0 and captain_mult) else 1
            total += pts * mult
        return total

    base_starting_total = predicted_total(starting, captain_mult=False)
    starting_total = predicted_total(starting, captain_mult=True)
    squad_total = predicted_total(squad, captain_mult=True)
    raw_squad_total = predicted_total(squad, captain_mult=False)

    # ---- Temporary squad rating ----
    pos_numeric = {"GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}
    formation_counts = {p: (starting["position"] == p).sum()
                        for p in ["GKP", "DEF", "MID", "FWD"]}

    ceiling_total = 0.0
    for pos_short, n in formation_counts.items():
        num = pos_numeric[pos_short]
        pos_ceilings = preds[preds["position"] == num]["predicted_points"]
        ceiling_total += pos_ceilings.sort_values(ascending=False).head(n).sum()

    rating = round((base_starting_total / ceiling_total) * 100) if ceiling_total > 0 else 0
    rating = max(0, min(100, rating))

    result = {
        "squad": squad, "meta": meta, "starting": starting, "bench": bench,
        "base_starting_total": base_starting_total,
        "starting_total": starting_total,
        "squad_total": squad_total, "raw_squad_total": raw_squad_total,
        "rating": rating, "formation_counts": formation_counts,
        "preds": preds, "team_name": team_name, "manager_name": manager_name,
        "overall_rank": overall_rank, "bank": bank, "value_total": value_total,
        "current_gw": current_gw,
    }
    return result


def _squad_analysis_print(res, current_gw):
    starting = res["starting"]
    bench = res["bench"]
    formation_counts = res["formation_counts"]
    team_name = res["team_name"]
    manager_name = res["manager_name"]
    overall_rank = res["overall_rank"]
    value_total = res["value_total"]
    bank = res["bank"]

    print("\n" + "=" * 60)
    print(f"TEAM: {team_name}  |  MANAGER: {manager_name.strip()}")
    print(f"Overall rank (GW{current_gw}): {overall_rank}")
    print("=" * 60)

    fmt = f"{formation_counts['GKP']}-{formation_counts['DEF']}-{formation_counts['MID']}-{formation_counts['FWD']}"
    print(f"\n--- STARTING XI (formation {fmt}) ---")
    print(f"  {'POS':<4}{'':2}{'NAME':<22}{'PRED':>7}  {'FLAG':<3}")
    print("  " + "-" * 42)
    for _, r in starting.iterrows():
        tag = "[C]" if r["is_captain"] else ("[VC]" if r["is_vice_captain"] else "")
        pts = r["pred"]
        pts_str = f"{pts:.2f}" if not pd.isna(pts) else "  N/A"
        mult = "(x2)" if r["multiplier"] == 2 else ""
        print(f"  {r['position']:<4}{'':2}{r['name']:<22}{pts_str:>7}  {tag:<3}{mult}")

    print("\n--- BENCH ---")
    print(f"  {'POS':<4}{'':2}{'NAME':<22}{'PRED':>7}")
    print("  " + "-" * 38)
    for _, r in bench.iterrows():
        pts = r["pred"]
        pts_str = f"{pts:.2f}" if not pd.isna(pts) else "  N/A"
        print(f"  {r['position']:<4}{'':2}{r['name']:<22}{pts_str:>7}")

    print("\n--- TOTALS ---")
    print(f"  Predicted pts starting XI (base, captain x1): {res['base_starting_total']:.2f}")
    print(f"  Predicted pts starting XI (captain x2):       {res['starting_total']:.2f}")
    print(f"  Predicted pts IF Bench Boost played:          {res['squad_total']:.2f}")
    print(f"  Predicted pts 15 pemain (raw, tanpa captain): {res['raw_squad_total']:.2f}")
    print(f"  Squad value: {value_total:.1f}m + bank {bank:.1f}m "
          f"= {value_total + bank:.1f}m")

    print("\n" + "=" * 60)
    print(f"RATING SQUAD: {res['rating']}/100")
    print("=" * 60)
    print("Rating ini estimasi kasar dibanding starting XI terbaik se-liga "
          "tanpa batas budget, akan lebih akurat begitu squad optimizer "
          "dengan batasan budget selesai dibuat.")

    print("\n\u26a0\ufe0f  Catatan: jalankan script ini SEBELUM bikin transfer "
          "manual di app FPL minggu ini, karena API cuma bisa baca squad "
          "yang sudah locked (gameweek sebelumnya). Kalau kamu sudah keburu "
          "transfer di app, data di atas belum mencerminkan perubahan "
          "tersebut.")


def main():
    parser = argparse.ArgumentParser(description="Analyze own FPL squad.")
    parser.add_argument("--team-id", type=int, default=8089312,
                        help="FPL team/manager ID (default 8089312).")
    parser.add_argument("--gw", type=int, default=None,
                        help="Override current gameweek (auto if omitted).")
    parser.add_argument("--predictions", default=None,
                        help="Path to a specific predictions CSV (latest if omitted).")
    parser.add_argument("--squad-override", default=None, metavar="PATH",
                        help="Use a manual squad JSON instead of the FPL API.")
    args = parser.parse_args()

    team_id = args.team_id
    processed_dir = os.path.join(_project_root(), "data", "processed")

    # ---- Determine gameweeks ----
    bootstrap = load_bootstrap()
    next_gw = detect_next_gw(bootstrap)
    current_gw = args.gw if args.gw else max(next_gw - 1, 1)
    print(f"Current GW (last deadline passed): GW{current_gw}")

    res = analyze_squad(team_id, current_gw, bootstrap, processed_dir,
                        squad_override=args.squad_override,
                        predictions=args.predictions)
    _squad_analysis_print(res, current_gw)


if __name__ == "__main__":
    main()
