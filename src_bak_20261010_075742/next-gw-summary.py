#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
next-gw-summary.py — Quick 1-liner summary for the upcoming GW.

Shows: next GW, deadline, top 5 picks, squad rating, price alerts, transfer plan.

Usage:
    python3 src/next-gw-summary.py [--team-id ID] [--free-transfers N]

Fast: reads existing processed files, no model inference.
"""

import os
import sys
import argparse
import json
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from inference import FPL_API, fetch_json
from utils import load_bootstrap, detect_next_gw


def _detect_ft_from_api(team_id: int = 8089312) -> int:
    """Auto-detect FT from entry history + chips (same logic as weekly_report)."""
    import urllib.request
    try:
        with urllib.request.urlopen(
            f"https://fantasy.premierleague.com/api/entry/{team_id}/history/",
            timeout=15,
        ) as r:
            hist = json.load(r)
        cur = sorted(hist.get("current", []), key=lambda g: g["event"])
        if not cur:
            return 1
        chips = {int(c.get("event", -1)): c.get("name", "")
                 for c in hist.get("chips", [])}
        avail = 1
        for gw in cur:
            used = int(gw.get("event_transfers", 0) or 0)
            chip = chips.get(int(gw["event"]), "")
            if chip == "wildcard":
                avail = 1
            elif chip == "freehit":
                pass
            else:
                avail = min(5, max(0, avail - used) + 1)
        return int(avail)
    except Exception:
        return 1


def main():
    parser = argparse.ArgumentParser(description="Quick next-GW summary.")
    parser.add_argument("--team-id", type=int, default=8089312)
    parser.add_argument("--free-transfers", type=int, default=None, metavar="N",
                        help="Free transfers (default: auto-detect from API)")
    args = parser.parse_args()

    if args.free_transfers is None:
        args.free_transfers = _detect_ft_from_api(args.team_id)

    bootstrap = load_bootstrap()
    next_gw = detect_next_gw(bootstrap)

    # Deadline
    events = bootstrap.get("events", [])
    deadline = None
    for e in events:
        if e.get("id") == next_gw:
            deadline = e.get("deadline_time", "unknown")
            break

    print("=" * 60)
    print(f"NEXT GW SUMMARY — GW{next_gw}")
    print("=" * 60)
    print(f"Deadline: {deadline}")
    print(f"Team ID: {args.team_id} | FT: {args.free_transfers}")
    print()

    processed = os.path.join(os.path.dirname(__file__), "..", "data", "processed")

    # Top 5 picks from forecast
    import glob
    fcs = glob.glob(os.path.join(processed, f"forecast_gw{next_gw}_to_gw*.csv"))
    if fcs:
        fc = pd.read_csv(fcs[0])
        gw_col = f"gw{next_gw}"
        if gw_col in fc.columns:
            top5 = fc.nlargest(5, gw_col)[["name", "team", "position", gw_col]]
            print(f"--- TOP 5 PICKS GW{next_gw} ---")
            for i, (_, r) in enumerate(top5.iterrows(), 1):
                pos = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}.get(r["position"], "?")
                print(f"  {i}. {r['name']:<22} ({r['team']}, {pos}) — {r[gw_col]:.2f} pts")
            print()

    # Price alerts from bootstrap
    elem_meta = {e["id"]: e for e in bootstrap["elements"]}
    print("--- PRICE ALERTS ---")
    alerts = []
    for e in bootstrap["elements"]:
        rise = e.get("cost_change_event", 0)
        fall = e.get("cost_change_event_fall", 0)
        if rise > 0:
            alerts.append(f"  ⚡ {e['web_name']:<20} rise +{rise*0.1:.1f}m "
                         f"(net {e.get('transfers_in_event',0)-e.get('transfers_out_event',0):+,})")
        elif fall > 0:
            alerts.append(f"  📉 {e['web_name']:<20} fall -{fall*0.1:.1f}m "
                         f"(net {e.get('transfers_in_event',0)-e.get('transfers_out_event',0):+,})")
    # Top 5 by net transfers
    if alerts:
        for a in alerts[:10]:
            print(a)
    else:
        print("  (no price changes this GW)")
    print()

    # Transfer plan from existing file
    tp_files = glob.glob(os.path.join(processed, f"transfer_plan_gw{next_gw}_*.csv"))
    if tp_files:
        print(f"--- TRANSFER PLAN (from {os.path.basename(tp_files[0])}) ---")
        tp = pd.read_csv(tp_files[0])
        print(tp.head(10).to_string(index=False))
    else:
        print(f"--- TRANSFER PLAN ---")
        print(f"  Run: python3 src/transfer_planner.py --team-id {args.team_id} "
              f"--free-transfers {args.free_transfers} --horizon 4")

    print()
    print("=" * 60)


if __name__ == "__main__":
    main()
