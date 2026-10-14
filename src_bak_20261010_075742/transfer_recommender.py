"""
transfer_recommender.py — Recommend transfers for the upcoming gameweek
(single-GW horizon) using predicted points + squad/fixture constraints.

Approach:
1. Read the current (locked) squad + bank via the shared utils.fetch_squad.
2. Load predictions_gwN.csv (N = next GW) for every league player's
   predicted points.
3. Load bootstrap-static for now_cost and club (team) of every player.
4. Single-swap candidates: for each squad player, every other league player
   of the same position, not already in the squad, affordable within
   (sale_value + bank), and respecting the max-3-per-club rule.
5. Double-swap candidates (if FT>=2 or max_hit>=1): combine the top single
   swaps pairwise under combined budget & club constraints.
6. For each option (0 / 1 / 2 transfers) re-optimise the starting XI from
   the updated 15 (valid formation, highest predicted points) and pick the
   captain as the XI member with the highest predicted points.

NOTE on sale value: the public API does not expose a player's true "selling
price" (FPL pays half of any price rise above the buy price). We approximate
sale value by the player's CURRENT now_cost. This can slightly overestimate
budget for players whose price has risen since you bought them.

Usage:
    python src/transfer_recommender.py --team-id 8089312 --free-transfers 1
    python src/transfer_recommender.py --team-id 8089312 --free-transfers 0 --max-hit 1
"""

import os
import sys
import glob
import re
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from inference import _project_root
from utils import (load_bootstrap, detect_next_gw, fetch_squad,
                   POS_SHORT, POS_NUM)


def find_latest_predictions(processed_dir):
    pattern = os.path.join(processed_dir, "predictions_gw*.csv")
    matches = glob.glob(pattern)
    if not matches:
        print("ERROR: no predictions_gw*.csv found. Run inference.py first.",
              file=sys.stderr)
        sys.exit(1)

    def _gw_of(path):
        m = re.search(r"predictions_gw(\d+)\.csv$", path)
        return int(m.group(1)) if m else -1

    best = max(matches, key=_gw_of)
    return best, _gw_of(best)


# ---------------------------------------------------------------------------
# Starting-XI optimisation
# ---------------------------------------------------------------------------
def optimize_xi(squad_df):
    """
    Pick the best 11 players from a 15-man squad subject to a valid formation:
        1 GK, 3-5 DEF, 2-5 MID, 1-3 FWD, total 11.
    Maximise total predicted points (players with NaN pred are treated as 0).
    Returns (xi_df, captain_id, xi_base_total, xi_captain_total).
    """
    s = squad_df.copy()
    s["_pred"] = s["pred"].fillna(0.0)

    def topn(pos, n):
        grp = s[s["position"] == pos].sort_values("_pred", ascending=False)
        return grp.head(n) if n > 0 else grp.head(0)

    best = None
    best_ids = None
    best_pts = -1.0
    for gk in (1,):
        for d in range(3, 6):
            for m in range(2, 6):
                for f in range(1, 4):
                    if gk + d + m + f != 11:
                        continue
                    g = topn("GKP", gk)
                    de = topn("DEF", d)
                    mi = topn("MID", m)
                    fo = topn("FWD", f)
                    xi = pd.concat([g, de, mi, fo])
                    if len(xi) != 11:
                        continue
                    pts = xi["_pred"].sum()
                    if pts > best_pts:
                        best_pts = pts
                        best = xi
    xi = best.sort_values("_pred", ascending=False).reset_index(drop=True)
    captain_id = int(xi.iloc[0]["element_id"])
    cap_pred = xi.iloc[0]["_pred"]
    base_total = xi["_pred"].sum()
    captain_total = base_total + cap_pred  # captain counts double
    return xi, captain_id, base_total, captain_total


# ---------------------------------------------------------------------------
# Club-count constraint (max 3 per club)
# ---------------------------------------------------------------------------
def club_counts(squad_df):
    """Return dict {club_id: count} for the given squad."""
    return squad_df[squad_df["club"].notna()].groupby("club")["element_id"].count() \
        .to_dict()


def club_ok(squad_df, add_elems, club_map):
    """True if adding element ids to the squad keeps every club <=3."""
    counts = club_counts(squad_df)
    for el in add_elems:
        cl = club_map.get(el)
        if cl is None:
            continue
        counts[cl] = counts.get(cl, 0) + 1
        if counts[cl] > 3:
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description="Recommend transfers for next GW.")
    parser.add_argument("--team-id", type=int, default=8089312,
                        help="FPL team/manager ID.")
    parser.add_argument("--free-transfers", type=int, required=True,
                        help="Number of free transfers available this week.")
    parser.add_argument("--max-hit", type=int, default=0,
                        help="Extra transfers beyond FT you'll take a -4 hit for.")
    args = parser.parse_args()

    team_id = args.team_id
    free_transfers = args.free_transfers
    max_hit = args.max_hit
    processed_dir = os.path.join(_project_root(), "data", "processed")

    # ---- Gameweeks ----
    bootstrap = load_bootstrap()
    next_gw = detect_next_gw(bootstrap)
    current_gw = max(next_gw - 1, 1)

    # ---- Predictions ----
    preds_path, pred_gw = find_latest_predictions(processed_dir)
    print(f"Predictions: {preds_path} (GW{pred_gw})")
    print(f"Analyzing transfers for GW{next_gw} (squad from locked GW{current_gw})")
    print(f"Free transfers: {free_transfers} | max extra hits: {max_hit}")

    preds = pd.read_csv(preds_path)
    pred_by_id = dict(zip(preds["element_id"], preds["predicted_points"]))
    name_by_id = dict(zip(preds["element_id"], preds["name"]))
    price_by_id = dict(zip(preds["element_id"], preds["price_m"]))

    # ---- Squad ----
    squad, meta = fetch_squad(team_id, current_gw, bootstrap,
                              pred_by_id, name_by_id, price_by_id)
    bank = meta["bank"]
    print(f"Squad: {len(squad)} players | bank £{bank:.1f}m")

    # ---- Price urgency warning (live API price-change projections) ----
    # If any squad player is projected to RISE (positive cost_change_event or
    # price_change_projections > 0), we flag them — buying before the rise
    # saves 0.05m buying power. If projected to FALL, selling now avoids loss.
    elem_meta = {e["id"]: e for e in bootstrap["elements"]}
    for _, row in squad.iterrows():
        pid = int(row["element_id"])
        info = elem_meta.get(pid, {})
        rise = info.get("cost_change_event", 0)  # +1 = rise this GW (0.1m units)
        fall = info.get("cost_change_event_fall", 0)  # +1 = fall this GW
        proj = info.get("price_change_projections", 0.0)
        hourly = info.get("price_change_hourly_rate", 0.0)
        # price_change_projections is a list of dicts: extract the first (next GW)
        if isinstance(proj, list) and proj:
            proj = float(proj[0].get("projected_percent", 0.0))
        else:
            proj = float(proj) if proj else 0.0
        hourly = float(hourly) if hourly else 0.0
        if rise > 0:
            print(f"  ⚡ PRICE RISE ALERT: {row['name']} projected to rise +{rise*0.1:.1f}m "
                  f"(hourly rate {hourly:.4f}, proj {proj:.4f}) — buy/hold to capture value")
        elif fall > 0:
            print(f"  📉 PRICE FALL ALERT: {row['name']} projected to fall -{fall*0.1:.1f}m "
                  f"(hourly rate {hourly:.4f}, proj {proj:.4f}) — consider selling now")
        elif proj > 0.5:
            print(f"  📈 Price rising: {row['name']} projection {proj:.4f} "
                  f"(rate {hourly:.4f}) — buy soon to lock in current price")
        elif proj < -0.5:
            print(f"  📉 Price falling: {row['name']} projection {proj:.4f} "
                  f"(rate {hourly:.4f}) — sell before drop")

    # ---- League-level player info (for candidates) ----
    squad_club = {}
    for el, info in elem_meta.items():
        squad_club[el] = info.get("team")

    squad_ids = set(squad["element_id"].tolist())
    # club id for squad players
    squad["club"] = squad["element_id"].map(squad_club)

    # ---- Build candidate list (single swap) ----
    single_swaps = []  # (out_id, in_id, gain)
    # Pre-group league players by position to speed up
    league_unique = preds.drop_duplicates("element_id").copy()
    league_unique["club"] = league_unique["element_id"].map(
        lambda el: elem_meta.get(el, {}).get("team"))
    for pos in ["GKP", "DEF", "MID", "FWD"]:
        pos_num = POS_NUM[pos]
        squad_pos = squad[squad["position"] == pos]
        if squad_pos.empty:
            continue
        pool = league_unique[league_unique["position"] == pos_num].copy()
        pool = pool[~pool["element_id"].isin(squad_ids)]
        for _, out in squad_pos.iterrows():
            out_id = int(out["element_id"])
            out_pred = out["pred"]
            # Accurate FPL sale value (half of a price rise since bought) —
            # provided by the shared fetch_squad via build_sell_prices.
            sale = out.get("sell_price_m")
            sale = sale if pd.notna(sale) else (out["price_m"] if not pd.isna(out["price_m"]) else 0.0)
            budget = sale + bank
            for _, cand in pool.iterrows():
                in_id = int(cand["element_id"])
                cost = cand["price_m"] if not pd.isna(cand["price_m"]) else 0.0
                if cost > budget + 1e-9:
                    continue
                in_pred = cand["predicted_points"]
                gain = in_pred - out_pred
                if gain <= 0:
                    continue
                # club constraint
                if club_ok(squad, [in_id], squad_club):
                    single_swaps.append((out_id, in_id, gain))

    # Dedup & sort by gain desc
    seen = set()
    dedup = []
    for out_id, in_id, gain in single_swaps:
        key = (out_id, in_id)
        if key in seen:
            continue
        seen.add(key)
        dedup.append((out_id, in_id, gain))
    single_swaps = sorted(dedup, key=lambda x: -x[2])

    # ---- Double-swap candidates ----
    double_swaps = []
    allow_double = (free_transfers >= 2) or (max_hit >= 1)
    if allow_double:
        top5 = single_swaps[:5]
        for i in range(len(top5)):
            for j in range(i + 1, len(top5)):
                o1, i1, g1 = top5[i]
                o2, i2, g2 = top5[j]
                if o1 == o2 or i1 == i2:
                    continue
                # combined budget (accurate sale values from shared fetch_squad)
                sale1 = squad.loc[squad["element_id"] == o1, "sell_price_m"].iloc[0]
                sale2 = squad.loc[squad["element_id"] == o2, "sell_price_m"].iloc[0]
                cost1 = (elem_meta.get(i1, {}).get("now_cost", 0)) / 10.0
                cost2 = (elem_meta.get(i2, {}).get("now_cost", 0)) / 10.0
                if cost1 + cost2 > (sale1 + sale2) + bank + 1e-9:
                    continue
                # combined club constraint
                if not club_ok(squad, [i1, i2], squad_club):
                    continue
                double_swaps.append((o1, i1, o2, i2, g1 + g2))
        double_swaps = sorted(double_swaps, key=lambda x: -x[4])

    # ---- Helper: apply a list of (out, in) to a squad copy ----
    def apply_swap(squad_copy, swaps):
        s = squad_copy.copy()
        for out_id, in_id in swaps:
            out_idx = s.index[s["element_id"] == out_id][0]
            in_info = elem_meta.get(in_id, {})
            pos_num = in_info.get("element_type", 0)
            new_row = {
                "element_id": in_id,
                "name": name_by_id.get(in_id, in_info.get("web_name", "?")),
                "position": POS_SHORT.get(pos_num, "???"),
                "pos_num": pos_num,
                "multiplier": 1,           # will be re-optimised anyway
                "is_captain": False,
                "is_vice_captain": False,
                "pred": pred_by_id.get(in_id, np.nan),
                "price_m": price_by_id.get(in_id, in_info.get("now_cost", 0) / 10.0),
                "team_id": in_info.get("team"),
                "club": in_info.get("team"),
            }
            s.loc[out_idx] = new_row
        return s

    # ---- Build options ----
    def hit_cost_for(n_transfers):
        """-4 hit for transfers beyond free transfers, if within max_hit."""
        extra = max(0, n_transfers - free_transfers)
        if extra > max_hit:
            return None  # not allowed (too many hits)
        return extra * 4

    def describe(squad_after, label, transfer_info, n_transfers=0):
        hit_cost = hit_cost_for(n_transfers)
        xi, cid, base, capt = optimize_xi(squad_after)
        predicted = capt - (hit_cost or 0)
        return {
            "label": label,
            "xi": xi,
            "captain_id": cid,
            "base_total": base,
            "captain_total": capt,
            "predicted": predicted,
            "transfer_info": transfer_info,
            "n_transfers": n_transfers,
            "extra_hits": (hit_cost or 0) // 4,
        }

    results = []
    # Option 0
    results.append(describe(squad, "0 transfers (current)",
                            "No transfer", n_transfers=0))

    # Option 1: best single swap
    if single_swaps and hit_cost_for(1) is not None:
        o1, i1, g1 = single_swaps[0]
        new_sq = apply_swap(squad, [(o1, i1)])
        results.append(describe(
            new_sq, f"1 transfer: {name_by_id.get(o1,'?')} -> {name_by_id.get(i1,'?')}",
            f"{name_by_id.get(o1,'?')} -> {name_by_id.get(i1,'?')} (gain +{g1:.2f})",
            n_transfers=1))

    # Option 2: best double swap (if allowed)
    if allow_double and double_swaps and hit_cost_for(2) is not None:
        o1, i1, o2, i2, tot = double_swaps[0]
        new_sq = apply_swap(squad, [(o1, i1), (o2, i2)])
        results.append(describe(
            new_sq,
            f"2 transfers: {name_by_id.get(o1,'?')}->{name_by_id.get(i1,'?')}, "
            f"{name_by_id.get(o2,'?')}->{name_by_id.get(i2,'?')}",
            f"{name_by_id.get(o1,'?')} -> {name_by_id.get(i1,'?')}, "
            f"{name_by_id.get(o2,'?')} -> {name_by_id.get(i2,'?')} (gain +{tot:.2f})",
            n_transfers=2))

    # Pick best by predicted points (net of hit costs)
    best = max(results, key=lambda r: r["predicted"])

    # ---- Output ----
    print("\n" + "=" * 66)
    print(f"TRANSFER RECOMMENDATION — GW{next_gw}")
    print(f"Team: {meta['team_name']} | Overall rank (GW{current_gw}): {meta['overall_rank']}")
    print("=" * 66)

    print("\n--- CATATAN (sale price) ---")
    print("Nilai jual memakai harga jual FPL yang AKURAT per pemain (FPL "
          "membayar setengah dari kenaikan\nharga sejak dibeli), direkonstruksi "
          "dari riwayat transfer + harga GW1 publik. Tersisa\nhanya selisih "
          "karena pergerakan harga antara laporan dibuat dan eksekusi di app.")

    # Show the recommended option detail
    r = best
    print(f"\n>>> REKOMENDASI: {r['label']}")
    if r["transfer_info"]:
        print(f"    Transfer: {r['transfer_info']}")
    fmt = (f"{int((r['xi']['position']=='GKP').sum())}-"
           f"{int((r['xi']['position']=='DEF').sum())}-"
           f"{int((r['xi']['position']=='MID').sum())}-"
           f"{int((r['xi']['position']=='FWD').sum())}")
    print(f"    Predicted pts XI: {r['captain_total']:.2f} (formation {fmt})")
    print(f"    Captain: {r['xi'].loc[r['xi']['element_id']==r['captain_id'],'name'].iloc[0]}")
    print("\n    XI:")
    for _, p in r["xi"].sort_values("pos_num").iterrows():
        tag = "[C]" if int(p["element_id"]) == r["captain_id"] else ""
        print(f"      {p['position']:<4} {p['name']:<22} {p['pred']:>6.2f}  {tag}")

    # Full comparison table
    print("\n" + "=" * 66)
    print("KOMPARASI SEMUA OPSI")
    print("=" * 66)
    print(f"  {'Opsi':<46}{'Pred pts XI':>12}")
    for r in results:
        mark = " <-- best" if r is best else ""
        hit_note = f" (hit -{r['extra_hits']*4})" if r["extra_hits"] else ""
        print(f"  {r['label']:<46}{r['predicted']:>10.2f}{hit_note}{mark}")

    # Free-transfer / hit accounting
    print("\n--- Hit / FT accounting ---")
    print(f"  FT tersedia: {free_transfers} | max extra hits: {max_hit}")
    n_used = best["n_transfers"]
    print(f"  Opsi terpilih memakai: {n_used} transfer")
    if best["extra_hits"] > 0:
        print(f"  → {best['extra_hits']} transfer ekstra, terkena "
              f"-{best['extra_hits']*4} poin (sudah termasuk di pred pts XI).")
    elif n_used > 0:
        print("  → Semua dalam batas free transfer, tanpa -4 hit.")
    else:
        print("  → Tidak ada transfer (tetap squad saat ini).")

    print("\nCatatan: predicted points XI sudah termasuk bonus captain (x2) "
          "dan pengurangan hit (-4 per transfer ekstra).")


if __name__ == "__main__":
    main()
