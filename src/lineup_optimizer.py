#!/usr/bin/env python3
"""
lineup_optimizer.py — STANDALONE lineup optimizer (starting XI + bench +
captain + vice-captain), fully decoupled from the transfer-plan MILP.

Why this exists: the transfer-plan solver only prints a starting XI when the
MILP actually finds a solution. On a timeout / no-feasible (long horizons,
manual big H) the XI output was lost with it. This module re-derives the best
lineup directly from the CURRENT 15-player squad + model forecast, so it always
runs regardless of the MILP's fate.

What it does per requested GW:
  1. Enumerates every valid FPL formation (1 GK, 3-5 DEF, 2-5 MID, 1-3 FWD,
     total 11): 3-4-3, 3-5-2, 4-3-3, 4-4-2, 4-5-1, 5-2-3, 5-3-2, 5-4-1.
  2. Picks the best XI per formation greedily by predicted points (top-k per
     position), keeps the formation with the highest XI total, and records WHY
     it won (vs. the runner-up / vs. the old pinned 3-4-3).
  3. Captain mode 'rank' (Geromball Top-3 chase): skor kapten =
       (W_MEAN*pred + W_CEIL*ceiling) * risk_mult - W_OWN*ownership
     - ownership diambil dari bootstrap selected_by_percent (penalti
       differential dikejar, ownership tinggi dihukum).
     - ceiling = upper CI bila ada, else pred (bobot W_CEIL).
     - risk_mult dihitung langsung dari sigma/CI fc_map bila ada
       (lo/pred, atau 1/(1+SIGMA_K*sigma)); fallback 1.0.
     - mode "max" = argmax pred lama.
  4. Vice-captain = peringkat kedua dari skor yang sama (mode max:
     second-highest predicted points) — auto-sub safety net.

The formation choice / captain logic mirrors the existing conventions
(greedy_xi_from_squad + per-GW captain=argmax in transfer_planner.py) so the
numbers agree across the two code paths.

CLI:
    python3 src/lineup_optimizer.py --team-id 8089312 --gw 4
    python3 src/lineup_optimizer.py --team-id 8089312          # auto GW
"""

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from utils import (POS_SHORT, load_bootstrap, detect_next_gw, fetch_squad,
                   find_forecast)
from bench_order import order_bench

POS_NUM_ORDER = ["GKP", "DEF", "MID", "FWD"]
FORMATIONS = []  # (def, mid, fwd) — filled below

# --- Captain mode 'rank' (Geromball Top-3 chase) -------------------------
CAPTAIN_MODE = "rank"   # "rank" | "max" (argmax pred, gaya lama)
W_MEAN = 0.70           # bobot expected points
W_CEIL = 0.30           # bobot ceiling (upper CI / pred)
W_OWN = 1.50            # penalti ownership per 100% selected_by
SIGMA_K = 0.30          # kekuatan multiplier risk dari sigma


def _enumerate_formations():
    """All valid FPL starting formations: 1 GK, 3-5 DEF, 2-5 MID, 1-3 FWD."""
    for nd in range(3, 6):
        for nm in range(2, 6):
            nf = 11 - 1 - nd - nm
            if 1 <= nf <= 3:
                yield (nd, nm, nf)


FORMATIONS = list(_enumerate_formations())
FORMATION_LABELS = {f"{d}-{m}-{fw}": (d, m, fw) for d, m, fw in FORMATIONS}
POSITION_NUMS = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}


def _pred_of(row, gw_col):
    """Safe predicted-point getter handling Series or dict forecast rows."""
    if row is None:
        return 0.0
    try:
        v = row.get(gw_col) if isinstance(row, dict) else \
            (row[gw_col] if gw_col in row.index else 0)
    except (KeyError, IndexError, TypeError):
        v = 0
    return float(v) if pd.notna(v) else 0.0


def _pos_num_of(row, squad_pos=None, fallback=None):
    """Position number for a player id, from squad_df or forecast row."""
    if squad_pos is not None:
        return int(squad_pos)
    try:
        if isinstance(row, dict):
            return int(row.get("position", fallback))
        return int(row["position"])
    except (KeyError, TypeError, ValueError):
        return fallback


def _row_field(row, key, default=None):
    """Fetch a named field from a forecast row (Series or dict)."""
    if row is None:
        return default
    try:
        if isinstance(row, dict):
            return row.get(key, default)
        return row[key] if key in row.index else default
    except (KeyError, IndexError, TypeError):
        return default


def _to_float(v, default=None):
    try:
        f = float(v)
        return f if np.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _captain_score(eid, fc_map, gw_col, own_by_id=None):
    """
    Skor kapten mode 'rank' (Geromball Top-3 chase):
        (W_MEAN*pred + W_CEIL*ceiling) * risk_mult - W_OWN*ownership

    - ownership: selected_by_percent dari bootstrap (0-100).
    - ceiling: upper CI (gw{N}_hi / upper) bila ada, else pred.
    - risk_mult: dari sigma/CI fc_map bila ada — lo/pred (asimetri ke bawah,
      makin tajam makin dihukum) atau 1/(1+SIGMA_K*sigma); fallback 1.0.
    Mode "max" = pred biasa (argmax lama).
    """
    pred = _pred_of(fc_map.get(eid), gw_col)
    if CAPTAIN_MODE != "rank":
        return pred

    row = fc_map.get(eid)
    own = _to_float((own_by_id or {}).get(eid), 0.0)

    ceil = _to_float(_row_field(row, f"{gw_col}_hi"),
                     _to_float(_row_field(row, "upper")))
    if ceil is None:
        ceil = pred

    sigma = _to_float(_row_field(row, f"{gw_col}_sigma"),
                      _to_float(_row_field(row, "sigma")))
    lo = _to_float(_row_field(row, f"{gw_col}_lo"),
                   _to_float(_row_field(row, "lower")))
    if lo is not None and pred > 0:
        risk_mult = float(np.clip(lo / pred, 0.5, 1.0))
    elif sigma is not None and sigma > 0:
        risk_mult = float(np.clip(1.0 / (1.0 + SIGMA_K * sigma), 0.5, 1.0))
    else:
        risk_mult = 1.0

    return (W_MEAN * pred + W_CEIL * ceil) * risk_mult - W_OWN * own


def _best_xi_for_formation(squad_ids, fc_map, gw_col, squad_pos_by_id,
                           nd, nm, nf):
    """
    Pick the top-k players per position (by predicted pts) for a fixed
    formation, from the 15-man squad. Returns (xi_ids, base_total) or
    (None, None) if the squad can't fill that formation.
    """
    by_pos = {1: [], 2: [], 3: [], 4: []}
    for eid in squad_ids:
        p = _pos_num_of(None, squad_pos_by_id.get(eid))
        if p is None:
            continue
        by_pos[p].append((_pred_of(fc_map.get(eid), gw_col), eid))
    for p in by_pos:
        by_pos[p].sort(reverse=True)

    def pick(n, pos_key):
        return [eid for _, eid in by_pos[pos_key][:n]]

    gk = pick(1, 1)
    dfs = pick(nd, 2)
    mids = pick(nm, 3)
    fws = pick(nf, 4)
    xi = gk + dfs + mids + fws
    if len(xi) != 11:
        return None, None
    total = sum(_pred_of(fc_map.get(eid), gw_col) for eid in xi)
    return xi, total


def optimize_lineup_for_gw(squad_ids, fc_map, gw_col, squad_pos_by_id=None,
                           squad_name_by_id=None, squad_price_by_id=None,
                           own_by_id=None, include_rankings=True,
                           xm_by_id=None):
    """
    Best starting XI + bench + captain + vice-captain for a single GW from the
    CURRENT squad (no transfers/MILP involved).

    Args:
        squad_ids: list of the 15 squad element ids.
        fc_map: dict {element_id: forecast row} — row holds gw'...' point
                columns and (fallback) 'position'.
        gw_col: forecast column for the target GW, e.g. "gw4".
        squad_pos_by_id: dict {element_id: position number} (optional; falls
                back to fc_map['position']).
        squad_name_by_id / squad_price_by_id: display helpers (optional; fall
                back to fc_map 'name' / 'value'/10).
        own_by_id: dict {element_id: selected_by_percent} dari bootstrap
                (untuk penalti ownership mode 'rank'; opsional).
        xm_by_id: dict {element_id: expected minutes} (optional). Drives the
                BENCH ORDER via p_play = xM/90; without it the bench falls
                back to ordering by predicted points.
        include_rankings: include per-formation totals in the result.

    Returns dict: {gw, formation, xi_ids, bench_ids, base_total, capt_total,
                   captain, captain_id, captain_pts, vice_captain,
                   vice_captain_id, vice_captain_pts, reason,
                   all_formations, xi_list, bench_list, pinned343}
    """
    gp = squad_pos_by_id or {}
    nmap = squad_name_by_id or {}
    pmap = squad_price_by_id or {}

    def disp(eid, key, fc_fallback):
        if eid in nmap:
            return nmap[eid]
        row = fc_map.get(eid) or {}
        if isinstance(row, dict):
            return row.get(key, "?")
        return row[key] if key in row.index else "?"

    def price(eid):
        if eid in pmap:
            return pmap[eid]
        row = fc_map.get(eid)
        if row is None:
            return 0.0
        try:
            v = row["value"] if isinstance(row, dict) else row["value"]
        except (KeyError, TypeError):
            return 0.0
        return float(v) / 10.0 if pd.notna(v) else 0.0

    candidates = []
    for nd, nm, nf in FORMATIONS:
        xi_ids, total = _best_xi_for_formation(squad_ids, fc_map, gw_col,
                                               gp, nd, nm, nf)
        if xi_ids is None:
            continue
        cap_pts = max(_pred_of(fc_map.get(e), gw_col) for e in xi_ids)
        candidates.append({
            "formation": f"{nd}-{nm}-{nf}",
            "def": nd, "mid": nm, "fwd": nf,
            "xi_ids": xi_ids, "base_total": total,
            "capt_total": total + cap_pts,
        })

    if not candidates:
        return {"gw": gw_col, "formation": None, "reason":
                "Squad tidak mampu mengisi formasi valid FPL manapun.", }

    # Pick formation by highest XI base total (mirrors greedy_xi_from_squad);
    # stable tie-break = first enumerated (i.e. most attacking on equal total).
    candidates.sort(key=lambda c: (-c["base_total"],
                                   FORMATIONS.index((c["def"], c["mid"],
                                                     c["fwd"]))))
    best = candidates[0]
    xi_ids = best["xi_ids"]
    bench_ids = [e for e in squad_ids if e not in set(xi_ids)]

    # Mode 'rank': kapten = skor tertinggi (bobot mean/ceiling/risk − ownership);
    # mode 'max': argmax pred (gaya lama). VC = peringkat kedua skor yang sama.
    ranked_xi = sorted(
        xi_ids,
        key=lambda e: _captain_score(e, fc_map, gw_col, own_by_id),
        reverse=True)
    captain_id = ranked_xi[0]
    vc_id = ranked_xi[1] if len(ranked_xi) > 1 else None

    def _row(eid, is_captain, is_vc):
        # p_play drives the bench order (see bench_order.py). Derived from the
        # same ownership/xM table the captain logic uses when available.
        _xm = None
        if xm_by_id:
            _xm = xm_by_id.get(eid)
        return {
            "id": eid,
            "name": disp(eid, "name", "?"),
            "pos": POS_SHORT.get(gp.get(eid, _pos_num_of(fc_map.get(eid))),
                                 "???"),
            "pred": _pred_of(fc_map.get(eid), gw_col),
            "cost": price(eid),
            "p_play": (float(_xm) / 90.0) if _xm is not None else None,
            "captain": is_captain,
            "vice_captain": is_vc,
        }

    xi_list = sorted(
        [_row(e, e == captain_id, e == vc_id) for e in xi_ids],
        key=lambda r: (POS_NUM_ORDER.index(r["pos"]), -r["pred"]))
    # Bench order is a GAME RULE: the bench GK is the fixed "Sub GK", then
    # outfield subs come on in the order listed. Sorting by position (the old
    # behaviour) put a defender who never plays ahead of a forward who does.
    bench_list = order_bench([_row(e, False, False) for e in bench_ids])

    # Reason string: how the winner beat its closest rival (or equal total).
    runner = candidates[1] if len(candidates) > 1 else None
    reason = _build_reason(best, runner, fc_map, gw_col, disp)

    # Comparison vs old pinned 1-3-4-3 (requested in the demo).
    pinned = next((c for c in candidates
                   if (c["def"], c["mid"], c["fwd"]) == (3, 4, 3)), None)

    out = {
        "gw": gw_col,
        "formation": best["formation"],
        "def": best["def"], "mid": best["mid"], "fwd": best["fwd"],
        "xi_ids": xi_ids,
        "bench_ids": bench_ids,
        "xi_list": xi_list,
        "bench_list": bench_list,
        "base_total": float(best["base_total"]),
        "capt_total": float(best["capt_total"]),
        "captain": disp(captain_id, "name", "?"),
        "captain_id": captain_id,
        "captain_pts": _pred_of(fc_map.get(captain_id), gw_col),
        "vice_captain": disp(vc_id, "name", "?") if vc_id else None,
        "vice_captain_id": vc_id,
        "vice_captain_pts": _pred_of(fc_map.get(vc_id), gw_col) if vc_id
                            else None,
        "reason": reason,
        "pinned343": {
            "formation": "3-4-3",
            "base_total": float(pinned["base_total"]) if pinned else None,
            "capt_total": float(pinned["capt_total"]) if pinned else None,
            "xi_ids": pinned["xi_ids"] if pinned else None,
        } if include_rankings else None,
        "all_formations": candidates if include_rankings else None,
    }
    return out


def _build_reason(best, runner, fc_map, gw_col, disp):
    if runner is None:
        return (f"Hanya formasi valid dari squad ini: {best['formation']} "
                f"(XI {best['base_total']:.2f}, captain x2 "
                f"{best['capt_total']:.2f}).")

    delta = best["base_total"] - runner["base_total"]
    gained = [e for e in best["xi_ids"] if e not in set(runner["xi_ids"])]
    lost = [e for e in runner["xi_ids"] if e not in set(best["xi_ids"])]

    if abs(delta) < 1e-9:
        return (f"{best['formation']} dipilih karena XI-nya unggul imbang "
                f"({best['base_total']:.2f}) dengan {runner['formation']} "
                f"dan diprioritaskan (susunan paling seimbang).")

    gained.sort(key=lambda e: _pred_of(fc_map.get(e), gw_col), reverse=True)
    lost.sort(key=lambda e: _pred_of(fc_map.get(e), gw_col), reverse=True)
    g_str = " & ".join(f"{disp(e, 'name', '?')} "
                       f"({_pred_of(fc_map.get(e), gw_col):.2f})"
                       for e in gained[:3])
    l_str = " & ".join(f"{disp(e, 'name', '?')}"
                       for e in lost[:2])
    if gained and lost:
        return (f"{best['formation']} dipilih karena unggul +{delta:.2f} pts "
                f"dibanding {runner['formation']}: memungkinkan "
                f"{g_str} ikut main menggantikan {l_str}.")
    return (f"{best['formation']} dipilih karena unggul +{delta:.2f} pts "
            f"dibanding {runner['formation']} (XI sama, susunan lebih baik).")


def print_lineup(plan, title_fmt="STANDALONE LINEUP"):
    """Render a plan dict in the same table style as the transfer planner."""
    if not plan or not plan.get("formation"):
        print(f"\n  {plan.get('gw', '?')}: {plan.get('reason', 'tidak ada XI')}")
        return

    print(f"\n=== {title_fmt} — {plan['gw']} ===")
    print(f"Formasi optimal: {plan['formation']} — XI "
          f"{plan['base_total']:.2f} → captain x2 {plan['capt_total']:.2f}")
    if plan.get("pinned343", {}).get("base_total") is not None:
        p = plan["pinned343"]
        print(f"  (1-3-4-3 terpaku lama: XI {p['base_total']:.2f} → "
              f"{p['capt_total']:.2f})")

    def _table(title, rows):
        print(f"\n  {title}")
        print(f"  {'POS':<5}{'NAME':<22}{'PRED':>7}  {'COST':>5}  {'FLAG':<3}")
        print("  " + "-" * 48)
        for r in rows:
            pts_str = f"{r['pred']:.2f}" if pd.notna(r["pred"]) else "  N/A"
            flag = "[C]" if r["captain"] else ("[VC]" if r["vice_captain"]
                                               else "")
            print(f"  {r['pos']:<5}{r['name']:<22}{pts_str:>7}  "
                  f"{r['cost']:>5.1f}  {flag:<3}")

    _table(f"STARTING XI ({plan['formation']})", plan["xi_list"])
    _table("BENCH (4)", plan["bench_list"])

    print(f"\n  Captain: {plan['captain']} ({plan['captain_pts']:.2f}) [C]")
    if plan.get("vice_captain"):
        print(f"  Vice-captain: {plan['vice_captain']} "
              f"({plan['vice_captain_pts']:.2f}) [VC] — pengaman otomatis "
              "bila captain tidak main (x2 dialihkan ke VC).")
    print(f"\n  Mengapa {plan['formation']}: {plan['reason']}")

    if plan.get("all_formations"):
        print("\n  Semua formasi (XI base):")
        rows = sorted(plan["all_formations"],
                      key=lambda c: (-c["base_total"], c["formation"]))
        top = rows[0]["base_total"]
        for c in rows:
            mk = " ← dipilih" if c["base_total"] == top else ""
            ct = f"{c['capt_total']:.2f}"
            print(f"    {c['formation']:<7} {c['base_total']:8.2f} → capt {ct}{mk}")
    return plan


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Standalone lineup optimizer "
                                 "(no MILP needed).")
    ap.add_argument("--team-id", type=int, default=8089312)
    ap.add_argument("--gw", type=int, default=None,
                    help="GW to build the lineup for (default: auto next_gw).")
    ap.add_argument("--squad-override", default=None, metavar="PATH",
                    help="Manual squad JSON instead of the FPL API.")
    args = ap.parse_args()

    bootstrap = load_bootstrap()
    next_gw = args.gw if args.gw else detect_next_gw(bootstrap)
    current_gw = max(next_gw - 1, 1)
    gw_col = f"gw{next_gw}"
    print(f"Current GW: {current_gw} | Lineup for GW{next_gw} "
          f"(col {gw_col})")

    processed = os.path.join(ROOT, "data", "processed")
    forecast, fc_path = find_forecast(processed, next_gw, 1)
    print(f"Forecast: {fc_path}")

    pred_by_id = dict(zip(forecast["element_id"],
                          forecast[gw_col]))
    name_by_id = dict(zip(forecast["element_id"], forecast["name"]))
    price_by_id = dict(zip(forecast["element_id"], forecast["value"] / 10.0))

    if args.squad_override:
        from utils import load_manual_squad
        squad, meta = load_manual_squad(args.squad_override, bootstrap,
                                        pred_by_id, name_by_id, price_by_id,
                                        team_id=args.team_id)
    else:
        squad, meta = fetch_squad(args.team_id, current_gw, bootstrap,
                                  pred_by_id, name_by_id, price_by_id)

    squad_ids = list(squad["element_id"])
    pos_by_id = dict(zip(squad["element_id"], squad["pos_num"]))
    name_by_id_sq = dict(zip(squad["element_id"], squad["name"]))
    price_by_id_sq = dict(zip(squad["element_id"], squad["price_m"]))

    fc_map = {r["element_id"]: r for _, r in forecast.iterrows()}
    own_by_id = {int(e["id"]): _to_float(e.get("selected_by_percent"), 0.0)
                 for e in bootstrap.get("elements", [])}
    # Same xM table the transfer planner uses, so the standalone CLI orders the
    # bench by P(plays) instead of silently falling back to predicted points.
    from transfer_planner import build_guardrail_dicts
    xm_by_id, _status, _own = build_guardrail_dicts(bootstrap)
    print(f"Squad: {len(squad_ids)} pemain | manager {meta['manager_name']}")

    plan = optimize_lineup_for_gw(squad_ids, fc_map, gw_col,
                                  squad_pos_by_id=pos_by_id,
                                  squad_name_by_id=name_by_id_sq,
                                  squad_price_by_id=price_by_id_sq,
                                  own_by_id=own_by_id,
                                  xm_by_id=xm_by_id)
    print_lineup(plan, title_fmt="LINEUP OPTIMIZER (STANDALONE)")


if __name__ == "__main__":
    main()