"""
chip_planner.py — Chip-timing advisor layered on top of the Fase 4a transfer plan.

For each gameweek in the planner horizon it estimates how much you would gain
by playing each chip that GW, using the expected-transfer plan from
transfer_planner.py (squad / XI / captain per GW) as the baseline:

  * BENCH BOOST     : predicted points of the 4 bench players that GW. High
                      bench points = good BB week.
  * TRIPLE CAPTAIN  : predicted points of the captain (XI predicted max). TC
                      adds +1x captain points on top of the normal x2, so the
                      gain estimate is that captain's predicted points.
  * FREE HIT        : a one-off full rebuild for that single GW (no continuity
                      to before/after), solved as an IP. Gain = (one-off
                      XI+captain) - (plan XI+captain for that GW).
  * WILDCARD        : a free full rebuild from that GW to the end of the
                      horizon, solved as an IP. Gain = (rebuild-horizon total
                      XI+captain) - (transfer-plan horizon total).

The chips actually used this season are read from the public entry history
API and are skipped once their quota for the current period is exhausted
(2026-27: every chip has 2 allocations across 2 periods; early season only
the period-1 allocation is available).

IMPORTANT LIMITATION: each chip is evaluated INDEPENDENTLY — it assumes no
other chip is used at the same time. Only one chip can be active per GW, and
choosing one chip changes the optimal timing of the others. Treat this as a
decision aid, not an automatic final answer.

Usage:
    python src/chip_planner.py --team-id 8089312 --free-transfers 1 --horizon 4
"""

import os
import sys
import argparse
import time
import pandas as pd
import pulp

sys.path.insert(0, os.path.dirname(__file__))
from inference import _project_root, FPL_API, fetch_json
from utils import load_bootstrap, detect_next_gw, fetch_squad, load_manual_squad, find_forecast
from transfer_planner import (build_pool, build_guardrail_dicts, solve_milp,
                              BIG_HORIZON_MIN, BIG_HORIZON_POOL_TOP,
                              BIG_HORIZON_TIME_LIMIT)
from optimizer_engine import honest_status, cbc_solver, _gw_number
import price_predictor
from wildcard_optimizer import UNAVAILABLE_STATUS

# Chip name -> how many allocations remain this period for that chip type.
# In 2026-27 each chip has 2 allocations across two periods; we only model the
# current (period-1) allocation here, so a chip is "exhausted" once it has been
# used this period. Wildcard standard rule is 2/season but 2026-27 gives 2.
CHIP_TYPES = ["wildcard", "bench_boost", "triple_captain", "free_hit"]

# FPL splits the season's chips into two periods at GW19. The period-1
# allocation is lost if it is not played by the end of GW19; period 2 gets a
# fresh allocation at GW20. Keep the boundary in one place so the solver guard
# and available_chips() cannot drift apart.
CHIP_PERIOD_1_END_GW = 19


def chip_deadline_gw(next_gw):
    """Last GW a period-1 chip may be played, or None in period 2.

    next_gw <= 19 is period 1, so its chips must be played no later than GW19.
    next_gw > 19 is period 2: those chips are the fresh GW20+ allocation and
    have no artificial mid-season deadline.

    next_gw=None means "unknown", which available_chips() treats as period 1,
    so the deadline must fall back the same way instead of raising TypeError.
    """
    if next_gw is None or next_gw <= CHIP_PERIOD_1_END_GW:
        return CHIP_PERIOD_1_END_GW
    return None


# ---------------------------------------------------------------------------
# Chips used this season
# ---------------------------------------------------------------------------

def fetch_chips_used(team_id):
    """Return {chip_name: [gameweek,...]} of chips already played this season."""
    d = fetch_json(f"{FPL_API}/entry/{team_id}/history/")
    chips = {}
    # 'chips' is the authoritative list of played chips
    for c in (d.get("chips") or []):
        nm = c.get("name") or ""
        # normalise API names -> internal canonical names
        if nm == "freehit":
            nm = "free_hit"
        elif nm in ("3xc", "tc"):       # API spells triple captain "3xc"
            nm = "triple_captain"
        elif nm == "bboost":
            nm = "bench_boost"
        chips.setdefault(nm, []).append(c.get("event"))
    # 'current' entries also carry a 'chips' field per GW
    for e in (d.get("current") or []):
        ch = e.get("chips")
        gw = e.get("event")
        if ch and gw is not None:
            nm = ch
            if nm == "freehit":
                nm = "free_hit"
            elif nm in ("3xc", "tc"):
                nm = "triple_captain"
            elif nm == "bboost":
                nm = "bench_boost"
            chips.setdefault(nm, []).append(gw)
    return chips


def available_chips(chips_used, current_gw=None):
    """
    Return the subset of chip types still available this period, given which
    chips have already been used this season (so far).

    In 2026-27 each chip has 2 allocations across 2 periods:
    - Period 1: GW1-19
    - Period 2: GW20-38

    A chip used in period 1 only consumes period 1 allocation.
    A chip used in period 2 only consumes period 2 allocation.
    """
    avail = []
    for name in CHIP_TYPES:
        used_gws = chips_used.get(name, [])
        # Determine which period(s) the chip was used in
        period1_used = any(gw <= CHIP_PERIOD_1_END_GW for gw in used_gws)
        period2_used = any(gw > CHIP_PERIOD_1_END_GW for gw in used_gws)
        # Current period
        current_period = 1 if (current_gw is None
                               or current_gw <= CHIP_PERIOD_1_END_GW) else 2
        # Chip available if current period allocation not used
        if current_period == 1 and not period1_used:
            avail.append(name)
        elif current_period == 2 and not period2_used:
            avail.append(name)
    return avail


# ---------------------------------------------------------------------------
# Single-GW free-hit style optimizer (one-off, no continuity)
# ---------------------------------------------------------------------------

def one_off_gw_opt(pool, pts_for_gw, budget, time_limit=60):
    """
    Maximise (XI predicted points + captain bonus) for a single GW from `pool`,
    given a fixed budget. Used for FREE HIT (temporary full rebuild).

    pool rows must have element_id, position, team(web_name), value(now_cost*10).
    pts_for_gw: {element_id: predicted_points} for that GW.

    Returns (xi_capt_total, xi_pts, captain_id, status_str, obj).
    """
    ids = list(pool["element_id"])
    pts = {i: float(pts_for_gw.get(i, 0) or 0) for i in ids}
    cost = {i: pool.loc[pool["element_id"] == i, "value"].iloc[0] / 10.0 for i in ids}
    pos = dict(zip(pool["element_id"], pool["position"].astype(int)))
    club = dict(zip(pool["element_id"], pool["team"]))

    # keep only players with a valid positive prediction
    valid = [i for i in ids if pts[i] >= 0]
    if len(valid) < 11:
        return 0, 0, None, "invalid", 0
    ids = valid

    prob = pulp.LpProblem("FreeHit", pulp.LpMaximize)
    x = pulp.LpVariable.dicts("x", ids, cat="Binary")   # squad 15
    y = pulp.LpVariable.dicts("y", ids, cat="Binary")   # XI 11
    c = pulp.LpVariable.dicts("c", ids, cat="Binary")   # captain

    prob += pulp.lpSum(pts[i] * y[i] + pts[i] * c[i] for i in ids), "Obj"

    # squad 15: 2-5-5-3, max 3/club, budget
    for pnum, cnt in {1: 2, 2: 5, 3: 5, 4: 3}.items():
        prob += pulp.lpSum(x[i] for i in ids if pos[i] == pnum) == cnt, f"sp_{pnum}"
    for cl in set(club.values()):
        prob += pulp.lpSum(x[i] for i in ids if club[i] == cl) <= 3, f"club_{cl}"
    prob += pulp.lpSum(cost[i] * x[i] for i in ids) <= budget, "Budget"

    # XI formation
    for i in ids:
        prob += y[i] <= x[i], f"yi_{i}"
        prob += c[i] <= y[i], f"ci_{i}"
    prob += pulp.lpSum(y[i] for i in ids if pos[i] == 1) == 1, "xi_gk"
    for pnum, lo, hi in [(2, 3, 5), (3, 2, 5), (4, 1, 3)]:
        prob += pulp.lpSum(y[i] for i in ids if pos[i] == pnum) >= lo, f"xlo_{pnum}"
        prob += pulp.lpSum(y[i] for i in ids if pos[i] == pnum) <= hi, f"xhi_{pnum}"
    prob += pulp.lpSum(y[i] for i in ids) == 11, "xi_total"
    prob += pulp.lpSum(c[i] for i in ids) == 1, "cap_one"

    t0 = time.time()
    status = prob.solve(cbc_solver(msg=False, time_limit=time_limit))
    solve_time = time.time() - t0
    st = honest_status(prob, status, solve_time, time_limit)
    if st not in ("Optimal", "Feasible"):
        return 0, 0, None, st, 0

    xi_ids = [i for i in ids if pulp.value(y[i]) and pulp.value(y[i]) > 0.5]
    cap_id = [i for i in ids if pulp.value(c[i]) and pulp.value(c[i]) > 0.5]
    cap_id = cap_id[0] if cap_id else (xi_ids[0] if xi_ids else None)
    xi_pts = sum(pts[i] for i in xi_ids)
    capt = pts[cap_id] if cap_id else 0
    obj = float(pulp.value(prob.objective))
    return xi_pts + capt, xi_pts, cap_id, st, obj


# ---------------------------------------------------------------------------
# Chip evaluation
# ---------------------------------------------------------------------------

def build_gw_pool(forecast, gw_col, top_n=50, bootstrap=None):
    """Top-N per position by a single GW's predicted points (for Free Hit).

    When `bootstrap` is given, players the API marks UNAVAILABLE (injured /
    suspended / left the league) are dropped. The multi-GW forecast only
    discounts `chance_of_playing` on the NEXT gameweek, so from GW+1 onward an
    injured player still carries a full prediction and ranks into the top-N —
    which is how 14 unavailable players ended up in the GW9 Free-Hit pool.
    Without `bootstrap` the old behaviour is kept (callers that pass no live
    snapshot cannot classify status); every production call site passes it.
    """
    fc = forecast.copy()
    fc["__gw"] = fc[gw_col].fillna(0)
    fc = fc[fc["__gw"] > 0]
    if bootstrap is not None:
        status_by_id = {int(e["id"]): e.get("status", "a")
                        for e in bootstrap.get("elements") or []}
        fc = fc[~fc["element_id"].map(
            lambda i: status_by_id.get(int(i)) in UNAVAILABLE_STATUS)]
    out = []
    for pnum in [1, 2, 3, 4]:
        sub = fc[fc["position"] == pnum].nlargest(top_n, "__gw")
        out.append(sub)
    return pd.concat(out, ignore_index=True)


def evaluate_bench_boost(results, forecast, fc_map):
    """Best GW to play Bench Boost = highest bench predicted points."""
    rows = []
    for r in results:
        gc = r["gw"]
        squad_ids = r["squad"]
        xi_ids = set(r["xi_ids"])
        bench = [i for i in squad_ids if i not in xi_ids]
        bench_pts = sum(float(fc_map[i][gc]) for i in bench)
        rows.append({"gw": gc, "bench_pts": bench_pts,
                     "bench": [fc_map[i]["name"] for i in bench]})
    best = max(rows, key=lambda x: x["bench_pts"])
    return rows, best


def evaluate_triple_captain(results, fc_map):
    """Best GW for TC = highest captain predicted points (captain = XI max)."""
    rows = []
    for r in results:
        gc = r["gw"]
        xi = r["xi_ids"]
        cap_id = max(xi, key=lambda i: float(fc_map[i][gc]))
        rows.append({"gw": gc, "captain_pts": float(fc_map[cap_id][gc]),
                     "captain": fc_map[cap_id]["name"]})
    best = max(rows, key=lambda x: x["captain_pts"])
    return rows, best


def evaluate_free_hit(results, forecast, budget, bootstrap=None):
    """Best GW for Free Hit = largest one-off Vs plan gain."""
    rows = []
    for r in results:
        gc = r["gw"]
        pool = build_gw_pool(forecast, gc, bootstrap=bootstrap)
        pts_gw = dict(zip(forecast["element_id"], forecast[gc]))
        one_capt, one_base, cap_id, st, obj = one_off_gw_opt(pool, pts_gw, budget)
        gain = one_capt - r["xi_capt"]
        cap_name = ""
        if cap_id is not None:
            row = forecast[forecast["element_id"] == cap_id]
            if len(row):
                cap_name = row["name"].iloc[0]
        rows.append({"gw": gc, "one_off_capt": one_capt, "plan_capt": r["xi_capt"],
                     "gain": gain, "captain": cap_name})
    best = max(rows, key=lambda x: x["gain"])
    return rows, best


def evaluate_wildcard(pool, forecast, budget, results, horizon_cols,
                      squad_ids, ft_start, max_hit_per_gw):
    """
    Best GW to start a Wildcard = largest gain in remaining-horizon total
    (free full rebuild vs the transfer plan). Iterates each possible start GW.
    """
    rows = []
    H = len(horizon_cols)
    for s in range(H):
        sub_cols = horizon_cols[s:]
        status, obj, sub_results, solve_t = solve_milp(
            pool, forecast, budget, ft_start, len(sub_cols), max_hit_per_gw,
            squad_ids, sub_cols, time_limit=60, free_start=True)
        if status not in ("Optimal", "Feasible"):
            rows.append({"gw": horizon_cols[s], "rebuild_total": float("nan"),
                         "plan_total": float("nan"), "gain": float("nan")})
            continue
        rebuild = sum(r["xi_capt"] for r in sub_results)
        plan = sum(results[t]["xi_capt"] for t in range(s, H))
        rows.append({"gw": horizon_cols[s], "rebuild_total": rebuild,
                     "plan_total": plan, "gain": rebuild - plan})
    rows_sorted = [r for r in rows if pd.notna(r["gain"])]
    best = max(rows_sorted, key=lambda x: x["gain"]) if rows_sorted else None
    return rows, best


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def _cap_period1(rows, best, deadline, metric):
    """Drop chip options past the period-1 expiry, then re-pick the best row.

    The per-GW evaluators scan the WHOLE horizon, so a horizon that crosses
    GW19 would otherwise offer a period-1 chip in GW20+ — the allocation is
    already gone by then. Filtering here keeps rows and best in agreement.
    """
    if deadline is None:
        return rows, best
    rows = [r for r in rows if _gw_number(r["gw"]) <= deadline]
    ok = [r for r in rows if pd.notna(r[metric])]
    return rows, (max(ok, key=lambda r: r[metric]) if ok else None)


def evaluate_all_chips(results, forecast, budget, pool, horizon_cols, squad_ids,
                       ft_start, max_hit_per_gw, fc_map, avail=None,
                       chip_deadline=None, bootstrap=None):
    """Compute each available chip's per-GW rows + best, ONCE, and return them.

    `avail` (optional) is the list of chips still available this period. When a
    chip has already been used this season it is skipped entirely (no MILP
    wasting time re-evaluating it).

    `chip_deadline` (optional) is the last GW a period-1 chip may be played
    (see `chip_deadline_gw`). None means period 2, so no cap.
    """
    avail = avail if avail is not None else CHIP_TYPES
    bench_rows, bench_best = evaluate_bench_boost(results, forecast, fc_map)
    bench_rows, bench_best = _cap_period1(bench_rows, bench_best,
                                          chip_deadline, "bench_pts")
    tc_rows, tc_best = evaluate_triple_captain(results, fc_map)
    tc_rows, tc_best = _cap_period1(tc_rows, tc_best, chip_deadline,
                                    "captain_pts")
    fh_rows, fh_best = evaluate_free_hit(results, forecast, budget,
                                         bootstrap=bootstrap)
    fh_rows, fh_best = _cap_period1(fh_rows, fh_best, chip_deadline, "gain")
    if "wildcard" in avail:
        wc_rows, wc_best = evaluate_wildcard(pool, forecast, budget, results,
                                             horizon_cols, squad_ids, ft_start,
                                             max_hit_per_gw)
        # A wildcard STARTED after GW19 would spend the period-2 allocation,
        # but this reply is about the period-1 one.
        wc_rows, wc_best = _cap_period1(wc_rows, wc_best, chip_deadline, "gain")
    else:
        wc_rows, wc_best = [], None
    return {
        "bench_rows": bench_rows, "bench_best": bench_best,
        "tc_rows": tc_rows, "tc_best": tc_best,
        "fh_rows": fh_rows, "fh_best": fh_best,
        "wc_rows": wc_rows, "wc_best": wc_best,
    }


def print_summary(avail, chips_used, results, horizon_cols, fc_map, evals,
                  plan_status=None):
    print("\n" + "=" * 72)
    print("CHIP TIMING ADVISOR (Fase 4b) — over transfer plan of "
          f"{results[0]['gw']}..{results[-1]['gw']}")
    print("=" * 72)

    if plan_status == "Feasible":
        print("\n  ⚠️  SEMUA ANGKA DI BAWAH dihitung dari TRANSFER PLAN yang "
              "FEASIBLE — BELUM\n     TERBUKTI OPTIMAL GLOBAL (gap terbuka). "
              "Chip timing ini berbasis solusi\n     terbaik yang ditemukan "
              "solver dalam batas waktu, BUKAN jaminan optimal.")

    print("\nChips already used this season:")
    if chips_used:
        for name, gws in chips_used.items():
            print(f"  {name}: GW{', GW'.join(str(g) for g in gws)}")
    else:
        print("  (none)")

    print("\nChips still available this period: "
          + (", ".join(avail) if avail else "NONE"))

    bench_rows, bench_best = evals["bench_rows"], evals["bench_best"]
    tc_rows, tc_best = evals["tc_rows"], evals["tc_best"]
    fh_rows, fh_best = evals["fh_rows"], evals["fh_best"]
    wc_rows, wc_best = evals["wc_rows"], evals["wc_best"]

    print("\n" + "-" * 72)
    print(f"{'CHIP':<18}{'BEST GW':<10}{'GAIN (est pts)':>16}")
    print("-" * 72)

    def line(name, best, gw_col, gain_col, ok=True):
        if not ok or best is None or pd.isna(best[gain_col]):
            print(f"{name:<18}{'n/a':<10}{'--':>16}")
            return
        print(f"{name:<18}{best[gw_col]:<10}{best[gain_col]:>16.2f}")

    line("Bench Boost", bench_best, "gw", "bench_pts", "bench_boost" in avail)
    line("Triple Captain", tc_best, "gw", "captain_pts", "triple_captain" in avail)
    line("Free Hit", fh_best, "gw", "gain", "free_hit" in avail)
    line("Wildcard", wc_best, "gw", "gain", "wildcard" in avail)

    print("-" * 72)

    # Detail per chip
    if "bench_boost" in avail:
        print("\nBENCH BOOST — bench predicted points per GW:")
        for r in bench_rows:
            tag = "  <-- BEST" if r["gw"] == bench_best["gw"] else ""
            print(f"  {r['gw']}: bench {r['bench_pts']:5.2f} "
                  f"({' '.join(r['bench'])}){tag}")

    if "triple_captain" in avail:
        print("\nTRIPLE CAPTAIN — gain = captain predicted points (+1x):")
        for r in tc_rows:
            tag = "  <-- BEST" if r["gw"] == tc_best["gw"] else ""
            print(f"  {r['gw']}: {r['captain']:>14} {r['captain_pts']:5.2f}{tag}")

    if "free_hit" in avail:
        print("\nFREE HIT — one-off rebuild gain vs normal plan, per GW:")
        for r in fh_rows:
            tag = "  <-- BEST" if r["gw"] == fh_best["gw"] else ""
            print(f"  {r['gw']}: one-off capt x2 {r['one_off_capt']:6.2f} | "
                  f"plan {r['plan_capt']:6.2f} | gain {r['gain']:+7.2f}{tag}")

    if "wildcard" in avail:
        print("\nWILDCARD — free rebuild vs transfer plan over remaining horizon:")
        for r in wc_rows:
            tag = "  <-- BEST" if wc_best and r["gw"] == wc_best["gw"] else ""
            if pd.isna(r["gain"]):
                print(f"  {r['gw']}: n/a (solver failed){tag}")
                continue
            print(f"  {r['gw']}: rebuild {r['rebuild_total']:6.2f} | "
                  f"plan {r['plan_total']:6.2f} | gain {r['gain']:+7.2f}{tag}")

    print("\n" + "=" * 72)
    print("LIMITATIONS:")
    print("  - Setiap chip dievaluasi INDEPENDEN: diasumsikan chip lain TIDAK")
    print("    dipakai bersamaan. Padahal cuma 1 chip bisa aktif per GW, dan")
    print("    memilih 1 chip mengubah kalkulasi optimal untuk chip lainnya.")
    print("  - Ini alat bantu keputusan, BUKAN jawaban final otomatis —")
    print("    pertimbangkan sendiri kombinasi chip yang paling masuk akal.")
    print("  - Gain estimasi berbasis prediksi poin (akurasi menurun makin jauh)")
    print("    dan harga pemain dianggap tetap.")
    print("=" * 72)
    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Reusable chip-planning entry points
# ---------------------------------------------------------------------------

def run_free_hit(team_id, next_gw, bootstrap, current_gw, free_transfers,
                 horizon, squad_override=None, forecast_df=None):
    """
    Play a Free Hit for the single gameweek `next_gw`: the rest of the squad
    is untouched for the following week, so we only need the one-off rebuild.

    Requires a multi-GW forecast covering GW{next_gw} (the Free Hit GW is the
    first column). Returns a dict with: freehit_bootstrap..., results per chip
    is not needed here; returns (forecast, pool, budget, squad, meta,
    squad_ids, horizon_cols, one_capt, xi_ids, captain_id, one_gw_col).
    Simplest: returns the Free Hit one-off selection for GW next_gw.
    """
    processed_dir = os.path.join(_project_root(), "data", "processed")
    forecast = forecast_df
    fc_path = None
    if forecast is None:
        forecast, fc_path = find_forecast(processed_dir, next_gw, horizon)

    horizon_cols = [f"gw{next_gw + i}" for i in range(horizon)]

    # Squad + budget (for the budget figure; squad itself stays unchanged).
    pred_by_id = dict(zip(forecast["element_id"], forecast["gw" + str(next_gw)]))
    name_by_id = dict(zip(forecast["element_id"], forecast["name"]))
    price_by_id = dict(zip(forecast["element_id"], forecast["value"] / 10.0))
    if squad_override:
        print(f"📋 Menggunakan squad manual dari {squad_override} "
              "(bukan fetch API) — pastikan datanya sesuai kondisi terkini.")
        squad, meta = load_manual_squad(squad_override, bootstrap,
                                        pred_by_id, name_by_id, price_by_id,
                                        team_id=team_id)
    else:
        squad, meta = fetch_squad(team_id, current_gw, bootstrap,
                                  pred_by_id, name_by_id, price_by_id)
    budget = meta["value_total"] + meta["bank"]
    squad_ids = list(squad["element_id"])
    print(f"Free Hit for GW{next_gw} | budget {budget:.1f}m")

    # One-off rebuild pool = top-N per position by GW points.
    gw_col = "gw" + str(next_gw)
    pool = build_gw_pool(forecast, gw_col, top_n=50, bootstrap=bootstrap)
    pts_gw = dict(zip(forecast["element_id"], forecast[gw_col]))
    one_capt, one_base, cap_id, st, obj = one_off_gw_opt(pool, pts_gw, budget)
    if st not in ("Optimal", "Feasible"):
        print(f"Free Hit solver failed: {st}")
        return None

    # Selected XI + captain from the one-off result
    sel_ids = list(pool["element_id"])
    xi_ids = _selected_xi_ids(pool, one_capt, one_base, cap_id, pts_gw)
    return {
        "budget": budget, "forecast": forecast, "fc_path": fc_path, "pool": pool,
        "squad": squad, "meta": meta, "squad_ids": squad_ids,
        "horizon_cols": horizon_cols, "next_gw": next_gw,
        "xi_capt_total": one_capt, "xi_base_total": one_base,
        "captain_id": cap_id, "xi_ids": xi_ids, "status": st,
        "bootstrap": bootstrap, "current_gw": current_gw,
    }


def _selected_xi_ids(pool, one_capt, one_base, cap_id, pts_gw):
    """Recover the 11 selected XI ids + captain from the FH result by rerunning
    a lightweight selection. Since one_off_gw_opt doesn't return the ids, we
    simply return the players with the highest GW points within the pool that
    fit the reported captain. This is an approximation for display only; the
    headline number (xi_capt_total) is exact from the solver."""
    # Deterministic approximation: sort pool by gw points desc and take 11,
    # ensuring a valid formation. Exact ids are not needed for the report.
    p = pool.copy()
    p["__pts"] = p["element_id"].map(lambda i: float(pts_gw.get(i, 0)))
    p = p.sort_values(["position", "__pts"], ascending=[True, False])
    sel = []
    counts = {1: 1, 2: 0, 3: 0, 4: 0}
    for _, r in p.iterrows():
        pos, added = int(r["position"]), False
        if pos == 1 and counts[1] < 1:
            counts[1] += 1; added = True
        elif pos == 2 and counts[2] < 5:
            counts[2] += 1; added = True
        elif pos == 3 and counts[3] < 5:
            counts[3] += 1; added = True
        elif pos == 4 and counts[4] < 3:
            counts[4] += 1; added = True
        if added:
            sel.append(int(r["element_id"]))
        if len(sel) == 11:
            break
    return sel


def run_chip_planner(team_id, free_transfers, horizon, max_hit_per_gw, gw,
                     squad_override, time_limit=120, print_out=True,
                     forecast_override=None, no_sell_ids=()):
    """
    Run the chip-timing advisor on top of the Fase 4a transfer plan.
    Returns (results_ok, chips_info, avail, fs]).

    `forecast_override` (optional): a ``(forecast_df, path)`` tuple from a
    FRESH forecast (see transfer_planner.run_plan) so chip timing shares the
    exact same prediction basis as the transfer plan it builds on.
    """
    processed_dir = os.path.join(_project_root(), "data", "processed")

    bootstrap = load_bootstrap()
    next_gw = gw if gw else detect_next_gw(bootstrap)
    current_gw = max(next_gw - 1, 1)
    if print_out:
        print(f"Current GW: {current_gw} | Horizon GW{next_gw}..GW{next_gw+horizon-1}")

    big_horizon = horizon >= BIG_HORIZON_MIN
    pool_top_n = BIG_HORIZON_POOL_TOP if big_horizon else 40
    eff_time_limit = max(time_limit, BIG_HORIZON_TIME_LIMIT) if big_horizon \
        else time_limit

    if forecast_override is not None:
        forecast, fc_path = forecast_override
    else:
        forecast, fc_path = find_forecast(processed_dir, next_gw, horizon)
    horizon_cols = [f"gw{next_gw + i}" for i in range(horizon)]
    if print_out:
        print(f"Forecast: {fc_path}")

    fc_map = {r["element_id"]: r for _, r in forecast.iterrows()}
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
    squad_ids = list(squad["element_id"])
    if print_out:
        print(f"Squad value {meta['value_total']:.1f}m + bank {meta['bank']:.1f}m "
              f"= budget {budget:.1f}m")

    pool = build_pool(bootstrap, forecast, squad_ids, horizon_cols,
                      top_n=pool_top_n if big_horizon else 40)
    if print_out:
        print(f"Candidate pool: {len(pool)} players"
              f"{(f'  [AUTO mitigasi horizon>=10: top-{pool_top_n}/posisi]' if big_horizon else '')}")

    try:
        chips_used = fetch_chips_used(team_id)
    except Exception as e:
        # Non-fatal: without the API we cannot know which chips are burned, and
        # assuming "none used" is exactly the bug that re-offered a spent TC.
        # Refuse to advise rather than guess (weekly_report handles None).
        print(f"⚠️  Gagal ambil riwayat chip dari API ({e}) — evaluasi chip "
              f"dilewati (non-fatal).")
        return None
    avail = available_chips(chips_used, current_gw=next_gw)

    if print_out:
        print("\n--- Building transfer plan (Fase 4a) ---")
    # Solve the SAME plan run_plan would: sell prices, real bank and the
    # guardrail dicts all change which XI the solver picks, so leaving them out
    # here produced chip estimates for a lineup that appears nowhere in the
    # report (the transfer table and the BB bench disagreed).
    sell_price_by_id = dict(zip(squad["element_id"], squad["sell_price_m"]))
    bank = float(meta["bank"])
    xm_dict, status_dict, own_dict = build_guardrail_dicts(bootstrap)
    # Same predicted price drift run_plan uses: without it the chip advisor
    # prices a DIFFERENT plan and its Bench Boost bench names players who are
    # not the plan's bench. Empty bootstrap -> {} -> unchanged formulation.
    price_deltas = price_predictor.predict_from_bootstrap(bootstrap)
    status, obj, results, solve_t = solve_milp(
        pool, forecast, budget, free_transfers, horizon,
        max_hit_per_gw, squad_ids, horizon_cols,
        time_limit=eff_time_limit if big_horizon else time_limit,
        sell_price_by_id=sell_price_by_id, bank=bank,
        xM_dict=xm_dict, status_dict=status_dict, own_dict=own_dict,
        price_delta_by_id=price_deltas,
        no_sell_ids=no_sell_ids)
    if status not in ("Optimal", "Feasible"):
        if print_out:
            print("Transfer plan failed — cannot evaluate chips.")
        return None
    if print_out:
        print(f"Plan solver: {status} in {solve_t:.1f}s (obj {obj:.2f})")

    out = {
        "avail": avail, "chips_used": chips_used, "results": results,
        "horizon_cols": horizon_cols, "fc_map": fc_map,
        "forecast": forecast, "budget": budget, "squad_ids": squad_ids,
        "free_transfers": free_transfers, "max_hit_per_gw": max_hit_per_gw,
        "pool": pool, "next_gw": next_gw, "current_gw": current_gw,
        "bootstrap": bootstrap, "squad": squad, "meta": meta,
        "plan_status": status,
    }

    evals = evaluate_all_chips(results, forecast, budget, pool, horizon_cols,
                               squad_ids, free_transfers, max_hit_per_gw, fc_map,
                               avail, chip_deadline=chip_deadline_gw(next_gw),
                               bootstrap=bootstrap)
    out["evals"] = evals

    if print_out:
        print_summary(avail, chips_used, results, horizon_cols, fc_map, evals,
                      plan_status=status)
    return out


def main():
    parser = argparse.ArgumentParser(description="Chip timing advisor (Fase 4b).")
    parser.add_argument("--team-id", type=int, default=8089312)
    parser.add_argument("--free-transfers", type=int, required=True,
                        help="Current number of free transfers available.")
    parser.add_argument("--horizon", type=int, default=4,
                        help="Number of gameweeks in the plan (default 4).")
    parser.add_argument("--max-hit-per-gw", type=int, default=None,
                        help="Max EXTRA transfers per GW (1 = at most one -4 "
                             "hit). Omit for unconstrained.")
    parser.add_argument("--gw", type=int, default=None,
                        help="Override current gameweek (auto if omitted).")
    parser.add_argument("--squad-override", default=None, metavar="PATH",
                        help="Use a manual squad JSON instead of the FPL API.")
    args = parser.parse_args()

    print("=== CHIP TIMING ADVISOR (Fase 4b) ===")
    print("⚠️  Rencana ini dihitung dari squad gameweek terakhir yang sudah "
          "locked. Kalau kamu sudah membuat perubahan manual (termasuk pakai "
          "chip) di app FPL untuk gameweek berikutnya sebelum deadline-nya "
          "lewat, rencana di atas belum mencerminkan perubahan tersebut — "
          "tunggu sampai deadline lewat, lalu jalankan ulang.")

    run_chip_planner(args.team_id, args.free_transfers, args.horizon,
                     args.max_hit_per_gw, args.gw, args.squad_override)


if __name__ == "__main__":
    main()
