"""
transfer_planner.py — Multi-GW transfer plan using Mixed-Integer Linear
Programming (PuLP / CBC).

Formulates the full multi-period transfer problem as a MILP:
  - Which players to transfer in/out at the start of each GW
  - How to set the starting XI + captain each GW
  - Free-transfer tracking with proper carry-over and -4 hit accounting
  - Budget, formation, and max-3-per-club constraints per GW

FT rule (matches FPL): FT[t+1] = min(5, max(0, FT[t] - TR[t]) + 1).
Taking a hit does NOT reduce next week's FT — only consuming free transfers does.
This is linearised with auxiliary variables (no heuristic approximation).

Usage:
    python src/transfer_planner.py --team-id 8089312 --free-transfers 1 --horizon 4
"""

import os, sys, argparse
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from inference import _project_root, load_overrides_resolved
from utils import (load_bootstrap, detect_next_gw, fetch_squad,
                   load_manual_squad, find_forecast)
from wildcard_optimizer import BENCH_WEIGHT, UNAVAILABLE_STATUS
from optimizer_engine import solve_milp
import price_predictor

BENCH_W = BENCH_WEIGHT  # 0.1
BIG_M = 10              # upper bound for big-M linearisation (FT <= 5, u <= 5)
POS_NUM_ORDER = ["GKP", "DEF", "MID", "FWD"]

# The two chips whose effect is a PURE per-GW multiplier on a lineup the solver
# already picks, so they can be co-optimised without touching the multi-period
# continuity chain:
#   bench_boost     — all 15 score, so add (1 - xi) instead of BENCH_W * (1 - xi)
#   triple_captain  — captain scores x3, so add one more cap term
# Wildcard and free_hit are deliberately NOT here: both SEVER the continuity
# chain (WC must reset s[t] and relax the hit/free-transfer accounting, FH must
# keep s[t] but revert it at t+1) and are evaluated by chip_planner.py instead.
# ponytail: ceiling is BB+TC. Add WC/FH when the heuristic timing provably
# loses to co-optimised timing — it needs chain-reset variables, not more knobs.
CO_OPT_CHIPS = ("bench_boost", "triple_captain")

# Horizon-scaling guardrails (see scripts/core_insights/diagnose_transfer_milp.py):
# a full 175-player multi-period MILP only proves optimal up to ~6 GW; at 8-14 GW
# CBC finds a feasible plan but can't close the gap, and at 16 GW it finds no
# feasible plan at all within 120s. For big manual horizons we auto-shrink the
# candidate pool to top-25 per position BEFORE solving and raise the time limit.
BIG_HORIZON_MIN = 10
BIG_HORIZON_POOL_TOP = 25
BIG_HORIZON_TIME_LIMIT = 300

# Budget is built from accurate per-player FPL SELL prices (see
# utils.build_sell_prices): each player in the squad is valued at what you
# actually bank when you sell them (half of a price rise only, includes bank),
# so the solver's money constraint already reflects the real sell-price rule —
# no flat safety buffer is subtracted anymore. The only remaining risk is price
# drift between report generation and execution (an incoming player rising
# before you act); that is a real-world timing factor, not a modeling gap.


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def build_pool(bootstrap, forecast, squad_ids, horizon_cols, top_n=40):
    """
    Candidate pool = current squad + top-N per position by total horizon pts
    (N = top_n; default 40). Returns forecast rows for pool players only.

    Players the API marks UNAVAILABLE (injured / suspended / left the league)
    are excluded from the BUYABLE candidates. Without this the solver happily
    signs a player with `news='Knee injury - Unknown return date'`: the
    chance_of_playing discount in multi_gw_forecast applies to the NEXT GW
    only, so from GW+1 onward an injured player carries a full, undiscounted
    prediction and ranks into the top-N per position. Verified live on
    2026-10-22: Semenyo (i, 40.3 pts), Martinez (i, 33.6) and Ekitike (i,
    20.6) were all inside the pool, and a forced solve bought Semenyo.

    A player ALREADY in the squad stays in the pool even when unavailable:
    he must remain sellable, otherwise `squad15` would be infeasible and the
    plan would strand a dead asset instead of moving it on.
    """
    fc = forecast.copy()
    fc["horizon_total"] = fc[horizon_cols].sum(axis=1)
    avail = set(fc[fc["horizon_total"].notna()]["element_id"])

    # current squad (always in pool, even if unavailable — must stay sellable)
    in_squad = set(squad_ids) & avail

    status_by_id = {int(e["id"]): e.get("status", "a")
                    for e in bootstrap.get("elements") or []}
    buyable = fc[~fc["element_id"].map(
        lambda i: status_by_id.get(int(i)) in UNAVAILABLE_STATUS)]

    # top-N per position (excluding those already in squad)
    pool_ids = set(in_squad)
    for pos in [1, 2, 3, 4]:
        pos_fc = buyable[(buyable["position"] == pos) &
                         (~buyable["element_id"].isin(in_squad))]
        top_n_ids = pos_fc.nlargest(top_n, "horizon_total")["element_id"].tolist()
        pool_ids.update(top_n_ids)

    pool = fc[fc["element_id"].isin(pool_ids)].copy()
    pool = pool.sort_values(["position", "horizon_total"],
                            ascending=[True, False]).reset_index(drop=True)
    return pool


def greedy_xi_from_squad(squad_15_ids, forecast_row_by_id, horizon_cols):
    """
    For the baseline (no transfers): pick the best valid XI per GW from the
    fixed 15-man squad (greedy by predicted pts). Returns {gw_col: xi_total}
    and {gw_col: (xi_total_with_captain)}.
    """
    xi_base = {}
    xi_capt = {}
    for gc in horizon_cols:
        pts = {}
        for eid in squad_15_ids:
            if eid in forecast_row_by_id:
                row = forecast_row_by_id[eid]
                val = row[gc] if gc in row.index else 0
                pts[eid] = float(val) if pd.notna(val) else 0
        if not pts:
            xi_base[gc] = xi_capt[gc] = 0
            continue

        by_pos = {p: [] for p in [1, 2, 3, 4]}
        for eid, p in pts.items():
            row = forecast_row_by_id[eid]
            pos = int(row["position"])
            by_pos[pos].append((p, eid))
        for p in by_pos:
            by_pos[p].sort(reverse=True)

        def pick(n, pos_key):
            return [eid for _, eid in by_pos[pos_key][:n]]

        best = None
        for nd in range(3, 6):
            for nm in range(2, 6):
                nf = 11 - 1 - nd - nm
                if 1 <= nf <= 3:
                    sel = pick(1, 1) + pick(nd, 2) + pick(nm, 3) + pick(nf, 4)
                    if len(sel) == 11:
                        total = sum(pts.get(e, 0) for e in sel)
                        if best is None or total > best[0]:
                            best = (total, sel)
        if best:
            base = best[0]
            xi_base[gc] = base
            xi_capt[gc] = base + max(pts.get(e, 0) for e in best[1])
        else:
            xi_base[gc] = xi_capt[gc] = 0
    return xi_base, xi_capt


# ---------------------------------------------------------------------------
# MILP solver (imported from optimizer_engine)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def print_results(results, baseline_capt, status_str, obj_val, solve_time,
                  horizon, ft_start, max_hit_per_gw, budget):
    is_feasible = status_str in ("Optimal", "Feasible")

    print("\n" + "=" * 72)
    print(f"TRANSFER PLAN — {horizon} gameweek horizon")
    print("=" * 72)

    if not is_feasible:
        print(f"\nSolver status: {status_str} — batas waktu habis TANPA solusi "
              "layak ditemukan.")
        print("  Cakupan horizon terlampau besar untuk solver dalam time limit "
              "ini.\n  Coba horizon lebih pendek (4-6), atau pool lebih kecil, "
              "atau time limit lebih tinggi.")
        return

    if status_str == "Optimal":
        opt_tag = ""
    else:
        opt_tag = ("\n  FEASIBLE — BELUM TERBUKTI OPTIMAL GLOBAL "
                   "(gap terbuka).\n  Ini solusi terbaik yang ditemukan dalam "
                   "batas waktu; belum tentu solusi global.")
    print(f"\nSolver status: {status_str}{opt_tag}")
    hit_tag = "unconstrained" if max_hit_per_gw is None else max_hit_per_gw
    print(f"Solve time: {solve_time:.1f}s | Budget: {budget:.1f}m "
          f"(harga jual akurat) | "
          f"FT start: {ft_start} | Max hit/GW: {hit_tag}")

    total_xi_capt = 0
    total_baseline = 0
    total_hit_cost = 0
    total_transfers = 0
    total_chip_pts = 0.0

    def _render_table(title, rows):
        print(f"\n  {title}")
        print(f"  {'POS':<5}{'NAME':<22}{'PRED':>7}  {'COST':>5}  {'FLAG':<3}")
        print("  " + "-" * 48)
        for r in rows:
            pts_str = f"{r['pred']:.2f}" if pd.notna(r["pred"]) else "  N/A"
            cost_str = f"{r.get('cost', 0):.1f}"
            flag = "[C]" if r["captain"] else ("[VC]" if r["vice_captain"] else "")
            print(f"  {r['pos']:<5}{r['name']:<22}{pts_str:>7}  {cost_str:>5}  {flag:<3}")
        return None

    for r in results:
        gc = r["gw"]
        total_xi_capt += r["xi_capt"]
        total_hit_cost += r["hit_cost"]
        total_transfers += r["n_transfers"]

        print(f"\n--- {gc} ---")
        if r["n_transfers"] > 0:
            for _, nm in r["transfers_out"]:
                print(f"  OUT: {nm}")
            for _, nm in r["transfers_in"]:
                print(f"  IN:  {nm}")
        else:
            print("  No transfers")

        print(f"  FT available: {r['ft_available']:.0f} | "
              f"Hit: {r['hit_count']:.0f} (-{r['hit_cost']:.0f})")
        vc_txt = f" | VC: {r['vice_captain']}" if r.get("vice_captain") else ""
        cap_mult = "x3" if r.get("chip") == "triple_captain" else "x2"
        print(f"  XI ({r['formation']}): {r['xi_base']:.2f} base → "
              f"{r['xi_capt']:.2f} (captain {r['captain']}, {cap_mult}){vc_txt}")
        if r.get("chip"):
            total_chip_pts += r.get("chip_pts", 0.0)
            print(f"  🎯 CHIP: {r['chip']} — +{r.get('chip_pts', 0.0):.2f} pts "
                  f"(termasuk di total di atas)")

        _render_table(f"STARTING XI ({r['formation']})", r["xi_list"])
        _render_table("BENCH (4)", r["bench_list"])

    # Baseline
    for r in results:
        gc = r["gw"]
        if gc in baseline_capt:
            total_baseline += baseline_capt[gc]

    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)
    print(f"  Total transfers made: {total_transfers}")
    print(f"  Total hit cost: -{total_hit_cost:.0f}")
    print(f"  Optimized total XI (captain x2): {total_xi_capt:.2f}")
    if total_chip_pts:
        print(f"  Chip gain: +{total_chip_pts:.2f}")
        print(f"  Optimized total incl. chips: {total_xi_capt + total_chip_pts:.2f}")
    print(f"  Baseline total XI (no transfers): {total_baseline:.2f}")
    diff = total_xi_capt + total_chip_pts - total_baseline - total_hit_cost
    print(f"  Net gain over baseline: {diff:+.2f} pts "
          f"({(diff/max(total_baseline,1e-9))*100:+.1f}%)")

    print("\n  LIMITATION:")
    print("  - Harga BELI diproyeksikan dari arus transfer GW ini (price_predictor);"
          " harga JUAL sengaja tidak ikut bergerak karena FPL hanya membayar"
          " sebagian kenaikan.")
    if total_chip_pts:
        print("  - Hanya Bench Boost + Triple Captain yang di-ko-optimasi. "
              "Wildcard/FH masih dievaluasi terpisah oleh chip_planner.py.")
    else:
        print("  - Rencana INI BELUM termasuk opsi pakai chip (Wildcard, FH, BB).")
    print("  - Akurasi menurun makin jauh gameweek-nya (limitation Fase 3).")

    print("\n  ℹ️  Budget sudah memakai harga jual per pemain yang AKURAT "
          "(FPL membayar setengah kenaikan\n     harga sejak dibeli) — yang "
          "tersisa hanyalah selisih karena pergerakan harga antara saat\n"
          "     laporan dibuat dan saat kamu eksekusi transfer di app.")
    print("=" * 72)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_guardrail_dicts(bootstrap):
    """Build the (xM, status, ownership) dicts the solver uses for the
    captain guardrails and the stability/ownership weight.

    Shared by run_plan and chip_planner.run_chip_planner on purpose: when the
    chip advisor solved its own plan WITHOUT these (and without sell prices and
    bank), it produced a different XI/bench than the transfer table printed in
    the same report — so the chip estimates described a plan nobody was going
    to follow.
    """
    # Keyed by ELEMENT ID via the shared resolver, not by web_name: names are
    # not unique (18 duplicates live on 2026-10-22, e.g. Martinez 28/419), so
    # a name-keyed dict silently applied one entry to every namesake — and
    # because this dict is built with `{k.lower(): v}` the LAST element won,
    # which is an arbitrary pick rather than a decision.
    by_id, ambiguous = load_overrides_resolved(bootstrap)

    xm_dict, status_dict, own_dict = {}, {}, {}
    for el in bootstrap["elements"]:
        eid = el["id"]
        status = el.get("status", "a")
        # `chance_of_playing_next_round`, NOT `_this_round`: once a deadline
        # passes, `_this_round` still describes the gameweek that just locked,
        # so it goes stale for the GW the plan is actually about. On
        # 2026-10-22, 25 of the 464 players with status='a' and empty `news`
        # (unambiguously fit) still carried `_this_round` < 100 while
        # `_next_round` was 100 for all of them. Using the stale field put
        # 13 available players below the xM<60 captaincy guardrail — including
        # Isak (25 -> 100, xM 22.5), a planned GW15 transfer-in.
        # inference.py and multi_gw_forecast.py both read _next_round; this
        # keeps the planner consistent with the predictions it plans against.
        chance = el.get("chance_of_playing_next_round")
        if chance is None:
            chance = 100 if status == 'a' else 0
        # The live API returns several numeric fields as STRINGS
        # (`selected_by_percent` is '44.5', and `ep_next`/`form` likewise), so
        # never assume `chance` is already a number. inference.chance_multiplier
        # coerces for exactly this reason; this path must too, or a stringified
        # field turns into `TypeError: unsupported operand type(s) for /`.
        try:
            chance = float(chance)
        except (TypeError, ValueError):
            chance = 100.0 if status == 'a' else 0.0
        xm = 90.0 * (chance / 100.0)

        ov = by_id.get(eid)
        if ov:
            if "xM" in ov:
                # A null/typo'd xM must not take the whole guardrail build
                # down: fall back to the API-derived value for this player.
                try:
                    xm = float(ov["xM"])
                except (TypeError, ValueError):
                    pass
            if "status" in ov:
                ov_s = ov["status"].lower()
                if ov_s in ("fit", "available", "a"): status = "a"
                elif ov_s in ("doubtful", "d"): status = "d"
                elif ov_s in ("injured", "i"): status = "i"
                else: status = ov_s
        xm_dict[eid] = xm
        status_dict[eid] = status
        try:
            own_dict[eid] = float(el.get("selected_by_percent") or 0.0)
        except (TypeError, ValueError):
            own_dict[eid] = 0.0
    for name, ids in ambiguous:
        print(f"  WARNING: override {name!r} is ambiguous — {len(ids)} players "
              f"share that web_name (ids {ids}); entry skipped. Add "
              f"\"id\": <element_id> to target one of them.")
    return xm_dict, status_dict, own_dict


def run_plan(team_id, free_transfers, horizon, max_hit_per_gw, gw, squad_override,
             time_limit=120, print_out=True, forecast_override=None,
             chips_enabled=False, chips_used=None, chip_types=CO_OPT_CHIPS,
             no_sell_ids=()):
    """
    Run the multi-GW transfer-plan MILP and return a result dict with keys:
      bootstrap, next_gw, current_gw, forecast, fc_path, horizon_cols,
      squad, meta, budget, squad_ids, pool, fc_map, status, obj, results,
      solve_time, baseline_base, baseline_capt.

    `forecast_override` (optional): a ``(forecast_df, path)`` tuple produced by
    a FRESH forecast generator (e.g. weekly_report). When given, it is used
    verbatim instead of asking find_forecast to locate a possibly-stale file,
    so a report can never mix different-age prediction bases.
    """
    processed_dir = os.path.join(_project_root(), "data", "processed")
    bootstrap = load_bootstrap()
    next_gw = gw if gw else detect_next_gw(bootstrap)

    # Co-optimised chips: only the ones still unused THIS PERIOD, intersected
    # with the types solve_milp can actually model. chips_used=None means
    # "unknown", so fetch from the live API — assuming an empty dict would
    # re-offer an already-burned chip (TC was burned in GW7 while the default
    # was None). Lazy import because chip_planner imports this module.
    effective_chips = ()
    chip_deadline = None
    if chips_enabled:
        from chip_planner import (available_chips, fetch_chips_used,
                                  chip_deadline_gw)
        api_ok = True
        try:
            used = chips_used if chips_used is not None else fetch_chips_used(team_id)
            avail = set(available_chips(used, current_gw=next_gw))
        except Exception as e:
            # Non-fatal: an API outage must not kill the plan, but we cannot
            # know which chips are burned — and assuming "none used" is exactly
            # the bug that re-offered a spent TC. Solve with NO chips instead.
            print(f"⚠️  Gagal ambil chips_used dari API ({e}) — chip "
                  f"DIMATIKAN untuk plan ini (non-fatal).")
            avail, api_ok = set(), False
        effective_chips = tuple(c for c in chip_types if c in avail)
        missing = [c for c in chip_types if c not in avail]
        # Period-1 chips may not be parked past GW19: the allocation is gone
        # after that GW, and the MILP would otherwise be free to schedule it
        # anywhere in a horizon that crosses the boundary.
        chip_deadline = chip_deadline_gw(next_gw)
        if print_out and api_ok:
            print(f"Chips co-optimised: {list(effective_chips) or 'none'}"
                  + (f"  (skipped, already used this period: {missing})"
                     if missing else ""))
            if effective_chips and chip_deadline is not None:
                print(f"Chip periode 1: wajib dipakai paling lambat "
                      f"GW{chip_deadline}.")

    current_gw = max(next_gw - 1, 1)
    if print_out:
        print(f"Current GW: {current_gw} | Planning GW{next_gw}..GW{next_gw+horizon-1}")

    # Load forecast
    if forecast_override is not None:
        forecast, fc_path = forecast_override
    else:
        forecast, fc_path = find_forecast(processed_dir, next_gw, horizon)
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
    squad_ids = list(squad["element_id"])

    # Accurate per-player FPL sell prices + on-hand bank for the running-cash
    # model. `squad` (from fetch_squad/load_manual_squad) carries the per-player
    # sell_price_m column, and meta carries the real bank. Forwarding these
    # closes the gap where the solver previously fell back to now_cost for
    # sells and ignored bank (kept players were effectively double-costed).
    sell_price_by_id = dict(zip(squad["element_id"], squad["sell_price_m"]))
    bank = float(meta["bank"])
    if print_out:
        print(f"Squad value (harga jual) {meta['value_total']:.1f}m + bank "
              f"{meta['bank']:.1f}m = budget {budget:.1f}m")

    # Horizon-scaling mitigations for big manual horizons (see diagnosis):
    # shrink the candidate pool to top-25/position and raise the solve limit.
    # Chips add binaries on top, so the trigger is the HORIZON, not the chip
    # count: a chip horizon is by construction a long one (GW19 is >= 10 GW
    # away from early season), so it lands in this branch on its own.
    big_horizon = horizon >= BIG_HORIZON_MIN
    pool_top_n = BIG_HORIZON_POOL_TOP if big_horizon else 40
    eff_time_limit = max(time_limit, BIG_HORIZON_TIME_LIMIT) if big_horizon \
        else time_limit

    # Pool
    pool = build_pool(bootstrap, forecast, squad_ids, horizon_cols,
                      top_n=pool_top_n)
    if print_out:
        auto_note = (f"  [AUTO mitigasi horizon>=10: pool top-{pool_top_n}/posisi, "
                     f"time limit {eff_time_limit}s]") if big_horizon else ""
        print(f"Candidate pool: {len(pool)} players "
              f"({(pool['position']==1).sum()} GK / {(pool['position']==2).sum()} DEF / "
              f"{(pool['position']==3).sum()} MID / {(pool['position']==4).sum()} FWD)"
              f"{auto_note}")

    # Baseline (greedy XI from current squad, no transfers)
    fc_map = {r["element_id"]: r for _, r in forecast.iterrows()}
    baseline_base, baseline_capt = greedy_xi_from_squad(
        squad_ids, fc_map, horizon_cols)

    # xM, status and ownership dicts (captain guardrails + stability weight)
    xm_dict, status_dict, own_dict = build_guardrail_dicts(bootstrap)

    # Predicted price drift for the coming GW, in TENTHS (see price_predictor).
    # Without this the solver assumes every price is frozen for the whole
    # horizon, so it plans purchases it cannot actually afford later. An empty
    # bootstrap (API down / manual squad) yields {} and the formulation is
    # unchanged.
    price_deltas = price_predictor.predict_from_bootstrap(bootstrap)
    if print_out and price_deltas:
        risers, fallers = price_predictor.summarize(
            price_deltas,
            {el["id"]: el.get("web_name", "?")
             for el in bootstrap.get("elements", [])}, top_n=3)
        if risers or fallers:
            r_str = ", ".join(f"{n} +{d:.1f}" for _, n, d in risers) or "-"
            f_str = ", ".join(f"{n} {d:.1f}" for _, n, d in fallers) or "-"
            print(f"Prediksi harga GW ini (tenths): naik {r_str} | turun {f_str}")

    # Solve MILP
    if print_out:
        print(f"\n--- Solving MILP (time limit {eff_time_limit}s) ---")
    log_path = os.path.join(_project_root(), "data", "experimental",
                            f"cbc_log_H{horizon}_top{pool_top_n}"
                            f"{'_chips' if chips_enabled else ''}.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    status_str, obj_val, results, solve_time = solve_milp(
        pool, forecast, budget, free_transfers, horizon,
        max_hit_per_gw, squad_ids, horizon_cols, time_limit=eff_time_limit,
        sell_price_by_id=sell_price_by_id, bank=bank,
        xM_dict=xm_dict, status_dict=status_dict, own_dict=own_dict,
        price_delta_by_id=price_deltas,
        chips_enabled=chips_enabled, chip_types=effective_chips,
        chip_deadline_gw=chip_deadline,
        log_path=log_path, no_sell_ids=no_sell_ids)

    result = {
        "bootstrap": bootstrap, "next_gw": next_gw, "current_gw": current_gw,
        "forecast": forecast, "fc_path": fc_path, "horizon_cols": horizon_cols,
        "squad": squad, "meta": meta, "budget": budget, "squad_ids": squad_ids,
        "pool": pool, "fc_map": fc_map, "status": status_str, "obj": obj_val,
        "results": results, "solve_time": solve_time,
        "baseline_base": baseline_base, "baseline_capt": baseline_capt,
        "budget_effective": budget, "pool_top_n": pool_top_n,
        "time_limit_used": eff_time_limit,
    }

    if print_out:
        if status_str in ("Optimal", "Feasible"):
            print_results(results, baseline_capt, status_str, obj_val, solve_time,
                          horizon, free_transfers, max_hit_per_gw, budget)
        else:
            # MILP had no solution (timeout / not solved). The lineup optimizer
            # still works standalone from the CURRENT squad — never lose the XI.
            from lineup_optimizer import optimize_lineup_for_gw, print_lineup
            print(f"\nSolver: {status_str} — transfer-plan MILP TIDAK "
                  "menghasilkan solusi. Menampilkan lineup optimal dari "
                  "squad SAAT INI (standalone, tanpa transfer):")
            pos_by_id = dict(zip(squad["element_id"], squad["pos_num"]))
            nm_by_id = dict(zip(squad["element_id"], squad["name"]))
            pr_by_id = dict(zip(squad["element_id"], squad["price_m"]))
            for gc in horizon_cols:
                plan = optimize_lineup_for_gw(
                    squad_ids, fc_map, gc,
                    squad_pos_by_id=pos_by_id,
                    squad_name_by_id=nm_by_id,
                    squad_price_by_id=pr_by_id)
                print_lineup(plan, title_fmt="LINEUP OPTIMIZER (STANDALONE)")
    return result


def main():
    parser = argparse.ArgumentParser(description="Multi-GW transfer planner (MILP).")
    parser.add_argument("--team-id", type=int, default=8089312)
    parser.add_argument("--free-transfers", type=int, required=True,
                        help="Current number of free transfers available.")
    parser.add_argument("--horizon", type=int, default=4,
                        help="Number of gameweeks to plan (default 4).")
    parser.add_argument("--target-gw", type=int, default=None, metavar="GW",
                        help="Plan up to and INCLUDING this gameweek (e.g. 19 "
                             "for the mid-season chip play). Overrides "
                             "--horizon and implies --chips.")
    parser.add_argument("--time-limit", type=int, default=120,
                        help="CBC solve time limit in seconds (default 120; "
                             "auto-raised to 300 for horizon >= 10).")
    parser.add_argument("--max-hit-per-gw", type=int, default=None,
                        help="Max EXTRA transfers per GW beyond free transfers "
                             "(so 1 = at most one -4 hit in a GW). Omit for "
                             "UNCONSTRAINED: the solver takes a hit whenever "
                             "the extra points over the horizon beat the -4.")
    parser.add_argument("--gw", type=int, default=None,
                        help="Override current gameweek (auto if omitted).")
    parser.add_argument("--squad-override", default=None, metavar="PATH",
                        help="Use a manual squad JSON instead of the FPL API.")
    parser.add_argument("--chips", action="store_true",
                        help="Co-optimise chip TIMING inside the MILP "
                             "(bench boost + triple captain; each at most once, "
                             "max one active per GW). Implied by --target-gw.")
    args = parser.parse_args()

    print("=== TRANSFER PLANNER (multi-period MILP) ===\n")
    print("⚠️  Rencana ini dihitung dari squad gameweek terakhir yang sudah "
          "locked. Kalau kamu sudah membuat perubahan manual (termasuk pakai "
          "chip) di app FPL untuk gameweek berikutnya sebelum deadline-nya "
          "lewat, rencana di atas belum mencerminkan perubahan tersebut — "
          "tunggu sampai deadline lewat, lalu jalankan ulang.\n")

    # --target-gw is the chip-horizon switch: it sets the horizon AND turns the
    # chip binaries on, because reaching GW19 without chips is the plan that
    # misses the mid-season prize.
    if args.target_gw is not None:
        bootstrap = load_bootstrap()
        gw_now = args.gw if args.gw else detect_next_gw(bootstrap)
        if args.target_gw < gw_now:
            parser.error(f"--target-gw {args.target_gw} is before the next "
                         f"gameweek GW{gw_now}")
        args.horizon = args.target_gw - gw_now + 1
        args.chips = True
        print(f"Target GW{args.target_gw} -> horizon {args.horizon} GW "
              f"(GW{gw_now}..GW{args.target_gw}), chips co-optimised.\n")

    run_plan(args.team_id, args.free_transfers, args.horizon, args.max_hit_per_gw,
             args.gw, args.squad_override, time_limit=args.time_limit,
             chips_enabled=args.chips)


if __name__ == "__main__":
    main()
