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

import os, sys, time, argparse
import numpy as np
import pandas as pd
import pulp

sys.path.insert(0, os.path.dirname(__file__))
from inference import _project_root, FPL_API, fetch_json
from utils import (POS_SHORT, load_bootstrap, detect_next_gw, fetch_squad,
                   load_manual_squad, find_forecast)
from wildcard_optimizer import build_player_pool, UNAVAILABLE_STATUS, BENCH_WEIGHT

BENCH_W = BENCH_WEIGHT  # 0.1
BIG_M = 10              # upper bound for big-M linearisation (FT <= 5, u <= 5)
POS_NUM_ORDER = ["GKP", "DEF", "MID", "FWD"]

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
    """
    fc = forecast.copy()
    fc["horizon_total"] = fc[horizon_cols].sum(axis=1)
    avail = set(fc[fc["horizon_total"].notna()]["element_id"])

    # current squad (always in pool)
    in_squad = set(squad_ids) & avail

    # top-40 per position (excluding those already in squad)
    pool_ids = set(in_squad)
    for pos in [1, 2, 3, 4]:
        pos_fc = fc[(fc["position"] == pos) & (~fc["element_id"].isin(in_squad))]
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
# MILP solver
# ---------------------------------------------------------------------------

def honest_status(prob, status, solve_time, time_limit):
    """
    Map a PuLP solve result to a TRUTHFUL status string.

    PuLP conflates two very different outcomes into LpStatusOptimal (1):
    'proven optimal' (CBC "Optimal solution found") AND 'stopped on time
    limit with a best incumbent'. We separate them using prob.sol_status
    plus wall-clock evidence so the UI only ever shows "Optimal" when CBC
    actually proved global optimality:

      * LpSolutionOptimal      -> "Optimal"
      * LpSolutionIntegerFeasible -> "Feasible" (incumbent found, gap open)
      * everything else        -> keep pulp's own status (e.g. Not Solved,
                                  Infeasible, Unbounded)
      * safety net: any "Optimal" that arrived after the time limit was
        consumed is downgraded to "Feasible" (never claim proof on timeout).
    """
    status_str = pulp.LpStatus[status]
    if status_str not in ("Optimal", "Feasible"):
        return status_str
    sol = getattr(prob, "sol_status", None)
    timed_out = solve_time >= (time_limit - 0.5) if time_limit else False
    if sol == pulp.LpSolutionOptimal and not timed_out:
        return "Optimal"
    if sol == pulp.LpSolutionIntegerFeasible or status_str == "Feasible":
        return "Feasible"
    return "Feasible" if timed_out else "Optimal"


def solve_milp(pool, forecast, budget, ft_start, horizon, max_hit_per_gw,
               squad_ids, horizon_cols, time_limit=120, free_start=False,
               msg=False, log_path=None, gap_rel=None,
               sell_price_by_id=None, bank=None):
    """
    Build and solve the multi-period transfer MILP.

    When `free_start` is True the initial squad is unconstrained (a free full
    rebuild, e.g. a Wildcard played at the first GW of the sub-horizon): no
    continuity from a prior squad and no hit/FT cost for the initial rebuild.

    Returns (status_str, obj_value, results_per_gw, solve_time_s) where
    results_per_gw is a list of dicts with keys: gw, transfers_in, transfers_out,
    ft_available, hit, hit_cost, xi_base, xi_capt, captain, formation, squad,
    xi_ids, captain_id.

    The `budget` argument is derived from accurate per-player sell prices
    (squad selling power + bank) via utils.fetch_squad, so the solver's money
    constraint already reflects the FPL sell-price rule (half of a price rise
    only). No flat safety buffer is subtracted.
    """
    effective_budget = budget
    # FPL running-cash starts from the real bank on hand (the squad's value
    # lives in the squad and is only converted to cash via sells). Fallback to
    # the full budget when the caller did not forward a bank (legacy callers).
    cash0_seed = bank if bank is not None else effective_budget
    ids = list(pool["element_id"])
    N = len(ids)
    H = horizon

    # Lookup dicts from forecast
    fc_map = {}
    for _, r in forecast.iterrows():
        fc_map[r["element_id"]] = r
    pts = {i: {gc: fc_map[i].get(gc, 0) for gc in horizon_cols} for i in ids}
    cost = {i: fc_map[i]["value"] / 10.0 for i in ids}
    # Sell price per pool player (£m). Accurate per-player sell prices come from
    # the caller (sell_price_by_id). A player not submit for breaking the squad
    # sells at his current (now_) price while consecutive via continuity: those
    # never bought stay at now_price (pending MU-replacement), i.e. sell == cost.
    sell = {i: (sell_price_by_id or {}).get(i, cost[i]) for i in ids}

    pos = {i: int(fc_map[i]["position"]) for i in ids}
    club = {i: fc_map[i]["team"] for i in ids}
    name = {i: fc_map[i]["name"] for i in ids}

    squad_set = set(squad_ids) & set(ids)  # squad players that are in pool

    prob = pulp.LpProblem("TransferPlanner", pulp.LpMaximize)

    # ---- Variables per GW ----
    s = {}    # s[i,t] = 1 if player i in squad at GW t
    xi = {}   # xi[i,t] = 1 if player i in starting XI at GW t
    cap = {}  # cap[i,t] = 1 if player i is captain at GW t
    inn = {}  # inn[i,t] = 1 if transferred IN at start of GW t
    out = {}  # out[i,t] = 1 if transferred OUT at start of GW t

    FT = {}   # FT[t] = free transfers available at GW t (computed, not variable)
    u = {}    # u[t] = max(0, FT[t] - TR[t]) — unused free transfers (computed)
    hit = {}  # hit[t] = extra transfers taken (variable, minimised in objective)
    cash = {}  # cash[t] = running on-hand bank at the START of GW t. Seeded
               # once (== cash0_seed, the real on-hand bank) and carried across
               # GWs by the running-cash block. Must be initialized as a plain
               # dict BEFORE the per-GW loop: the code used to write cash[t] /
               # cash[t+1] with no `cash = {}` decl, raising
               # NameError: name 'cash' is not defined.
    TR = {}   # TR[t] = total transfers made at GW t

    # Binary indicator for FT cap: z[t]=1 if ft_plus >= 5
    z = {}

    for t in range(H):
        s[t] = pulp.LpVariable.dicts(f"s_{t}", ids, cat="Binary")
        xi[t] = pulp.LpVariable.dicts(f"xi_{t}", ids, cat="Binary")
        cap[t] = pulp.LpVariable.dicts(f"cap_{t}", ids, cat="Binary")
        inn[t] = pulp.LpVariable.dicts(f"in_{t}", ids, cat="Binary")
        out[t] = pulp.LpVariable.dicts(f"out_{t}", ids, cat="Binary")
        cash[t] = pulp.LpVariable(f"cash_{t}", lowBound=0, cat="Continuous")
        TR[t] = pulp.LpVariable(f"TR_{t}", lowBound=0, upBound=N, cat="Integer")
        hit[t] = pulp.LpVariable(f"hit_{t}", lowBound=0, cat="Continuous")
        FT[t] = pulp.LpVariable(f"FT_{t}", lowBound=0, upBound=5, cat="Continuous")
        u[t] = pulp.LpVariable(f"u_{t}", lowBound=0, upBound=5, cat="Continuous")
        z[t] = pulp.LpVariable(f"z_{t}", cat="Binary")

    # ---- Objective ----
    obj = []
    for t in range(H):
        gc = horizon_cols[t]
        for i in ids:
            obj.append(pts[i][gc] * xi[t][i])
            obj.append(pts[i][gc] * cap[t][i])  # captain bonus
    for t in range(H):
        obj.append(-4 * hit[t])
    prob += pulp.lpSum(obj), "Objective"

    # ---- FT[0] = ft_start ----
    prob += FT[0] == ft_start, "FT_init"

    # ---- Per-GW constraints ----
    for t in range(H):
        gc = horizon_cols[t]

        # Free rebuild at start (wildcard-like): pick any squad, no continuity
        free_t0 = free_start and t == 0

        # Squad balance: s = previous squad + in - out
        if t == 0:
            for i in ids:
                prev = 0 if free_t0 else (1 if i in squad_set else 0)
                prob += s[t][i] == prev + inn[t][i] - out[t][i], \
                    f"bal_{t}_{i}"
        else:
            for i in ids:
                prob += s[t][i] == s[t-1][i] + inn[t][i] - out[t][i], \
                    f"bal_{t}_{i}"

        # Can't transfer in if already in squad, can't transfer out if not.
        # A FREE rebuild GW (wildcard / free-hit at t==0) rebuilds from scratch:
        # current-squad players may be KEPT (modelled as 'in' with no 'out'),
        # everyone else simply enters as 'in'.
        for i in ids:
            prev_in_squad = (1 if i in squad_set else 0) if t == 0 else s[t-1][i]
            if free_t0:
                prob += out[t][i] == 0, f"no_out_{t}_{i}"
            else:
                prob += inn[t][i] <= 1 - prev_in_squad, f"no_in_{t}_{i}"
                prob += out[t][i] <= prev_in_squad, f"no_out_{t}_{i}"
            prob += inn[t][i] + out[t][i] <= 1, f"no_both_{t}_{i}"

        # Squad = 15, formation 2/5/5/3
        prob += pulp.lpSum(s[t][i] for i in ids) == 15, f"squad15_{t}"
        for pnum, cnt in {1: 2, 2: 5, 3: 5, 4: 3}.items():
            prob += pulp.lpSum(s[t][i] for i in ids if pos[i] == pnum) == cnt, \
                f"pos_{t}_{pnum}"

        # Max 3 per club
        for c in set(club.values()):
            prob += pulp.lpSum(s[t][i] for i in ids if club[i] == c) <= 3, \
                f"club_{t}_{c}"

        # Budget under the FPL running-cash rule: KEPT players cost £0 (you
        # only pay now_cost when transferring IN, and only bank the sell price
        # when transferring OUT). Cash carries across GWs and can never go
        # negative (no shorting). Only real IN/OUT transfers move money, which
        # clears the previous flat-charge over-count for kept players.
        if free_t0:
            # Free rebuild (wildcard/free-hit at t==0): the flat sell-power
            # budget applies to the rebuilt squad (documented behaviour).
            prob += pulp.lpSum(cost[i] * s[t][i] for i in ids) <= effective_budget, \
                f"budget_{t}"
        else:
            if t == 0:
                # Seed the running-cash with the on-hand bank so GW0 has a
                # bounded starting resource (was previously unseeded -> NameError
                # / unbounded start budget). value_total is NOT included here:
                # kept players cost £0 and their value is only realised via sells
                # (inflow), which is FPL-accurate.
                prob += cash[0] == cash0_seed, f"cash_seed_0"
            inflow = pulp.lpSum(sell[i] * out[t][i] for i in ids)
            outflow = pulp.lpSum(cost[i] * inn[t][i] for i in ids)
            prob += cash[t] + inflow >= outflow, f"cash_afford_{t}"
            if t + 1 < H:
                prob += cash[t + 1] == cash[t] + inflow - outflow, f"cash_carry_{t}"

        # XI subset of squad
        for i in ids:
            prob += xi[t][i] <= s[t][i], f"xi_s_{t}_{i}"

        # XI formation: 1 GK, 3-5 DEF, 2-5 MID, 1-3 FWD, total 11
        prob += pulp.lpSum(xi[t][i] for i in ids if pos[i] == 1) == 1, f"xi_gk_{t}"
        prob += pulp.lpSum(xi[t][i] for i in ids if pos[i] == 2) >= 3, f"xi_dmin_{t}"
        prob += pulp.lpSum(xi[t][i] for i in ids if pos[i] == 2) <= 5, f"xi_dmax_{t}"
        prob += pulp.lpSum(xi[t][i] for i in ids if pos[i] == 3) >= 2, f"xi_mmin_{t}"
        prob += pulp.lpSum(xi[t][i] for i in ids if pos[i] == 3) <= 5, f"xi_mmax_{t}"
        prob += pulp.lpSum(xi[t][i] for i in ids if pos[i] == 4) >= 1, f"xi_fmin_{t}"
        prob += pulp.lpSum(xi[t][i] for i in ids if pos[i] == 4) <= 3, f"xi_fmax_{t}"
        prob += pulp.lpSum(xi[t][i] for i in ids) == 11, f"xi_total_{t}"

        # Captain subset of XI, exactly 1
        for i in ids:
            prob += cap[t][i] <= xi[t][i], f"cap_xi_{t}_{i}"
        prob += pulp.lpSum(cap[t][i] for i in ids) == 1, f"cap_one_{t}"

        # TR[t] = total transfers in (= total transfers out)
        prob += TR[t] == pulp.lpSum(inn[t][i] for i in ids), f"TR_{t}"

        # For a free wildcard rebuild, the initial transfers are free: they do
        # not consume your normal free transfers and incur no hit penalty.
        tr_used = 0 if free_t0 else TR[t]

        # FT linearisation: FT[t+1] = min(5, max(0, FT[t] - TR[t]) + 1)
        # Step 1: u[t] = max(0, FT[t] - TR[t])
        prob += u[t] >= FT[t] - tr_used, f"u_ge_{t}"
        prob += u[t] >= 0, f"u_nn_{t}"
        # When no hit (z=0): u = FT - TR exactly.
        prob += u[t] <= FT[t] - tr_used + BIG_M * z[t], f"u_ub_{t}"
        # When hit (z=1): u = 0 exactly.
        prob += u[t] <= BIG_M * (1 - z[t]), f"u_hit_{t}"
        # z=1 only allowed when TR > FT
        prob += tr_used - FT[t] <= BIG_M * z[t], f"z_act_{t}"
        # Step 2: ft_plus = u[t] + 1
        ft_plus = u[t] + 1
        # Step 3: FT[t+1] = min(5, ft_plus) via big-M indicator z2
        if t < H - 1:
            z2 = pulp.LpVariable(f"z2_{t}", cat="Binary")
            prob += FT[t+1] <= 5, f"ft1_{t}"
            prob += FT[t+1] <= ft_plus, f"ft2_{t}"
            prob += FT[t+1] >= ft_plus - BIG_M * (1 - z2), f"ft3_{t}"
            prob += FT[t+1] >= 5 - BIG_M * z2, f"ft4_{t}"

        # hit[t] >= TR[t] - FT[t] (free rebuild -> no hit at t0)
        if free_t0:
            prob += hit[t] == 0, f"hit_zero_{t}"
        else:
            prob += hit[t] >= TR[t] - FT[t], f"hit_ge_{t}"
            # Max extra transfers per GW
            prob += TR[t] - FT[t] <= max_hit_per_gw, f"max_hit_{t}"

    # ---- Solve ----
    solver = pulp.PULP_CBC_CMD(msg=msg, timeLimit=time_limit, logPath=log_path,
                               gapRel=gap_rel)
    t0 = time.time()
    status_val = prob.solve(solver)
    solve_time = time.time() - t0
    status_str = honest_status(prob, status_val, solve_time, time_limit)

    if status_str not in ("Optimal", "Feasible"):
        return status_str, 0, [], solve_time

    # ---- Extract results ----
    results = []
    for t in range(H):
        gc = horizon_cols[t]
        free_t0 = free_start and t == 0
        # Transfers this GW (for a FREE rebuild GW the real turnover is the
        # current-squad players dropped vs the new players brought in, since
        # assembled players are modelled as 'in').
        if free_t0:
            drops = [i for i in squad_set
                     if not (pulp.value(s[t][i])
                             and pulp.value(s[t][i]) > 0.5)]
            adds = [i for i in ids
                    if (pulp.value(s[t][i]) and pulp.value(s[t][i]) > 0.5)
                    and i not in squad_set]
            transfers_in = sorted(adds, key=lambda i: name[i])
            transfers_out = sorted(drops, key=lambda i: name[i])
            n_transfers = len(transfers_in)
        else:
            transfers_in = [i for i in ids if pulp.value(inn[t][i])
                            and pulp.value(inn[t][i]) > 0.5]
            transfers_out = [i for i in ids if pulp.value(out[t][i])
                             and pulp.value(out[t][i]) > 0.5]
            n_transfers = len(transfers_in)
        ft_avail = pulp.value(FT[t])
        h = pulp.value(hit[t])
        hit_cost = h * 4 if h else 0

        # XI
        xi_ids = [i for i in ids if pulp.value(xi[t][i]) and pulp.value(xi[t][i]) > 0.5]
        xi_pts = sum(pts[i][gc] for i in xi_ids)
        cap_id = [i for i in ids if pulp.value(cap[t][i]) and pulp.value(cap[t][i]) > 0.5]
        cap_id = cap_id[0] if cap_id else xi_ids[0]
        xi_capt_pts = xi_pts + pts[cap_id][gc]

        # Vice-captain: second-highest predicted pts in the starting XI (the
        # auto-sub safety net if the captain doesn't play). Derivation only —
        # the solver's own captain selection is left untouched.
        sorted_xi = sorted(xi_ids, key=lambda i: pts[i][gc], reverse=True)
        vc_id = next((i for i in sorted_xi if i != cap_id), None)

        # Full 15-man squad this GW
        squad_ids_gw = [i for i in ids
                        if pulp.value(s[t][i]) and pulp.value(s[t][i]) > 0.5]

        # Detailed XI + bench lists (for table output, squad_analysis format)
        bench_ids = [i for i in squad_ids_gw if i not in set(xi_ids)]

        def _row(eid):
            return {"id": eid, "name": name[eid],
                    "pos": POS_SHORT.get(pos[eid], "???"),
                    "pred": pts[eid][gc], "cost": cost[eid],
                    "captain": eid == cap_id,
                    "vice_captain": eid == vc_id}

        xi_list = sorted([_row(i) for i in xi_ids],
                         key=lambda r: (POS_NUM_ORDER.index(r["pos"]),
                                        -r["pred"]))
        bench_list = sorted([_row(i) for i in bench_ids],
                            key=lambda r: (POS_NUM_ORDER.index(r["pos"]),
                                           -r["pred"]))

        # Formation
        gk = sum(1 for i in xi_ids if pos[i] == 1)
        df = sum(1 for i in xi_ids if pos[i] == 2)
        md = sum(1 for i in xi_ids if pos[i] == 3)
        fw = sum(1 for i in xi_ids if pos[i] == 4)

        results.append({
            "gw": gc,
            "transfers_in": [(i, name[i]) for i in transfers_in],
            "transfers_out": [(i, name[i]) for i in transfers_out],
            "n_transfers": n_transfers,
            "ft_available": ft_avail,
            "hit_count": h if h else 0,
            "hit_cost": hit_cost,
            "xi_base": xi_pts,
            "xi_capt": xi_capt_pts,
            "captain": name[cap_id],
            "captain_id": cap_id,
            "vice_captain": name[vc_id] if vc_id else None,
            "vice_captain_id": vc_id,
            "formation": f"{gk}-{df}-{md}-{fw}",
            "squad": squad_ids_gw,
            "xi_ids": xi_ids,
            "xi_list": xi_list,
            "bench_list": bench_list,
        })

    obj_val = pulp.value(prob.objective)
    return status_str, obj_val, results, solve_time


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
    print(f"Solve time: {solve_time:.1f}s | Budget: {budget:.1f}m "
          f"(harga jual akurat) | "
          f"FT start: {ft_start} | Max hit/GW: {max_hit_per_gw}")

    total_xi_capt = 0
    total_baseline = 0
    total_hit_cost = 0
    total_transfers = 0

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
        print(f"  XI ({r['formation']}): {r['xi_base']:.2f} base → "
              f"{r['xi_capt']:.2f} (captain {r['captain']}, x2){vc_txt}")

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
    print(f"  Baseline total XI (no transfers): {total_baseline:.2f}")
    diff = total_xi_capt - total_baseline - total_hit_cost
    print(f"  Net gain over baseline: {diff:+.2f} pts "
          f"({(diff/max(total_baseline,1e-9))*100:+.1f}%)")

    print("\n  LIMITATION:")
    print("  - Harga pemain diasumsikan tetap (tidak ada price rise/fall).")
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

def run_plan(team_id, free_transfers, horizon, max_hit_per_gw, gw, squad_override,
             time_limit=120, print_out=True, forecast_override=None):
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
                                        pred_by_id, name_by_id, price_by_id)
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

    # Solve MILP
    if print_out:
        print(f"\n--- Solving MILP (time limit {eff_time_limit}s) ---")
    status_str, obj_val, results, solve_time = solve_milp(
        pool, forecast, budget, free_transfers, horizon,
        max_hit_per_gw, squad_ids, horizon_cols, time_limit=eff_time_limit,
        sell_price_by_id=sell_price_by_id, bank=bank)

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
    parser.add_argument("--time-limit", type=int, default=120,
                        help="CBC solve time limit in seconds (default 120; "
                             "auto-raised to 300 for horizon >= 10).")
    parser.add_argument("--max-hit-per-gw", type=int, default=1,
                        help="Max extra transfers per GW (default 1, i.e. max -4 hit).")
    parser.add_argument("--gw", type=int, default=None,
                        help="Override current gameweek (auto if omitted).")
    parser.add_argument("--squad-override", default=None, metavar="PATH",
                        help="Use a manual squad JSON instead of the FPL API.")
    args = parser.parse_args()

    print("=== TRANSFER PLANNER (multi-period MILP) ===\n")
    print("⚠️  Rencana ini dihitung dari squad gameweek terakhir yang sudah "
          "locked. Kalau kamu sudah membuat perubahan manual (termasuk pakai "
          "chip) di app FPL untuk gameweek berikutnya sebelum deadline-nya "
          "lewat, rencana di atas belum mencerminkan perubahan tersebut — "
          "tunggu sampai deadline lewat, lalu jalankan ulang.\n")

    run_plan(args.team_id, args.free_transfers, args.horizon, args.max_hit_per_gw,
             args.gw, args.squad_override, time_limit=args.time_limit)


if __name__ == "__main__":
    main()
