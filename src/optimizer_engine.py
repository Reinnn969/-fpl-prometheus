"""
optimizer_engine.py — Multi-period Mixed-Integer Linear Programming (MILP)
solver for FPL transfer planning.

This engine encapsulates the MILP problem formulation (transfers, XI, captaincy)
and solver orchestration (PuLP/CBC).

Hit pricing (why the model can be trusted with an unconstrained hit budget):
the objective contains `-4 * hit[t]` for EVERY t in the horizon, and `hit[t]`
is only lower-bounded by `TR[t] - FT[t]`, so the solver sets it to exactly the
number of paid transfers. A hit is therefore taken if and only if the points it
unlocks across the remaining horizon exceed 4 — the model is comparing the hit
cost against the full multi-GW payoff, not against a single gameweek. That is
the whole ROI rule; there is no separate heuristic layer.
"""

import pulp
import time
import logging

from bench_order import order_bench
import price_predictor

# Constants used in formulation
POS_SHORT = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
POS_NUM_ORDER = ["GKP", "DEF", "MID", "FWD"]
BIG_M = 10


def _gw_number(col):
    """Numeric GW from a horizon column such as 'gw8'."""
    return int(str(col).strip().lower().replace("gw", ""))


# The one place the MILP tolerance is defined. CBC's own default is 1e-4
# *percentage* (a loose 0.01%); 1e-4 as a fraction means it keeps searching
# until the incumbent is provably within 0.01% of the bound.
#
# Every MILP in this repo must be built through cbc_solver(). Constructing a
# PULP_CBC_CMD directly silently drops this — and passing gapRel=None is worse
# than it looks: PuLP keeps fracGap=None and never forwards a `ratio` flag to
# CBC, so the solve quietly falls back to the looser default.
DEFAULT_GAP_REL = 1e-4


def cbc_solver(msg=0, time_limit=120, log_path=None, gap_rel=DEFAULT_GAP_REL):
    """Build the shared CBC solver. The only correct way to construct one here."""
    return pulp.PULP_CBC_CMD(msg=msg, timeLimit=time_limit, logPath=log_path,
                             gapRel=gap_rel)


# Module-logger tree, named explicitly so configure_logging() can target it and
# so the level a caller sets here does not leak onto the root logger. Logging is
# OFF by default: the report scripts own stdout and CLI contract tests assert
# against it.
_log = logging.getLogger(__name__)


def configure_logging(level=logging.INFO):
    """Opt in to solver diagnostics.

    OFF by default, deliberately. The report scripts own stdout and their
    output is asserted by CLI contract tests, so a solver that logs
    uninvited would corrupt that contract. Callers that want the
    diagnostics ask for them.
    """
    logging.basicConfig(level=level, format="  [%(levelname)s] %(name)s: %(message)s")
    logging.getLogger("optimizer_engine").setLevel(level)


def honest_status(prob, status, solve_time, time_limit):
    """
    Map a PuLP solve result to a TRUTHFUL status string.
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

# ---- Risk modes (Tahap 2) -------------------------------------------------
#
# WHAT THE MEASUREMENT ACTUALLY SAYS (scripts/sigma_oos_gate.py, 2025-26 holdout,
# sigma_hat fitted on 2024-25 and frozen):
#
#   * sigma_hat is predictable (pooled Spearman +0.41 with |resid|), but at
#     MATCHED predicted points its edge on MEAN actual is +0.000 once the
#     within-band pred slope is removed. Chasing ceiling does NOT raise
#     expected points. Anything that claims otherwise is pred leaking back in.
#   * It DOES raise dispersion: high-sigma halves carry ~9% more std and a
#     higher tail (P(6+) +0.034, P(10+) +0.009, P(15+) +0.004, averaged over
#     pred bands; +0.045/+0.041/+0.007 in the top band).
#   * Low ownership is strictly WORSE: at matched pred the low-owned half
#     scores 0.19-0.50 FEWER points with lower std and a lower P(10+).
#     Deliberately seeking differentials is seeking model-vs-market
#     disagreement, i.e. seeking model error.
#
# So a "risk mode" here is a VARIANCE lever, not an EV lever: it buys ceiling
# at zero expected cost, which is what a team chasing a mini-league deficit
# wants. `own_scale` goes the OTHER way -- it *releases* the ownership tilt
# rather than adding a differential bonus, because the tilt is earned.
#
# Every knob is a z-scored sigma tilt. `sigma_by_id` must hold STANDARDISED
# sigma (mean 0, sd 1) so the tilts are pool-size independent.
RISK_MODES = {
    #           captain ceiling tilt   transfer ceiling tilt   ownership tilt kept
    "agresif": {"cap_sigma_k": 0.15, "squad_sigma_k": 0.00, "own_scale": 0.50},
    "chase":   {"cap_sigma_k": 0.40, "squad_sigma_k": 0.10, "own_scale": 0.00},
}

# Chip types solve_milp can co-optimise. Both are PURE per-GW multipliers on a
# lineup the MILP already chooses, so neither disturbs the multi-period squad
# continuity chain. Wildcard and free_hit are excluded on purpose: co-optimising
# them needs extra chain-reset variables (WC resets s[t]; FH must revert it at
# t+1), far more than a per-GW multiplier. chip_planner.py scores those instead.
CO_OPT_CHIP_TYPES = ("bench_boost", "triple_captain")


def _stability_weight(eid, cost_m, xM_dict, own_dict):
    """
    Multiplier in [0.8, 1.0] applied to a player's captain points.

    Guards against armbanding a volatile punt: rewards expected minutes, price
    and ownership, so a marginally higher-scoring cheap/low-owned asset loses
    the captaincy to a proven premium one. Each component is normalised to
    [0, 1] and the three are averaged, keeping the total swing at 20%.
    """
    if xM_dict is None and own_dict is None:
        # Caller passed no guardrail data — leave captaincy unweighted so
        # chip/wildcard solvers keep their existing behaviour.
        return 1.0
    comps = []
    if xM_dict is not None and eid in xM_dict:
        comps.append(max(0.0, min(90.0, xM_dict[eid])) / 90.0)
    if cost_m is not None:
        comps.append(max(0.0, min(1.0, (cost_m - 4.0) / 11.5)))
    if own_dict is not None and eid in own_dict:
        comps.append(max(0.0, min(1.0, own_dict[eid] / 40.0)))
    blended = sum(comps) / len(comps) if comps else 1.0
    return 0.8 + 0.2 * blended


def solve_milp(pool, forecast, budget, ft_start, horizon, max_hit_per_gw,
               squad_ids, horizon_cols, time_limit=120, free_start=False,
               msg=0, log_path=None, gap_rel=1e-4,
               sell_price_by_id=None, bank=None,
               xM_dict=None, status_dict=None, own_dict=None,
               risk_mode=None, sigma_by_id=None,
               price_delta_by_id=None,
               chips_enabled=False, chip_types=(), no_sell_ids=(),
               chip_deadline_gw=None):
    """
    Build and solve the multi-period transfer MILP.

    `max_hit_per_gw` caps EXTRA transfers per GW (TR[t] - FT[t]), not hit cost:
    a value of 1 allows one -4 hit per GW. `None` means unconstrained — the
    solver is free to pay for as many hits as the objective justifies. TR[t] is
    already bounded by the pool size, so "unconstrained" is finite and cannot
    make the model unbounded.

    `risk_mode` (None / "agresif" / "chase") is the opt-in variance lever
    described above RISK_MODES. It is a no-op unless `sigma_by_id` is given,
    and risk_mode=None leaves the objective BIT-IDENTICAL to the un-tilted
    formulation (see tests/test_risk_mode.py::test_none_is_identical).

    `chips_enabled` co-optimises chip TIMING inside the same MILP instead of
    scoring chips after the fact. Supported `chip_types` (default none):

      * "bench_boost"    — all 15 score, so the 4 non-XI players' points are
                           added for that GW only.
      * "triple_captain" — captain scores x3 instead of x2, so ONE more copy
                           of the captain's points is added for that GW.

    Each listed chip may be played AT MOST ONCE across the whole horizon, and
    at most one chip may be active in any single GW. Both terms are exact:
    each is linearised with one auxiliary binary per player per GW, so no
    non-linear term or iterative cut generation is needed. Wildcard and
    free_hit are NOT supported here — they sever the multi-period squad
    continuity chain, and are evaluated by chip_planner.py instead.

    `chip_deadline_gw` (optional) caps every co-optimised chip to GWs whose
    number is <= that deadline. This is how the FPL period-1 expiry is
    enforced: a chip available at GW8 must be played by GW19, so a horizon
    that reaches GW20+ cannot quietly park it in period 2. None means no cap
    (period-2 chips).
    """
    if risk_mode is not None and risk_mode not in RISK_MODES:
        raise ValueError(f"unknown risk_mode {risk_mode!r}; "
                         f"expected one of {sorted(RISK_MODES)} or None")
    unsupported = set(chip_types) - set(CO_OPT_CHIP_TYPES)
    if unsupported:
        raise ValueError(f"cannot co-optimise {sorted(unsupported)}; supported "
                         f"chip_types are {sorted(CO_OPT_CHIP_TYPES)}")
    chip_types = tuple(chip_types) if chips_enabled else ()
    # A mode without sigma data fires no tilts, so it must behave exactly like
    # None rather than silently half-applying.
    knobs = RISK_MODES[risk_mode] if (risk_mode and sigma_by_id is not None) else None
    if risk_mode and sigma_by_id is None:
        _log.warning("risk_mode=%r requested but no sigma_by_id given — "
                     "falling back to the un-tilted objective", risk_mode)

    effective_budget = budget
    cash0_seed = bank if bank is not None else effective_budget
    ids = list(pool["element_id"])
    N = len(ids)
    H = horizon

    # Big-M for the hit/FT linearisation. The original constant 10 silently
    # capped TR[t] - FT[t] at 10 even when max_hit_per_gw asked for more, so a
    # "free" run would have been truncated by the big-M instead of the bound.
    # Keep it as TIGHT as the bound in force: a loose M weakens the LP
    # relaxation and can cost the Optimal proof. TR[t] <= 15 (the squad size,
    # see squad15), so 15 is a valid M for an unconstrained run.
    free_hits = max_hit_per_gw is None
    M_hit = max(5, 15 if free_hits else min(int(max_hit_per_gw), 15))

    # Lookup dicts from forecast
    fc_map = {}
    for _, r in forecast.iterrows():
        fc_map[r["element_id"]] = r
    pts = {i: {gc: fc_map[i].get(gc, 0) for gc in horizon_cols} for i in ids}
    cost = {i: fc_map[i]["value"] / 10.0 for i in ids}
    sell = {i: (sell_price_by_id or {}).get(i, cost[i]) for i in ids}

    # ---- Predicted price drift (price_predictor.py) -----------------------
    # `price_delta_by_id` is E[dprice] in TENTHS per GW, the unit
    # price_predictor.predict_delta returns. A player predicted to rise costs
    # MORE in every later gameweek, so a plan that defers his purchase is
    # charged the higher price and the solver learns to buy him early while he
    # is cheap. That is the "future budget gets eroded" effect.
    #
    # The SELL price deliberately does NOT drift. FPL pays back only a fraction
    # of a rise, so letting `sell` drift would let the solver buy a riser and
    # book the whole rise as profit — cash out of nothing. Holding a riser is
    # therefore a no-op here, which is the conservative, honest treatment.
    #
    # No table, or all-zero deltas, leaves `buy[t][i] == cost[i]` for every t,
    # so the formulation is bit-identical to the static-price one.
    buy = {t: {} for t in range(H)}
    for t in range(H):
        for i in ids:
            d = price_delta_by_id.get(i) if price_delta_by_id else None
            if d:
                # cost_series owns the drift AND the 4.0m floor, so the MILP
                # cannot drift a price below FPL's hard minimum.
                series = price_predictor.cost_series(cost[i], float(d), H)
                buy[t][i] = series[t]
            else:
                buy[t][i] = cost[i]

    pos = {i: int(fc_map[i]["position"]) for i in ids}
    club = {i: fc_map[i]["team"] for i in ids}
    name = {i: fc_map[i]["name"] for i in ids}

    squad_set = set(squad_ids) & set(ids)
    # Players the manager has decided to keep (e.g. "hold Wissa despite the
    # model's thin sell edge"). Blocks the sell for every GW in the horizon.
    no_sell_set = set(no_sell_ids) & set(ids)

    prob = pulp.LpProblem("TransferPlanner", pulp.LpMaximize)

    # ---- Variables per GW ----
    s = {}
    xi = {}
    cap = {}
    inn = {}
    out = {}
    FT = {}
    u = {}
    hit = {}
    cash = {}
    TR = {}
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

    # ---- Chips (opt-in) ----
    # Play[t][name] == 1 iff that chip is active in GW t.
    play = {t: {c: pulp.LpVariable(f"play_{c}_{t}", cat="Binary")
                for c in chip_types} for t in range(H)}
    bench_add = {}   # (t, i) -> points added iff BB is on and i is benched
    cap_add = {}     # (t, i) -> points added iff TC is on and i is captain
    if "bench_boost" in chip_types:
        for t in range(H):
            for i in ids:
                bench_add[(t, i)] = pulp.LpVariable(f"bba_{t}_{i}", cat="Binary")
    if "triple_captain" in chip_types:
        for t in range(H):
            for i in ids:
                cap_add[(t, i)] = pulp.LpVariable(f"tca_{t}_{i}", cat="Binary")

    # ---- Objective ----
    obj = []
    for t in range(H):
        gc = horizon_cols[t]
        for i in ids:
            # Risk tilts are multiplicative on `pts`, NOT additive constants:
            # an additive bonus would let a bench player out-rank a starter.
            # (1 + k*z) is > 0 for every pool whose z-scores are sane, so the
            # relative ordering of an un-tilted pool is preserved when k = 0.
            sq = 1.0
            if knobs and knobs["squad_sigma_k"]:
                sq = 1.0 + knobs["squad_sigma_k"] * sigma_by_id.get(i, 0.0)
            obj.append(pts[i][gc] * sq * xi[t][i])
            # Stability weight: favor proven, widely-owned assets for the armband
            s_weight = _stability_weight(i, cost[i], xM_dict, own_dict)
            if knobs:
                # The measurement says the ownership tilt is EARNED, so a risk
                # mode releases it instead of inverting it.
                s_weight = s_weight ** (1.0 / (1.0 + knobs["own_scale"] * 4))
                if knobs["cap_sigma_k"]:
                    s_weight *= 1.0 + knobs["cap_sigma_k"] * sigma_by_id.get(i, 0.0)
            obj.append(pts[i][gc] * cap[t][i] * s_weight)
            # Chip terms. The objective counts a benched player at ZERO, so
            # bench boost adds their FULL points (not 1 - BENCH_W): under BB the
            # bench really does score. Triple captain adds ONE more raw copy of
            # the captain's points, taking x2 to x3.
            if bench_add:
                obj.append(pts[i][gc] * bench_add[(t, i)])
            if cap_add:
                obj.append(pts[i][gc] * cap_add[(t, i)])
    for t in range(H):
        obj.append(-4 * hit[t])
    prob += pulp.lpSum(obj), "Objective"

    # ---- FT[0] = ft_start ----
    prob += FT[0] == ft_start, "FT_init"

    # Hard guardrails must not be able to make the plan infeasible on their own:
    # if nobody clears them (e.g. the whole squad is doubtful), they degrade to
    # best-effort captaincy and the stability weight alone steers the armband.
    def _clears_guardrails(i):
        if xM_dict is not None and i in xM_dict and xM_dict[i] < 60:
            return False
        if status_dict is not None and i in status_dict and status_dict[i] != 'a':
            return False
        return True

    guards_apply = any(_clears_guardrails(i) for i in ids)

    # ---- Per-GW constraints ----
    for t in range(H):
        gc = horizon_cols[t]
        free_t0 = free_start and t == 0

        if t == 0:
            for i in ids:
                prev = 0 if free_t0 else (1 if i in squad_set else 0)
                prob += s[t][i] == prev + inn[t][i] - out[t][i], f"bal_{t}_{i}"
        else:
            for i in ids:
                prob += s[t][i] == s[t-1][i] + inn[t][i] - out[t][i], f"bal_{t}_{i}"

        for i in ids:
            prev_in_squad = (1 if i in squad_set else 0) if t == 0 else s[t-1][i]
            if free_t0:
                prob += out[t][i] == 0, f"no_out_{t}_{i}"
            else:
                prob += inn[t][i] <= 1 - prev_in_squad, f"no_in_{t}_{i}"
                prob += out[t][i] <= prev_in_squad, f"no_out_{t}_{i}"
            prob += inn[t][i] + out[t][i] <= 1, f"no_both_{t}_{i}"
            if i in no_sell_set:
                prob += out[t][i] == 0, f"no_sell_{t}_{i}"

        prob += pulp.lpSum(s[t][i] for i in ids) == 15, f"squad15_{t}"
        for pnum, cnt in {1: 2, 2: 5, 3: 5, 4: 3}.items():
            prob += pulp.lpSum(s[t][i] for i in ids if pos[i] == pnum) == cnt, f"pos_{t}_{pnum}"

        for c in set(club.values()):
            prob += pulp.lpSum(s[t][i] for i in ids if club[i] == c) <= 3, f"club_{t}_{c}"

        if free_t0:
            prob += pulp.lpSum(buy[t][i] * s[t][i] for i in ids) <= effective_budget, f"budget_{t}"
        else:
            if t == 0:
                prob += cash[0] == cash0_seed, f"cash_seed_0"
            inflow = pulp.lpSum(sell[i] * out[t][i] for i in ids)
            outflow = pulp.lpSum(buy[t][i] * inn[t][i] for i in ids)
            prob += cash[t] + inflow >= outflow, f"cash_afford_{t}"
            if t + 1 < H:
                prob += cash[t + 1] == cash[t] + inflow - outflow, f"cash_carry_{t}"

        for i in ids:
            prob += xi[t][i] <= s[t][i], f"xi_s_{t}_{i}"

        prob += pulp.lpSum(xi[t][i] for i in ids if pos[i] == 1) == 1, f"xi_gk_{t}"
        prob += pulp.lpSum(xi[t][i] for i in ids if pos[i] == 2) >= 3, f"xi_dmin_{t}"
        prob += pulp.lpSum(xi[t][i] for i in ids if pos[i] == 2) <= 5, f"xi_dmax_{t}"
        prob += pulp.lpSum(xi[t][i] for i in ids if pos[i] == 3) >= 2, f"xi_mmin_{t}"
        prob += pulp.lpSum(xi[t][i] for i in ids if pos[i] == 3) <= 5, f"xi_mmax_{t}"
        prob += pulp.lpSum(xi[t][i] for i in ids if pos[i] == 4) >= 1, f"xi_fmin_{t}"
        prob += pulp.lpSum(xi[t][i] for i in ids if pos[i] == 4) <= 3, f"xi_fmax_{t}"
        prob += pulp.lpSum(xi[t][i] for i in ids) == 11, f"xi_total_{t}"

        for i in ids:
            prob += cap[t][i] <= xi[t][i], f"cap_xi_{t}_{i}"
            # Captain guardrails: must have expected minutes >= 60 and status == 'a' if provided.
            # Only enforced while at least one player is eligible (see guards_apply).
            if guards_apply:
                if xM_dict is not None and i in xM_dict and xM_dict[i] < 60:
                    prob += cap[t][i] == 0, f"cap_xm_{t}_{i}"
                if status_dict is not None and i in status_dict and status_dict[i] != 'a':
                    prob += cap[t][i] == 0, f"cap_status_{t}_{i}"
        prob += pulp.lpSum(cap[t][i] for i in ids) == 1, f"cap_one_{t}"

        prob += TR[t] == pulp.lpSum(inn[t][i] for i in ids), f"TR_{t}"
        tr_used = 0 if free_t0 else TR[t]

        prob += u[t] >= FT[t] - tr_used, f"u_ge_{t}"
        prob += u[t] >= 0, f"u_nn_{t}"
        prob += u[t] <= FT[t] - tr_used + M_hit * z[t], f"u_ub_{t}"
        prob += u[t] <= M_hit * (1 - z[t]), f"u_hit_{t}"
        prob += tr_used - FT[t] <= M_hit * z[t], f"z_act_{t}"
        ft_plus = u[t] + 1
        if t < H - 1:
            z2 = pulp.LpVariable(f"z2_{t}", cat="Binary")
            prob += FT[t+1] <= 5, f"ft1_{t}"
            prob += FT[t+1] <= ft_plus, f"ft2_{t}"
            prob += FT[t+1] >= ft_plus - BIG_M * (1 - z2), f"ft3_{t}"
            prob += FT[t+1] >= 5 - BIG_M * z2, f"ft4_{t}"

        if free_t0:
            prob += hit[t] == 0, f"hit_zero_{t}"
        else:
            prob += hit[t] >= TR[t] - FT[t], f"hit_ge_{t}"
            if not free_hits:
                prob += TR[t] - FT[t] <= max_hit_per_gw, f"max_hit_{t}"

        # ---- Chip constraints ----
        # At most one chip active per GW. (For a single chip type this also
        # makes play[t] a plain 0/1 switch.)
        if chip_types:
            prob += pulp.lpSum(play[t][c] for c in chip_types) <= 1, f"one_chip_{t}"

        # Bench boost: bench_add[t][i] == play * (s - xi), linearised exactly
        # over binaries. The chain of implications below forces it to 1 when the
        # chip is on AND the player is in the squad but not the XI, and to 0
        # otherwise (no incentive to be 1, since pts > 0; and if pts < 0, bound
        # 0 keeps the objective from rewarding a benched negative scorer).
        if "bench_boost" in chip_types:
            for i in ids:
                ba = bench_add[(t, i)]
                prob += ba <= play[t]["bench_boost"], f"bba_ub1_{t}_{i}"
                prob += ba <= s[t][i] - xi[t][i], f"bba_ub2_{t}_{i}"
                prob += ba >= play[t]["bench_boost"] + s[t][i] - xi[t][i] - 1, \
                    f"bba_lb_{t}_{i}"

        # Triple captain: cap_add[t][i] == play * cap, and cap is already
        # <= xi (so the guardrails still gate the armband).
        if "triple_captain" in chip_types:
            for i in ids:
                ca = cap_add[(t, i)]
                prob += ca <= play[t]["triple_captain"], f"tca_ub1_{t}_{i}"
                prob += ca <= cap[t][i], f"tca_ub2_{t}_{i}"
                prob += ca >= play[t]["triple_captain"] + cap[t][i] - 1, \
                    f"tca_lb_{t}_{i}"

    # A co-optimised chip is a once-per-horizon asset. Spans every GW, so it
    # sits outside the per-GW loop. A chip already played this season simply
    # arrives absent from chip_types, so there is nothing to forbid here.
    for c in chip_types:
        prob += pulp.lpSum(play[t][c] for t in range(H)) <= 1, f"chip_once_{c}"
        # Period-1 chips expire after GW19. Without this, a horizon crossing
        # the boundary could schedule the P1 allocation in GW20+ and silently
        # waste it. (Period-2 calls pass chip_deadline_gw=None.)
        if chip_deadline_gw is not None:
            for t in range(H):
                if _gw_number(horizon_cols[t]) > chip_deadline_gw:
                    prob += play[t][c] == 0, f"chip_deadline_{c}_{t}"

    # ---- Solve ----
    solver = cbc_solver(msg=msg, time_limit=time_limit, log_path=log_path,
                        gap_rel=gap_rel)
    t0 = time.time()
    status_val = prob.solve(solver)
    solve_time = time.time() - t0
    status_str = honest_status(prob, status_val, solve_time, time_limit)

    if status_str not in ("Optimal", "Feasible"):
        # The one solve outcome a caller most needs to see is the one it cannot
        # recover from, so log it before bailing out.
        _log.warning("MILP %s after %.1fs (gap_rel=%s) — no usable solution",
                     status_str, solve_time, gap_rel)
        return status_str, 0, [], solve_time

    # ---- Extract results ----
    results = []
    for t in range(H):
        gc = horizon_cols[t]
        free_t0 = free_start and t == 0
        if free_t0:
            drops = [i for i in squad_set
                     if not (pulp.value(s[t][i]) and pulp.value(s[t][i]) > 0.5)]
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

        xi_ids = [i for i in ids if pulp.value(xi[t][i]) and pulp.value(xi[t][i]) > 0.5]
        xi_pts = sum(pts[i][gc] for i in xi_ids)
        cap_id = [i for i in ids if pulp.value(cap[t][i]) and pulp.value(cap[t][i]) > 0.5]
        cap_id = cap_id[0] if cap_id else xi_ids[0]
        xi_capt_pts = xi_pts + pts[cap_id][gc]
        sorted_xi = sorted(xi_ids, key=lambda i: pts[i][gc], reverse=True)
        # The VC is the armband's automatic fallback, so it has to clear the
        # same bar as the captain. Without this the second-highest scorer was
        # taken unconditionally — including a player the captain guardrails
        # had just rejected. Degrades to the old ordering when nobody in the
        # XI is eligible, matching the captain's graceful-degradation rule.
        _vc_pool = ([i for i in sorted_xi if _clears_guardrails(i)]
                    or sorted_xi)
        vc_id = next((i for i in _vc_pool if i != cap_id), None)
        squad_ids_gw = [i for i in ids if pulp.value(s[t][i]) and pulp.value(s[t][i]) > 0.5]
        bench_ids = [i for i in squad_ids_gw if i not in set(xi_ids)]

        def _row(eid):
            # p_play is the probability the player actually appears, taken from
            # the same xM the captain guardrails use (xM = 90 * P(plays), so
            # xM/90 recovers it). It drives the BENCH ORDER: FPL substitutes
            # in bench order, so the likeliest player to score must be Sub 1.
            # Ordered by position instead (the old behaviour), every defender
            # sat ahead of every forward regardless of who would play.
            _xm = xM_dict.get(eid) if xM_dict else None
            p_play = (float(_xm) / 90.0) if _xm is not None else None
            return {"id": eid, "name": name[eid],
                    "pos": POS_SHORT.get(pos[eid], "???"),
                    "pred": pts[eid][gc], "cost": cost[eid],
                    "p_play": p_play,
                    "captain": eid == cap_id,
                    "vice_captain": eid == vc_id}

        xi_list = sorted([_row(i) for i in xi_ids],
                         key=lambda r: (POS_NUM_ORDER.index(r["pos"]), -r["pred"]))
        # Bench order is a GAME RULE, not a display preference: the bench GK is
        # the fixed "Sub GK", then outfield subs come on in listed order. See
        # bench_order.py for why this is not sorted by position.
        bench_list = order_bench([_row(i) for i in bench_ids])

        gk = sum(1 for i in xi_ids if pos[i] == 1)
        df = sum(1 for i in xi_ids if pos[i] == 2)
        md = sum(1 for i in xi_ids if pos[i] == 3)
        fw = sum(1 for i in xi_ids if pos[i] == 4)

        # Points the chip ACTIVE THIS GW adds on top of xi_capt. Display only;
        # gated on chip_played so a GW with no chip never reports a chip gain.
        chip_played = next((c for c in chip_types
                            if pulp.value(play[t][c]) and pulp.value(play[t][c]) > 0.5),
                           None)
        chip_pts = 0.0
        if chip_played == "bench_boost":
            chip_pts = sum(pts[i][gc] for i in bench_ids)
        elif chip_played == "triple_captain":
            chip_pts = pts[cap_id][gc]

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
            "chip": chip_played,
            "chip_pts": round(chip_pts, 2),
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
    # Silent unless configure_logging() was called: solve_milp only returns
    # these numbers, so a long solve reports nothing until it is already over.
    _log.info("MILP %s in %.1fs (obj=%s, gap_rel=%s)", status_str, solve_time,
              obj_val, gap_rel)
    return status_str, obj_val, results, solve_time
