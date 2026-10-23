"""price_predictor.py — predict FPL price movement for the coming gameweek.

WHY THIS EXISTS
---------------
The MILP in `optimizer_engine.py` treats every player's price as constant
across the whole horizon. That is wrong in a way that costs real money: a
player you plan to buy in three weeks may be 0.4m more expensive by then, and a
player you already own may lose value while you are holding him. The solver
therefore happily commits to a plan whose budget is unachievable by the time it
is executed.

WHAT DRIVES A PRICE CHANGE
--------------------------
FPL moves prices on net transfers measured against ownership. A player with
400k net buys among 1M owners rises; the same 400k among 8M owners does not.
The predictive quantity is therefore

    r = (transfers_in - transfers_out) / selected

Fitted through the origin on 97,266 historical player-gameweek rows from
2022-23 to 2025-26 (rows with fewer than 1,000 owners excluded, round 1
excluded because it has no prior price):

    E[dprice | r > 0] = +0.4581 * r
    E[dprice | r < 0] = +0.9805 * r

`dprice` is in tenths of a million (FPL's native unit). Selling is roughly
twice as violent as buying at the same flow ratio, which matches how the game
feels: a mass exodus drops a price fast.

Out-of-sample on 2025-26, mean predicted vs actual dprice:

    r < 0   predicted -0.0462   actual -0.0757
    r > 0   predicted +0.0374   actual +0.0679
    corr 0.317

The model UNDER-predicts the magnitude but gets the sign and the ordering
right, which is what the MILP needs. It is deliberately not calibrated upward
to match the means: a single gameweek produces no change at all in 92% of
rows, so the conditional mean is dominated by "no change", and inflating the
estimate would over-penalise every transfer.

Re-fit with `python3 scripts/calibrate_price_predictor.py`; the constants
below must match its output.

SCOPE
-----
Prediction only — this module never writes a price. `cost_series` turns a
one-gameweek delta into the per-GW price vector the MILP consumes, clamped to
FPL's 4.0m floor.

No network call of its own: `predict_from_bootstrap` reads the same
bootstrap-static payload the rest of the pipeline already fetches.
"""

import numpy as np

# Fitted through the origin on 97,266 rows, 2022-23..2025-26.
# See scripts/calibrate_price_predictor.py for the reproducible fit.
SLOPE_RISE = 0.4581
SLOPE_FALL = 0.9805
CALIBRATION_ROWS = 97_266
CALIBRATION_SEASONS = ("2022-23", "2023-24", "2024-25", "2025-26")

# FPL prices are integers in tenths; a single gameweek realistically moves at
# most a couple of tenths. The clamp is a safety rail against a corrupt
# transfer count (the API has returned nonsense during outages), not a model
# parameter — nothing observed in four seasons came close to it.
MAX_DELTA = 0.6

# FPL's hard floor. No player is ever priced below 4.0m.
MIN_PRICE_M = 4.0

# Below this many owners the ratio is pure noise (one transfer moves it a lot),
# so treat the flow as uninformative rather than divide by a tiny number.
MIN_SELECTED = 1_000


def _num(v, default=0.0):
    """Coerce a possibly-string / None field to float. Never raises."""
    if v is None:
        return default
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if np.isfinite(f) else default


def predict_delta(transfers_in, transfers_out, selected):
    """E[price change next GW] in tenths of a million.

    Positive = expected rise, negative = expected fall. Returns 0.0 when the
    flow is uninformative (no ownership, balanced, or missing data) rather than
    guessing.
    """
    ti = _num(transfers_in)
    to = _num(transfers_out)
    sel = _num(selected)

    net = ti - to
    if net == 0.0:
        return 0.0
    if sel < MIN_SELECTED:
        # Unknown/negligible ownership: any ratio computed here is noise. The
        # safe answer is "no predicted move", not a wild extrapolation.
        return 0.0

    r = net / sel
    raw = (SLOPE_RISE * r) if net > 0 else (SLOPE_FALL * r)
    return float(np.clip(raw, -MAX_DELTA, MAX_DELTA))


def predict_from_bootstrap(bootstrap):
    """{element_id: predicted price delta} for every player in bootstrap.

    Reads `transfers_in_event` / `transfers_out_event` (this gameweek's flow)
    against `selected_by_percent` of the total player base. All three are
    coerced: the live API returns `selected_by_percent` as a STRING.
    """
    total_players = _num(bootstrap.get("total_players"))
    out = {}
    for el in bootstrap.get("elements", []):
        eid = el.get("id")
        if eid is None:
            continue
        try:
            pct = float(el.get("selected_by_percent") or 0.0)
        except (TypeError, ValueError):
            pct = 0.0
        selected = pct / 100.0 * total_players if total_players else 0.0
        out[eid] = predict_delta(el.get("transfers_in_event"),
                                 el.get("transfers_out_event"),
                                 selected)
    return out


def cost_series(now_cost_m, delta_per_gw, horizon):
    """Per-GW price vector for the MILP, in millions.

    `now_cost_m` is the current price in millions (FPL's now_cost / 10).
    `delta_per_gw` is the predicted change per gameweek in TENTHS, so it is
    converted here. The series starts at the current price for GW t=0, because
    a transfer made now is paid at today's price.

    Prices compound the predicted drift linearly and are floored at FPL's 4.0m
    minimum. The drift is applied at the START of each subsequent gameweek: a
    player bought at t=1 costs what he costs at t=1, not t=0.
    """
    if horizon <= 0:
        return []
    step_m = float(delta_per_gw) / 10.0
    series = []
    for t in range(horizon):
        price = float(now_cost_m) + step_m * t
        series.append(max(price, MIN_PRICE_M))
    return series


def summarize(deltas, names=None, top_n=5):
    """Human-readable preview: the biggest expected risers and fallers.

    Returns (risers, fallers), each a list of (element_id, name, delta) sorted
    by magnitude. `names` is an optional {element_id: web_name} map.
    """
    names = names or {}
    items = [(eid, names.get(eid, str(eid)), d) for eid, d in deltas.items()]
    risers = sorted([i for i in items if i[2] > 0], key=lambda x: -x[2])[:top_n]
    fallers = sorted([i for i in items if i[2] < 0], key=lambda x: x[2])[:top_n]
    return risers, fallers
