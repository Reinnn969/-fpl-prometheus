"""play_prob.py — P(minutes > 30) as a multiplier on the points prediction.

WHY THIS EXISTS
---------------
`data_loader.clean_merged_gw` drops every row with `minutes == 0` before
training. That is 59.5% of the historical data (82,761 of 139,039 rows), so the
production ensemble has literally never seen a player who does not play, yet at
serve time it scores the entire squad pool. The measured consequence on the
2025-26 test season:

    minutes band   predicted   actual
    1-15               2.17      1.20
    16-45              2.48      1.30
    46-60              2.68      1.61
    61-90              3.04      3.82

A 15-minute cameo is predicted at 2.17 against an actual 1.20, and the model
separates the bands by only 0.87 points while the truth differs by 2.62. That
compression is why ranking is weak: rho 0.3330.

Multiplying the regression by a learned P(plays > 30) fixes the ordering
without touching the 43-column regression contract:

    rho     0.3330 -> 0.3731   (+0.0504, 34 of 37 gameweeks improved)
    MAE     2.0312 -> 1.9976
    P@DEF   0.1162 -> 0.1324
    P@MID   0.1162 -> 0.1324

Validated on the 2024-25 season the model never trained on (+0.0188 rho), and
against a permuted-label control that fell back to baseline (0.3328), so the
gain comes from the labels and not from the multiplier's shape.

The final form is `y = p30 * (a * prod + b)`, a hurdle rather than a plain
product. The inner affine restores the level that the bare multiplier strips
off (calibrated mean 2.586 vs actual 2.987 on played rows), and because both
terms carry p30 it still returns exactly 0 for a player who does not play.
A plain affine map (a*x + b, intercept added unconditionally) was rejected:
it handed 1.03 points to every injured and benched player in the live pool.

SERVE PATH
----------
The classifier needs 5 columns the regression does not: rolling_3/5_avg_starts,
prev_starts, prev_played, prev_minutes. All are shift(1) reductions over
element-summary history, which `inference.build_player_features` already
fetches — and element-summary contains a row for EVERY gameweek including
0-minute ones, so the semantics match training exactly. No extra network call.

If the model or its metadata is missing, `apply` is a no-op and callers keep
the previous behaviour. A missing artifact must never break the weekly report.
"""

import json
import os

import numpy as np

_PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_MODEL_PATH = os.path.join(_PROJECT, "models", "play_prob_lgbm.txt")
_META_PATH = os.path.join(_PROJECT, "models", "play_prob_meta.json")

# Extra columns the classifier consumes beyond the 43 regression features.
# Built from element-summary history by `extra_history_features`.
EXTRA_COLS = [
    "rolling_3_avg_starts",
    "rolling_5_avg_starts",
    "prev_starts",
    "prev_played",
    "prev_minutes",
]

_cache = {}


def available():
    """True when both artifacts are present and loadable."""
    return os.path.exists(_MODEL_PATH) and os.path.exists(_META_PATH)


def load():
    """Load (booster, meta) once. Returns None when unavailable."""
    if "model" in _cache:
        return _cache["model"]
    if not available():
        _cache["model"] = None
        return None
    import lightgbm as lgb
    booster = lgb.Booster(model_file=_MODEL_PATH)
    with open(_META_PATH) as f:
        meta = json.load(f)
    _cache["model"] = (booster, meta)
    return _cache["model"]


def extra_history_features(hist):
    """The 5 stage-1 columns, computed from one player's history.

    `hist` is the element-summary `history` list, already filtered to rounds
    BEFORE the target gameweek. Bench rows must be INCLUDED — that is what
    makes the rolling minutes average honest, and it is what training saw.

    Mirrors the training reduction exactly:
        rolling_w = mean over the last w rows, shifted by one
        prev_*    = the value of the previous row
    Since `hist` is already truncated to prior rounds, the "shifted" window for
    the target GW is just the tail of `hist` — no extra shift needed here.
    """
    def _num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return 0.0

    minutes = [_num(h.get("minutes")) for h in hist]
    starts = [_num(h.get("starts")) for h in hist]

    def _tail_mean(series, w):
        if not series:
            return np.nan
        return float(np.mean(series[-w:]))

    def _prev(series):
        return float(series[-1]) if series else np.nan

    return {
        "rolling_3_avg_starts": _tail_mean(starts, 3),
        "rolling_5_avg_starts": _tail_mean(starts, 5),
        "prev_starts": _prev(starts),
        "prev_played": (float(minutes[-1] > 0) if minutes else np.nan),
        "prev_minutes": _prev(minutes),
    }


def extra_from_history(hist):
    """Alias used by the serve paths (kept for a readable call site)."""
    return extra_history_features(hist)


def probability(feature_rows):
    """P(minutes > 30) for a DataFrame of feature rows.

    `feature_rows` must carry the 43 regression columns plus EXTRA_COLS.
    Returns a numpy array of probabilities, or None when the model is missing.
    """
    loaded = load()
    if loaded is None:
        return None
    booster, meta = loaded
    cols = meta["features"]
    missing = [c for c in cols if c not in feature_rows.columns]
    if missing:
        # A partially-served row set is worse than no adjustment: filling
        # missing minutes history with 0 would tell the classifier every player
        # is a bench player and collapse the whole squad to ~0.
        print(f"  [play_prob] missing {len(missing)} feature(s) "
              f"({missing[:3]}...) — multiplier skipped")
        return None
    X = feature_rows[cols].astype(float)
    return booster.predict(X, num_iteration=meta.get("best_iteration"))


def apply(feature_rows, base_pred):
    """y = p30 * (slope * base_pred + intercept).

    The calibration is applied INSIDE the multiplier, so it is zero-preserving:
    a player who does not play scores exactly 0. That matters because the serve
    path scores the whole pool, not just the played rows the metric is measured
    on. A plain affine map (slope*x + intercept) was tried first and rejected —
    its intercept is paid by every player, so on the GW8 snapshot a player with
    `chance_of_playing_next_round = 0` still scored 1.03 points and 174 of 668
    players collapsed onto that floor. See exp09_calibration.py.

    The inner map still restores the level: on played rows the calibrated mean
    is 2.586 against an actual 2.987 (2.196 uncalibrated), which matters for
    every Bench Boost gain and every hit the planner prices.

    Returns (adjusted_pred, info) where info is a dict for logging, or
    (base_pred, None) when the model is unavailable.
    """
    p = probability(feature_rows)
    if p is None:
        return base_pred, None
    loaded = load()
    _, meta = loaded
    slope = meta["calibration"]["slope"]
    intercept = meta["calibration"]["intercept"]
    base = np.asarray(base_pred, dtype=float)
    adjusted = p * (slope * base + intercept)
    info = {"p_mean": float(np.mean(p)), "p_std": float(np.std(p)),
            "slope": slope, "intercept": intercept}
    return adjusted, info
