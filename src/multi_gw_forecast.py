"""
multi_gw_forecast.py — Multi-gameweek forecast: predict each player's FPL
points for the next 8 gameweeks WITHOUT any recursion.

Key idea (per the FPL Wildcard / fixture-swing use case):
  - Form is kept FIXED across the 8 target GWs. The rolling / season-to-date
    features are the SAME ones used for the single next-GW prediction (built
    from real history up to just before `next_gw`).
  - What varies between the 8 GWs is ONLY the fixture context:
    `opponent_team`, `was_home`, `opp_attack_strength`,
    `opp_defence_strength`, `fixture_difficulty`, and `round`.
  - Blank gameweeks (team has no fixture) -> 0 points that GW.
  - Double gameweeks (team has 2 fixtures) -> predict each fixture
    separately (opponent & home/away can differ) and SUM them.

Predictions use the existing Ridge + LightGBM ensemble.

Usage:
    python src/multi_gw_forecast.py [--gw N] [--horizon 8] [--models DIR]
"""

import os
import re
import sys
import glob
import argparse
import datetime as dt
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(__file__))
from inference import (
    _project_root,
    FPL_API,
    fetch_json,
    detect_next_gw,
    load_teams_map,
    ROLLING_SOURCE_COLS,
    get_inference_rolling_features,
    POSITION_LABELS,
    get_feature_columns,
    load_models,
    _posthoc_maps,
    chance_multiplier,
    player_selected_count,
    load_overrides_resolved,
)
from utils import season_end_gw
import play_prob  # P(minutes>30) multiplier; no-op when its artifacts are absent


def fetch_all_summaries(pids):
    """Fetch element-summary for every player id, in parallel. Returns
    {pid: {history: [...]}, ...}. Transient failures default to empty history."""
    cache = {}
    failed = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(fetch_json, f"{FPL_API}/element-summary/{pid}/"): pid
                for pid in pids}
        for fut in futs:
            pid = futs[fut]
            try:
                cache[pid] = fut.result()
            except Exception:
                cache[pid] = {"history": []}
                failed.append(pid)
    if failed:
        print(f"  WARNING: {len(failed)} players could not be fetched (empty history)")
    return cache


def build_base_features(bootstrap, next_gw, summaries):
    """
    Build the fixture-independent feature columns per player, computed ONCE
    from real history (rounds < next_gw). Identical across all 8 target GWs.
    Returns a DataFrame indexed by element_id with base feature columns plus
    display info (position num, value, name, team).
    """
    elements = {e["id"]: e for e in bootstrap["elements"]}
    teams_map = load_teams_map(bootstrap)

    rows = []
    for pid, player in elements.items():
        team_id = player["team"]
        if not team_id or player.get("removed"):
            continue
        summary = summaries.get(pid, {"history": []})
        hist = [h for h in summary.get("history", [])
                if (h.get("round") or 0) < next_gw]

        rc = {}
        for stat in ROLLING_SOURCE_COLS:
            rc[stat] = pd.to_numeric(
                pd.Series([h.get(stat, 0) or 0 for h in hist]),
                errors="coerce").fillna(0)

        feats = {}
        feats.update(get_inference_rolling_features(rc))
        n = len(hist)
        for stat in ROLLING_SOURCE_COLS:
            feats[f"std_avg_{stat}"] = rc[stat].mean() if n > 0 else np.nan
        if n > 0:
            last_pts = hist[-1].get("total_points", 0) or 0
            r3 = feats.get("rolling_3_avg_total_points", np.nan)
            feats["points_vs_rolling3"] = last_pts - (r3 if not pd.isna(r3) else last_pts)
        else:
            feats["points_vs_rolling3"] = np.nan

        # ---- Differential features ----
        r3_xg = feats.get("rolling_3_avg_expected_goals", 0) or 0
        r3_xa = feats.get("rolling_3_avg_expected_assists", 0) or 0
        r3_pts = feats.get("rolling_3_avg_total_points", 0) or 0
        r5_pts = feats.get("rolling_5_avg_total_points", 0) or 0
        sel = player_selected_count(player, bootstrap.get("total_players"))

        feats["xg_xa_ownership_ratio"] = (r3_xg + r3_xa) / (sel + 1.0)
        feats["short_form_trend"] = r3_pts - r5_pts
        feats["differential_index"] = (r3_pts + 1.0) / (sel + 1.0) * 1000.0

        # ---- Transfer Velocity ----
        t_in = player.get("transfers_in_event", 0) or 0
        t_out = player.get("transfers_out_event", 0) or 0
        feats["transfer_velocity"] = t_out / (t_in + 1.0)

        # ---- Minutes-history features for the play-probability model ----
        # Same five columns the single-GW serve path builds, from the same
        # element-summary history (bench rows included).
        feats.update(play_prob.extra_history_features(hist))

        rows.append({
            "element_id": pid,
            "position": player.get("element_type"),  # already numeric 1-4
            "value": player.get("now_cost", 0),
            "name": player.get("web_name"),
"team_name": teams_map[team_id]["name"] if team_id in teams_map else None,
        "team_id": team_id,
        **feats,
        })
    return pd.DataFrame(rows)


# DGW handling. A double gameweek player cannot return twice a full match's
# worth: 180 raw minutes collapse to a realistic ~150, and the second of the
# two matches is played fatigued.
#
# The forecast predicts POINTS, not minutes, so there is no literal minute
# count to cap. Both constants are derived from the same minute model so they
# cannot contradict each other: a full match is 90 minutes, a fatigued second
# fixture is worth ~60, and the whole double is capped at ~150 of the 180
# nominal minutes.
DGW_SECOND_FIXTURE_MINUTES = 60.0
DGW_MAX_MINUTES = 150.0
FULL_MATCH_MINUTES = 90.0

# 0.667 — the second fixture's share of a full match.
DGW_SECOND_FIXTURE_DECAY = DGW_SECOND_FIXTURE_MINUTES / FULL_MATCH_MINUTES
# 1.667 — the most a double can be worth, measured in full matches.
DGW_MINUTE_SATURATION = DGW_MAX_MINUTES / FULL_MATCH_MINUTES


def combine_fixture_predictions(y_ens, element_ids):
    """
    Collapse per-(player, fixture) predictions into one prediction per player.

    Single-fixture players pass through unchanged. Double-gameweek players get
    their later fixture discounted (fatigue) and the sum capped at
    DGW_MINUTE_SATURATION x their best single-fixture prediction, which is the
    points-space stand-in for the ~150-minute saturation cap.

    `y_ens` and `element_ids` are aligned arrays in fixture order; fixtures for
    one player must be contiguous with the first fixture first.

    The cap is an UPPER bound, so it must never move a value DOWN when `best`
    is negative: `best * 1.667` is then SMALLER than `best`, and a plain
    `.clip(upper=...)` would push a single-fixture player's prediction away
    from its model output (Chilwell: -0.297 -> -0.495, a 0.6x shrink that made
    the single-GW serve and this forecast disagree). Multiplying only when
    `best > 0` keeps the cap a saturation limit and leaves the negative
    branch — and every single-fixture player — untouched.
    """
    s = pd.Series(np.asarray(y_ens, dtype=float), index=np.asarray(element_ids))
    grouped = s.groupby(level=0)
    order = grouped.cumcount()
    decayed = s.to_numpy() * np.where(order.to_numpy() > 0,
                                      DGW_SECOND_FIXTURE_DECAY, 1.0)
    d = pd.Series(decayed, index=s.index)
    total = d.groupby(level=0).sum()
    best = d.groupby(level=0).max()
    # Saturation only scales the cap upward from a POSITIVE best. With a
    # non-positive best the ceiling is `best` itself, so the cap can only
    # shrink a genuine double and never re-scores a single fixture.
    upper = best.where(best <= 0, best * DGW_MINUTE_SATURATION)
    return total.clip(upper=upper)


# ---- Availability across the horizon -------------------------------------
# `chance_of_playing_next_round` answers a one-gameweek question, so it cannot
# say anything about GW+2. The API does not publish a per-gameweek probability,
# but it does publish two things that survive further out: the player's status
# and, for roughly a tenth of unavailable players, the club's own return date
# in `news`. This guard reads those.
_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun",
     "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}

# "Hamstring injury - Expected back 1 Nov" / "Suspended until 31 Oct".
# The API never includes a year.
_RETURN_RE = re.compile(
    r"(?:expected back|suspended until)\s+(\d{1,2})\s+([A-Za-z]{3})", re.I)

# A date this far in the past is read as next year rather than as stale news:
# a January note seen in October means January of NEXT year. Anything closer
# than this is a return date that has simply passed, and the player is back.
_STALE_DAYS = 30

# Statuses that mean "cannot play". `d` is deliberately absent: a doubtful
# player is a real option and the next-GW multiplier already prices him.
_HARD_OUT = {"i", "s", "u"}


def parse_expected_return(news, today):
    """The date inside a `news` note, or None when it names no usable date.

    Returns the raw date the note mentions, with the year inferred: the API
    omits it, and reading "2 Jan" literally in October would place the return
    nine months in the past — turning an injury into an availability.
    """
    if not news:
        return None
    m = _RETURN_RE.search(str(news))
    if not m:
        return None
    day = int(m.group(1))
    month = _MONTHS.get(m.group(2).lower()[:3])
    if not month:
        return None
    try:
        when = dt.date(today.year, month, day)
    except ValueError:
        return None
    if (today - when).days > _STALE_DAYS:
        try:
            when = dt.date(today.year + 1, month, day)
        except ValueError:
            return None
    return when


def _deadline_dates(bootstrap):
    """{gw_number: deadline date}, or {} when the snapshot carries no events."""
    out = {}
    for e in bootstrap.get("events") or []:
        raw = e.get("deadline_time")
        if not raw:
            continue
        try:
            out[int(e["id"])] = dt.date.fromisoformat(str(raw)[:10])
        except (KeyError, TypeError, ValueError):
            continue
    return out


def availability_mask(bootstrap, gws):
    """{gw: {element_id: 1.0 | 0.0}} — is this player available that week?

    Rules, all of them driven by what the API actually says:
      * status `u` (transferred/unavailable)  -> out for the whole horizon.
      * status `i`/`s` with no parseable date -> out for the whole horizon.
      * status `i` with "Expected back D"     -> available from the first
        deadline on or after D.
      * status `s` with "Suspended until D"   -> available only AFTER D. The
        note names the last match missed, not the first one back, so the same
        date means the opposite of an injury note.
      * anything else                          -> available.

    Without an event calendar there is no way to compare dates, so a dated
    return is treated like an undated one rather than handed a free pass.

    Deadline dates are used as the comparison point, which is the right
    convention for planning: a transfer must be made before the deadline, so
    a player who returns after it is not a plan asset for that week.
    """
    deadlines = _deadline_dates(bootstrap)
    # Anchor the year inference on the FIRST deadline being planned for, not
    # on the wall clock: the forecast is always built just before that
    # deadline, and using the clock would make the result depend on when the
    # test (or the operator) happened to run it.
    anchor = min((deadlines[gw] for gw in gws if gw in deadlines), default=None)

    mask = {gw: {} for gw in gws}
    for e in bootstrap.get("elements") or []:
        try:
            pid = int(e["id"])
        except (KeyError, TypeError, ValueError):
            continue
        status = e.get("status") or "a"
        if status not in _HARD_OUT:
            for gw in gws:
                mask[gw][pid] = 1.0
            continue

        back = None
        if status != "u" and anchor is not None:
            back = parse_expected_return(e.get("news"), anchor)

        for gw in gws:
            if back is None:
                mask[gw][pid] = 0.0
                continue
            dl = deadlines.get(gw)
            if dl is None:
                mask[gw][pid] = 0.0
            elif status == "s":
                mask[gw][pid] = 1.0 if dl > back else 0.0
            else:
                mask[gw][pid] = 1.0 if dl >= back else 0.0
    return mask


def apply_availability_guard(gw_vectors, bootstrap, gws):
    """Zero the prediction of anyone ruled out for a given gameweek.

    `chance_of_playing_next_round` only reaches GW+0. This closes the rest of
    the horizon so an injured player cannot rank into the pool on the strength
    of columns that were never discounted.
    """
    mask = availability_mask(bootstrap, gws)
    out = dict(gw_vectors)
    for gw in gws:
        vec = out.get(gw)
        if vec is None:
            continue
        keep = pd.Series(
            [mask[gw].get(int(pid), 1.0) for pid in vec.index],
            index=vec.index, dtype=float).fillna(1.0)
        out[gw] = vec * keep
    return out


STRENGTH_COLS = {
    "strength_attack_home", "strength_attack_away",
    "strength_defence_home", "strength_defence_away",
    "strength_overall_home", "strength_overall_away",
}


def load_team_strengths(raw_dir=None, bootstrap=None):
    """See inference.load_team_strengths. With `bootstrap`, returns the live
    team-id keyed lookup matched BY NAME (promoted/new teams calibrated on the
    model's 4-digit scale); without it, the legacy raw id-keyed map."""
    if bootstrap is not None:
        from inference import load_team_strengths as _inference_load
        return _inference_load(raw_dir=raw_dir, bootstrap=bootstrap)
    if raw_dir is None:
        raw_dir = os.path.join(_project_root(), "data", "raw")
    seasons = sorted(glob.glob(os.path.join(raw_dir, "????-??")))
    for season_dir in reversed(seasons):
        path = os.path.join(season_dir, "teams.csv")
        if not os.path.exists(path):
            continue
        t = pd.read_csv(path)
        keep = ["id"] + [c for c in STRENGTH_COLS if c in t.columns]
        t = t[keep]
        if "id" not in t.columns or t.empty:
            continue
        # require real (non-zero) attack/defence ratings in this season
        if "strength_attack_home" in t.columns and \
                (t["strength_attack_home"].fillna(0) != 0).sum() > 0:
            print(f"  Team-strength source: {path}")
            return t.set_index("id").to_dict("index")
    print("  WARNING: no historical teams.csv with real attack/defence ratings "
          "found — opponent strength features will stay NaN/0.", file=sys.stderr)
    return {}


def build_forecast_rows(base, fixtures_df, target_gw, strength_lookup):
    """
    For a single target GW, produce one row per (player, fixture). Blank GWs
    (0 fixtures) contribute no rows (caller assigns 0). Double GWs produce two
    rows with their own context.
    Returns DataFrame with rows plus a 'n_fixtures' count per player.
    """
    team_fixtures = {}
    for _, f in fixtures_df.iterrows():
        team_fixtures.setdefault(f["team_h"], []).append(("h", f))
        team_fixtures.setdefault(f["team_a"], []).append(("a", f))

    rows = []
    for _, p in base.iterrows():
        tid = int(p["team_id"])
        fx = team_fixtures.get(tid, [])
        for side, f in fx:
            if side == "h":
                is_home, opp = True, f["team_a"]
                ak, dk, ok = "strength_attack_away", "strength_defence_away", "strength_overall_away"
            else:
                is_home, opp = False, f["team_h"]
                ak, dk, ok = "strength_attack_home", "strength_defence_home", "strength_overall_home"
            t = strength_lookup.get(opp, {})
            rows.append({
                "element_id": p["element_id"],
                "round": target_gw,
                "opponent_team": opp if opp else np.nan,
                "was_home": 1 if is_home else 0,
                "opp_attack_strength": t.get(ak, np.nan),
                "opp_defence_strength": t.get(dk, np.nan),
                "fixture_difficulty": t.get(ok, np.nan),
            })
    rdf = pd.DataFrame(rows)

    if rdf.empty:
        # no fixtures at all this GW -> every player blank
        out = base[["element_id", "position", "value"]].copy()
        out["round"] = target_gw
        out["opponent_team"] = np.nan
        out["was_home"] = np.nan
        out["opp_attack_strength"] = np.nan
        out["opp_defence_strength"] = np.nan
        out["fixture_difficulty"] = np.nan
        return out, pd.Series(0, index=base["element_id"])

    # merge base (fixture-independent, incl. position/value/rolling) onto rows
    base_merge = base[["element_id", "position", "value"] +
                      [c for c in get_feature_columns()
                       if c not in {"opponent_team", "round", "was_home",
                                    "opp_attack_strength", "opp_defence_strength",
                                    "fixture_difficulty"} and c not in
                       {"position", "value"}]]
    merged = rdf.merge(base_merge, on="element_id", how="left")
    merged = merged[["element_id"] + get_feature_columns()]
    n_fixtures = rdf.groupby("element_id").size()
    return merged, n_fixtures


def generate_forecast(bootstrap, fixtures_raw, next_gw, horizon,
                      models_dir=None, summaries=None, processed_dir=None):
    """
    Build a FRESH multi-GW forecast straight from the latest live data and
    save it as forecast_gw{next_gw}_to_gw{...}.csv.

    Single source of truth for the whole weekly report: transfer plan, chip
    timing and squad analysis all consume THIS snapshot, so a report can never
    mix a stale forecast file with newer single-GW predictions again.

    `summaries` may be a pre-fetched {pid: element-summary} dict; when given,
    no network is spent (weekly_report fetches history once and shares it).

    Returns (out, save_path): the wide forecast DataFrame and saved path.
    """
    if models_dir is None:
        models_dir = os.path.join(_project_root(), "models")
    if processed_dir is None:
        processed_dir = os.path.join(_project_root(), "data", "processed")

    # Never build a column past the final gameweek of the season. A horizon
    # that runs off the end (e.g. GW36 with --horizon 4) would otherwise emit a
    # phantom `gw39` whose fixture list is empty; build_forecast_rows returns a
    # 9-column frame for it, and the KeyError surfaces far downstream. Clamp
    # here and say so, rather than producing a file nobody can load.
    season_end = season_end_gw(bootstrap)
    if horizon is None or horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon!r}")
    requested = horizon
    horizon = min(horizon, max(season_end - next_gw + 1, 1))
    if horizon < requested:
        print(f"  [WARN] horizon {requested} runs past GW{season_end}; "
              f"clamped to {horizon}")

    gw_list = list(range(next_gw, next_gw + horizon))
    print(f"Regenerating FRESH forecast GW{next_gw} -> GW{next_gw + horizon - 1} "
          f"({horizon} gameweeks)")
    fixtures_all = pd.DataFrame(fixtures_raw)

    teams_map = load_teams_map(bootstrap)
    elements = {e["id"]: e for e in bootstrap["elements"]}
    pids = [pid for pid, p in elements.items() if p["team"] and not p.get("removed")]

    # Real opponent-strength ratings for the fixture context features (the live
    # API leaves attack/defence at 0, so fall back to the historical teams.csv).
    # Keyed by LIVE team id, matched BY NAME (promoted/new teams calibrated on
    # the model's 4-digit scale) — never by stale historical team ids.
    strength_lookup = load_team_strengths(bootstrap=bootstrap)

    if summaries is None:
        print(f"Pre-fetching element-summary for {len(pids)} players ...")
        summaries = fetch_all_summaries(pids)

    print("Building base (form) features ...")
    base = build_base_features(bootstrap, next_gw, summaries)
    print(f"  {len(base)} players")

    print("Loading models ...")
    ridge, lgb_predict = load_models(models_dir)

    # Per-GW predictions, stored as {gw: Series(element_id -> pred)}
    gw_vectors = {}
    for g in gw_list:
        gfx = fixtures_all[fixtures_all["event"] == g]
        rows_df, n_fix = build_forecast_rows(base, gfx, g, strength_lookup)

        # players with NO row get 0 (blank GW); players with 2 rows get sum
        avail_ids = base["element_id"].values
        preds = pd.Series(0.0, index=avail_ids)

        if "opponent_team" in rows_df.columns and not rows_df.empty:
            X = rows_df[get_feature_columns()]
            y_ridge = ridge.predict(X)
            y_lgbm = lgb_predict(X)
            y_ens = 0.5 * y_ridge + 0.5 * y_lgbm
            fpred = combine_fixture_predictions(y_ens, rows_df["element_id"].values)

            # ---- PLAY PROBABILITY (P(minutes > 30)) ----
            # The same multiplier the single-GW path applies (inference.
            # run_prediction), and for the same reason: the regression is
            # trained only on played rows (data_loader drops the 59.5% that are
            # 0-minute), so it scores a 15-minute cameo at 2.17 against an
            # actual 1.20. Multiplying by P(minutes > 30) restores the ordering
            # without touching the 43-column regression contract.
            #
            # The classifier's own inputs are built here, per fixture, by
            # joining `base`'s five minutes-history columns onto the row set.
            # They are deliberately NOT added to `build_forecast_rows`'s
            # output: that frame must stay exactly [element_id] +
            # get_feature_columns(), and the parity pre-flight enforces it.
            #
            # Applied to the COLLAPSED per-player value, once per gameweek, so
            # the level correction is not paid twice for a double gameweek.
            # `p` is the fixture-averaged probability: a DGW player with one
            # easy and one hard fixture gets the mean, which is the only
            # reading that keeps one player on one scale.
            if play_prob.available() and all(
                    c in base.columns for c in play_prob.EXTRA_COLS):
                stage1 = rows_df.merge(
                    base[["element_id"] + list(play_prob.EXTRA_COLS)],
                    on="element_id", how="left")
                p_fix = play_prob.probability(stage1)
                if p_fix is not None:
                    p_series = pd.Series(p_fix, index=rows_df["element_id"].values)
                    p_player = p_series.groupby(level=0).mean()
                    _, _pp_meta = play_prob.load()
                    _slope = _pp_meta["calibration"]["slope"]
                    _intercept = _pp_meta["calibration"]["intercept"]
                    fpred = fpred.copy()
                    common = fpred.index.intersection(p_player.index)
                    _p = p_player.loc[common]
                    # zero-preserving hurdle: p * (a*base + b)
                    fpred.loc[common] = _p * (_slope * fpred.loc[common]
                                              + _intercept)
                    if g == next_gw:
                        print(f"  Play-probability multiplier applied "
                              f"(mean p={_p.mean():.3f}, "
                              f"calibration {_slope:.3f}x+{_intercept:.3f})")

            preds = preds.add(fpred, fill_value=0.0)
        gw_vectors[g] = preds

    # ---- POST-HOC: chance_of_playing_next_round (live-snapshot only) ----
    # Applies to the NEXT GW only; None or >=100 -> no change. These fields
    # are NOT historical training features (see README "Post-hoc live
    # adjustments").
    chance, penalty, freekick = _posthoc_maps(bootstrap)
    next_v = gw_vectors[next_gw]
    mult = pd.Series(
        [chance_multiplier(chance.get(int(pid))) for pid in next_v.index],
        index=next_v.index).fillna(1.0)
    gw_vectors[next_gw] = next_v * mult

    # ---- POST-HOC: availability across the REST of the horizon ----
    # The multiplier above answers a one-week question, so GW+1 onward used to
    # carry a full, undiscounted prediction for players the API had already
    # ruled out — Saka scored 0.00 for GW8 and 5.26 for GW9, and was named
    # vice-captain. This zeroes the weeks a player is known to miss; it never
    # touches a `d` player (that is the multiplier's job) and never touches a
    # positive prediction belonging to someone fit.
    gw_vectors = apply_availability_guard(gw_vectors, bootstrap, gw_list)

    # ---- Wide table ----
    out = base[["element_id", "name", "position", "team_name", "value"]].copy()
    out = out.rename(columns={"team_name": "team"})
    for g in gw_list:
        out[f"gw{g}"] = out["element_id"].map(gw_vectors[g])
    out["penalty_taker"] = out["element_id"].map(penalty)
    out["freekick_taker"] = out["element_id"].map(freekick)
    out["chance_pct"] = out["element_id"].map(chance)

    # ---- SYSTEM OVERRIDES (Expected Minutes xM) ----
    # Per-ROW error isolation, and the row is only written AFTER its ratio is
    # known-good. The previous version multiplied `out.at[i, ...] *= ratio`
    # inside the loop, so a malformed entry raised halfway through and left the
    # forecast PARTIALLY overridden — worse than dropping the override, because
    # the surviving file looks valid and nothing marks which rows were scaled.
    #
    # Keyed by ELEMENT ID: `name` is `web_name`, which is not unique (18
    # duplicate names live on 2026-10-22), so a name-keyed lookup scaled every
    # namesake of an override target.
    by_id, ambiguous = load_overrides_resolved(bootstrap)
    if by_id:
        applied, rejected = 0, []
        for i, row in out.iterrows():
            ov = by_id.get(int(row["element_id"]))
            if ov is None:
                continue
            try:
                ratio = float(ov.get("xM", 90.0)) / 90.0
            except (TypeError, ValueError, AttributeError) as e:
                rejected.append(f"{row['name']} ({e})")
                continue
            for g in gw_list:
                out.at[i, f"gw{g}"] = out.at[i, f"gw{g}"] * ratio
            applied += 1
        print(f"  Applied system overrides from data/overrides.json "
              f"({applied} player(s))")
        if rejected:
            print("  WARNING: ignored malformed override entries: "
                  + "; ".join(rejected))
    for name, ids in ambiguous:
        print(f"  WARNING: override {name!r} is ambiguous — {len(ids)} players "
              f"share that web_name (ids {ids}); entry skipped. Add "
              f"\"id\": <element_id> to target one of them.")

    # ---- Price-change projections (live bootstrap element fields) ----
    # cost_change_event/fall = per-GW delta in 0.1 units; price_change_percent
    # and price_change_hourly_rate come from the live API's price-change model
    # and are used by the transfer planner as a de-facto transfer-planner cost
    # (buy before a projected rise to avoid losing 0.05m buying power).
    _el = {e["id"]: e for e in bootstrap["elements"]}
    for _col in ("cost_change_event", "cost_change_event_fall",
                 "cost_change_start", "cost_change_start_fall",
                 "transfers_in_event", "transfers_out_event",
                 "price_change_percent", "price_change_hourly_rate",
                 "price_change_projections"):
        out[_col] = out["element_id"].map(
            lambda i, c=_col: _el.get(i, {}).get(c, 0))
    gw_cols = [f"gw{g}" for g in gw_list]
    out["total_8gw"] = out[gw_cols].sum(axis=1)
    out = out.sort_values("total_8gw", ascending=False).reset_index(drop=True)

    os.makedirs(processed_dir, exist_ok=True)
    save_path = os.path.join(processed_dir,
                             f"forecast_gw{next_gw}_to_gw{next_gw+horizon-1}.csv")
    out.to_csv(save_path, index=False)
    print(f"Saved FRESH forecast to {save_path}")
    return out, save_path


def main():
    parser = argparse.ArgumentParser(description="Multi-GW (8) forecast.")
    parser.add_argument("--gw", type=int, default=None,
                        help="Override the start (next) gameweek (auto if omitted).")
    parser.add_argument("--horizon", type=int, default=8,
                        help="Number of gameweeks to forecast (default 8).")
    parser.add_argument("--models", default=None,
                        help="Directory containing trained models.")
    parser.add_argument("--top", type=int, default=15,
                        help="Number of top players to print (default 15).")
    args = parser.parse_args()

    models_dir = args.models or os.path.join(_project_root(), "models")

    print("Fetching FPL bootstrap-static ...")
    bootstrap = fetch_json(f"{FPL_API}/bootstrap-static/")
    print("Fetching FPL fixtures ...")
    fixtures_raw = fetch_json(f"{FPL_API}/fixtures/")
    fixtures_all = pd.DataFrame(fixtures_raw)

    next_gw = args.gw if args.gw else detect_next_gw(bootstrap)
    if next_gw is None:
        print("ERROR: could not detect next gameweek.", file=sys.stderr)
        sys.exit(1)
    horizon = args.horizon

    out, save_path = generate_forecast(bootstrap, fixtures_raw, next_gw, horizon,
                                       models_dir=models_dir)

    # ---- Print top N with per-GW breakdown ----
    topn = args.top
    print("\n" + "=" * 120)
    print(f"TOP {topn} FORECAST - GW{next_gw} to GW{next_gw+horizon-1} "
          f"(total_8gw, Ensemble)")
    print("=" * 120)
    disp = out.head(topn).copy()
    disp["position"] = disp["position"].map(POSITION_LABELS)
    disp["price_m"] = disp["value"] / 10.0
    gw_cols = [f"gw{g}" for g in range(next_gw, next_gw + horizon)]
    show = disp[["name", "position", "team", "price_m"] + gw_cols + ["total_8gw"]].copy()
    for c in gw_cols + ["total_8gw"]:
        show[c] = show[c].round(2)
    show["price_m"] = show["price_m"].round(1)
    print(show.to_string(index=False))

    print("\n(0.00 = blank gameweek for that team; a GW column may exceed a")
    print(" single player's typical score where the team has a DOUBLE gameweek,")
    print(" since both fixtures are summed.)")


if __name__ == "__main__":
    main()
