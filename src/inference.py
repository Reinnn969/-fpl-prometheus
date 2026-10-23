"""
inference.py — Predict FPL points for the next gameweek using live API data.

Flow:
1. Auto-detect the next gameweek from the FPL bootstrap-static API.
   (Prefers the event flagged is_next=true; falls back to is_current if the
    season has started but no upcoming GW is flagged, and to the last event
    with a future deadline otherwise.)
2. Fetch fixtures for that GW, and per-player season history
   (element-summary) to build rolling/season-to-date features.
3. Build the EXACT same feature vector as used in training (feature_engine).
4. Load the two trained models (Ridge + LightGBM) and predict.
5. Output the ENSEMBLE prediction (mean of both), sorted desc, with
   position, price, team, opponent, home/away.

Usage:
    python src/inference.py [--gw N] [--top N] [--model-path DIR]
"""

import os
import sys
import glob
import argparse
import numpy as np
import pandas as pd
import joblib
from concurrent.futures import ThreadPoolExecutor
import lightgbm as lgb

from dashboard_style import DASHBOARD_CSS

DASHBOARD_EXTRA = """
    .filters { display: flex; flex-wrap: wrap; gap: 10px; align-items: flex-end; }
    .filters label { font-size: 12px; display: block; margin-bottom: 2px; color: var(--muted); }
    .filters select, .filters input, .filters button {
      font-size: 16px; padding: 8px; border: 1px solid var(--border);
      border-radius: 8px; background: var(--input-bg); color: var(--text);
    }
    .filters .field { display: flex; flex-direction: column; }
    .filters .price { display: flex; gap: 6px; align-items: flex-end; }
    .filters button { background: var(--accent); color: var(--accent-text); border: none; cursor: pointer; font-weight: 600; }
    .filters button.ghost { background: var(--setp); color: var(--pill-text); }
    #count { font-size: 13px; color: var(--muted); margin: 8px 2px 8px 0; }
    .table-wrap { overflow-x: auto; -webkit-overflow-scrolling: touch; }
    table { min-width: 640px; }
    th { cursor: pointer; user-select: none; }
    th .arrow { font-size: 11px; color: var(--muted); }
    input::placeholder { color: var(--muted); opacity: .8; }
"""

# ---------------------------------------------------------------------------
# Feature definitions must MATCH training (see feature_engine.py).
# ---------------------------------------------------------------------------
# Rolling source columns / windows / per-column ceilings and the rolling
# feature helper all come from feature_engine — the training path. Imported
# rather than re-declared so serving is IDENTICAL to training by construction;
# a copied table here is one more thing that can drift (get_feature_columns
# below builds the schema from this same ordered list).
from feature_engine import (  # noqa: E402
    ROLLING_SOURCE_COLS,
    ROLLING_WINDOWS,
    get_inference_rolling_features,
)

# Categorical position mapping
POS_MAP = {"GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}

FPL_API = "https://fantasy.premierleague.com/api"

# Numeric element_type -> clear position labels
POSITION_LABELS = {1: "GOALKEEPER", 2: "DEFENDER", 3: "MIDFIELDER", 4: "FORWARD"}
POSITION_ORDER = [1, 2, 3, 4]


def _project_root():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


from utils import fetch_json  # single impl (dedupe: identical copy was in utils.py)
import play_prob  # P(minutes>30) multiplier; no-op when its artifacts are absent

play_prob_extra_from_history = play_prob.extra_history_features


def audit_overrides(bootstrap, min_starts=3, min_minutes=270):
    """Flag `data/overrides.json` entries that CONTRADICT the live API.

    The overrides file is hand-maintained and `update_overrides` only ever
    MERGES (`current.update(...)`), while `fetch_fpl_news` feeds the parser
    only players that still carry a non-empty `news` string. A player who
    recovers therefore stops appearing in the parser's input and his old
    entry is never revised or deleted — it just sits there pinning xM to 0.

    That is not hypothetical: "ajer" carried `{"xM": 0, "status": "benched"}`
    from 19 Oct while the live API had him available, 7/7 starts, 630
    minutes. The xM=0 multiplied every one of his 12 GW predictions to 0.00,
    which dropped him to the bench and made the solver spend a free transfer
    selling a fully-fit starter.

    Returns a list of dicts describing each contradiction. An override is
    "stale" when it suppresses a player the API says is available and who has
    demonstrably been starting.
    """
    import json as _json
    path = os.path.join(_project_root(), "data", "overrides.json")
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r") as f:
            overrides = _json.load(f)
    except Exception:
        return []

    by_name, by_id = {}, {}
    for e in bootstrap.get("elements") or []:
        by_name.setdefault(str(e.get("web_name", "")).lower(), []).append(e)
        by_id[int(e["id"])] = e

    stale = []
    for name, ov in overrides.items():
        if not isinstance(ov, dict):
            stale.append({"name": name, "reason":
                          f"entry is {type(ov).__name__}, expected an object",
                          "override": ov})
            continue
        # A non-numeric xM can never be applied; the prediction path now skips
        # it per-player, but it should be surfaced here rather than sitting in
        # the file looking authoritative.
        if "xM" in ov:
            try:
                float(ov["xM"])
            except (TypeError, ValueError):
                stale.append({"name": name, "reason":
                              f"xM={ov['xM']!r} is not a number — entry "
                              "cannot be applied", "override": ov})
                continue
        # An entry may pin its target with "id" — the only unambiguous form,
        # and the one new entries should use.
        if "id" in ov:
            try:
                el = by_id.get(int(ov["id"]))
            except (TypeError, ValueError):
                el = None
            if el is None:
                stale.append({"name": name, "reason":
                              f"id={ov['id']!r} is not in the live API pool",
                              "override": ov})
                continue
        else:
            matches = by_name.get(str(name).lower(), [])
            if not matches:
                stale.append({"name": name,
                              "reason": "not in the live API pool",
                              "override": ov})
                continue
            if len(matches) > 1:
                # Applying it to all of them (old behaviour) corrupts the
                # namesake; applying it to one is a coin flip. Make the author
                # disambiguate with "id".
                stale.append({"name": name, "reason": (
                    f"{len(matches)} players share this web_name (ids "
                    f"{[int(m['id']) for m in matches]}) — add \"id\": "
                    f"<element_id> to target one"), "override": ov})
                continue
            el = matches[0]
        xm = ov.get("xM")
        api_status = el.get("status", "a")
        starts = int(el.get("starts") or 0)
        minutes = int(el.get("minutes") or 0)
        suppressed = (xm is not None and float(xm) <= 0.0) or \
                     (str(ov.get("status", "")).lower() in
                      ("injured", "i", "benched", "unavailable", "suspended"))
        if suppressed and api_status == "a" and \
                starts >= min_starts and minutes >= min_minutes:
            stale.append({
                "name": name, "reason": (
                    f"override suppresses him (xM={xm}, status="
                    f"{ov.get('status')!r}) but the API has him available "
                    f"with {starts} starts / {minutes} minutes"),
                "override": ov, "api_status": api_status,
                "starts": starts, "minutes": minutes})
    return stale


def load_overrides_resolved(bootstrap, path=None):
    """Resolve `data/overrides.json` to a map keyed by ELEMENT ID.

    The file is hand-written and keyed by lowercased `web_name`, but web_name
    is not unique: the live bootstrap contains 18 duplicated names, and three
    of those pairs are both real assets (Henderson 101/198, Martinez 28/419,
    Thomas 173/642 — all >= 270 minutes). Matching on the name alone therefore
    applies one entry to EVERY player who shares it: a single
    `"martinez": {"xM": 0}` zeroed both the Chelsea and the Man Utd Martinez.

    Resolution rules, in order:
      1. An entry carrying `"id": <element_id>` targets exactly that player.
         This is the unambiguous form and is what new entries should use.
      2. Otherwise the lowercased name is matched. If exactly one player in
         the live bootstrap has that name, it applies to him.
      3. If the name matches several players, the entry is AMBIGUOUS and is
         dropped — reported in `ambiguous` so the caller can warn. Applying it
         to all of them (the old behaviour) is a silent corruption; applying it
         to whichever happens to be last in the list is a coin flip.

    Returns (by_id, ambiguous) where by_id maps element_id -> override dict and
    ambiguous is a list of (name, [candidate element_ids]).
    """
    import json as _json
    if path is None:
        path = os.path.join(_project_root(), "data", "overrides.json")
    if not os.path.exists(path):
        return {}, []
    try:
        with open(path, "r") as f:
            raw = _json.load(f)
    except Exception as e:
        print(f"  WARNING: could not read {path}: {e}")
        return {}, []
    if not isinstance(raw, dict):
        print(f"  WARNING: {path} must be a JSON object; ignoring it")
        return {}, []

    by_name = {}
    for e in bootstrap.get("elements") or []:
        by_name.setdefault(str(e.get("web_name", "")).lower(), []).append(e)

    by_id, ambiguous = {}, []
    for key, ov in raw.items():
        if not isinstance(ov, dict):
            continue
        if "id" in ov:
            try:
                by_id[int(ov["id"])] = ov
            except (TypeError, ValueError):
                print(f"  WARNING: override {key!r} has a non-integer id "
                      f"{ov['id']!r}; ignored")
            continue
        matches = by_name.get(str(key).lower(), [])
        if len(matches) == 1:
            by_id[int(matches[0]["id"])] = ov
        elif len(matches) > 1:
            ambiguous.append((key, [int(m["id"]) for m in matches]))
        # len(matches) == 0: a name no longer in the API — audit_overrides
        # reports it; there is nothing to apply.
    return by_id, ambiguous


def player_selected_count(player, total_players):
    """Managers who own `player`, on the scale TRAINING used.

    Training (`merged_gw.csv`) carries a `selected` column = absolute number of
    managers. The live bootstrap does NOT have it — it only exposes
    `selected_by_percent`. Reading `player["selected"]` therefore silently
    returned 0 for EVERY player, and the two ownership features built from it
    (`differential_index`, `xg_xa_ownership_ratio`) collapsed into pure
    functions of recent form:

        differential_index = (r3 + 1) / (0 + 1) * 1000 = (r3 + 1) * 1000

    Training's differential_index has p99 = 2.9; serving produced 333-10667,
    perfectly collinear with rolling_3_avg_total_points (corr +1.000 vs +0.004
    in training). Ridge's negative coefficient on that feature then punished
    in-form players harder the better they were playing: Groß (r3 8.33) lost
    4.48 pts, King (r3 2.00) only 1.44 — which is the whole reason the GW8
    plan recommended selling Groß for King.

    Reconstructing the absolute count from the percentage restores the
    training scale. `total_players` is bootstrap["total_players"] (11.1M).
    """
    try:
        pct = float(player.get("selected_by_percent") or 0.0)
    except (TypeError, ValueError):
        pct = 0.0
    try:
        total = float(total_players or 0.0)
    except (TypeError, ValueError):
        total = 0.0
    return pct / 100.0 * total


def detect_next_gw(bootstrap):
    """Return the next gameweek id based on the events list."""
    events = bootstrap["events"]
    next_ev = [e for e in events if e.get("is_next")]
    if next_ev:
        return next_ev[0]["id"]
    # Fallback: current event
    cur_ev = [e for e in events if e.get("is_current")]
    if cur_ev:
        return cur_ev[0]["id"] + 1
    # Last-resort: first event whose deadline is still in the future
    import datetime
    now = datetime.datetime.now(datetime.timezone.utc)
    for e in events:
        dl = e.get("deadline_time")
        if dl:
            dl_dt = datetime.datetime.fromisoformat(dl.replace("Z", "+00:00"))
            if dl_dt > now:
                return e["id"]
    return None


def load_teams_map(bootstrap):
    """Map team id -> team info dict."""
    return {t["id"]: t for t in bootstrap["teams"]}


STRENGTH_COLS = {
    "strength_attack_home", "strength_attack_away",
    "strength_defence_home", "strength_defence_away",
    "strength_overall_home", "strength_overall_away",
}


def load_team_strengths(raw_dir=None, bootstrap=None):
    """
    Real per-team strength ratings for the opponent-strength features.

    The live bootstrap API exposes only `strength_overall_*` (~1-5) for
    the current season and leaves `strength_attack_*`/`strength_defence_*`
    at 0. The model was trained on the full 4-digit ratings from the
    historical per-season `teams.csv` (opp_attack_strength ~910-1400,
    opp_defence_strength ~990-1400, fixture_difficulty ~975-1370). Feeding 0
    puts inference out of the model's training range, so we fall back to the
    most recent season that has real (non-zero) attack/defence ratings. The
    strength SOURCE is static across the horizon; only the per-GW opponent
    fixture varies.

    When `bootstrap` is given the lookup is keyed by LIVE team id, matched
    BY TEAM NAME to the historical ratings (promoted/new teams calibrated on
    the same 4-digit scale) — see build_live_strength_lookup. Without it the
    legacy raw {historical_id: {col: value}} map is returned (historical ids
    do NOT line up with live ids and must not be used for live fixtures).

    Returns {team_id: {col: value}}.
    """
    if bootstrap is not None:
        return build_live_strength_lookup(bootstrap, raw_dir=raw_dir)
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


def build_live_strength_lookup(bootstrap, raw_dir=None, use_opta=True):
    """
    Opponent-strength features keyed by LIVE team id, on the model's 4-digit
    training scale.

    Historical per-season teams.csv is keyed by each season's OWN team ids,
    and the live season's ids no longer line up with it (teams promoted
    between seasons shift the id layout). Indexing by id silently maps an
    opponent to the WRONG team (e.g. live Ipswich was read as "Liverpool").
    So we match BY TEAM NAME:

      * live teams found in the most recent historical season (with real
        4-digit attack/defence ratings) use those exact historical ratings;
      * live teams missing there (new/promoted teams, e.g. Ipswich, Hull,
        Coventry) are calibrated on the SAME scale: for each strength column,
        a linear regression of the historical 4-digit ratings vs the
        historical 1-5 `strength`, evaluated at the live team's
        `strength_overall_home/away`.

    That baseline is LAST season's rating held static all season. When
    `use_opta` is set (the default) it is then nudged by the live Opta
    tactical feed — see opta_strength.adjust_strength_lookup, which is
    scale-preserving and a no-op if the feed is unreachable.

    Returns {live_team_id: {col: value}} for every live team — never another
    team's rating.
    """
    if raw_dir is None:
        raw_dir = os.path.join(_project_root(), "data", "raw")
    seasons = sorted(glob.glob(os.path.join(raw_dir, "????-??")))
    hist = None
    for season_dir in reversed(seasons):
        path = os.path.join(season_dir, "teams.csv")
        if not os.path.exists(path):
            continue
        t = pd.read_csv(path)
        if "id" not in t.columns or t.empty:
            continue
        if "strength_attack_home" in t.columns and \
                (t["strength_attack_home"].fillna(0) != 0).sum() > 0:
            hist = t
            print(f"  Team-strength source: {path}")
            break
    if hist is None:
        print("  WARNING: no historical teams.csv with real attack/defence "
              "ratings found — opponent strength features stay NaN/0.",
              file=sys.stderr)
        return {}

    cols = sorted(STRENGTH_COLS & set(hist.columns))
    valid = hist.dropna(subset=["strength"]).copy()
    if "strength" not in hist.columns or len(valid) < 5:
        # older files may lack the 1-5 `strength` column: regress each column
        # against its own overall counterpart so calibration still lands on
        # the same 4-digit scale.
        coefs = {}
        for c in cols:
            xcol = "strength_overall_home" if c.endswith("_home") else "strength_overall_away"
            sub = hist.dropna(subset=[xcol])
            coefs[c] = np.polyfit(sub[xcol].astype(float), sub[c].astype(float), 1)
    else:
        coefs = {c: np.polyfit(valid["strength"].astype(float),
                               valid[c].astype(float), 1) for c in cols}

    by_name = {}
    for _, r in hist.iterrows():
        by_name[r["name"]] = {c: float(r[c]) for c in cols}

    live = {t["id"]: t for t in bootstrap["teams"]}
    out = {}
    calibrated = []
    for tid, t in live.items():
        nm = t["name"]
        if nm in by_name:
            out[tid] = dict(by_name[nm])
            continue
        rec = {}
        for c in cols:
            if coefs[c] is None:
                rec[c] = np.nan
                continue
            x = t.get("strength_overall_home" if c.endswith("_home")
                      else "strength_overall_away")
            if not x:
                x = t.get("strength_overall_home") or t.get("strength_overall_away")
            slope, intercept = coefs[c]
            rec[c] = float(slope * float(x) + intercept)
        out[tid] = rec
        calibrated.append((nm, rec))
    if calibrated:
        print("  [CALIB] promoted/new teams calibrated from live strength "
              "(regression on historical 4-digit scale):")
        for nm, rec in calibrated:
            fmt = " ".join(f"{c}={rec[c]:.0f}" for c in cols)
            print(f"    {nm:<16} {fmt}")
    if use_opta:
        try:
            import opta_strength
            out = opta_strength.adjust_strength_lookup(out, bootstrap, raw_dir=raw_dir)
        except ImportError:
            pass  # enrichment module absent: historical ratings are still valid
    return out


def build_player_features(bootstrap, target_gw, fixtures_df,
                          summary_cache=None, strength_lookup=None):
    """
    Build per-player feature vectors for the target GW.

    Uses:
      - bootstrap elements: price, position, season totals
      - element-summary history: per-GW gameweek stats for rolling/std feats
      - fixtures: opponent + home/away + difficulty for the target GW

    `summary_cache` (optional): pre-fetched {pid: element-summary} dict. When
    provided, no network calls are made — lets callers (weekly_report,
    verify_feature_parity) fetch the per-player histories ONCE and share them
    across the single-GW and multi-GW serve paths. `strength_lookup` (optional)
    injects the same team-strength table both paths use so they can be compared
    value-for-value (defaults to load_team_strengths()).
    """
    teams_map = load_teams_map(bootstrap)
    if strength_lookup is None:
        strength_lookup = load_team_strengths(bootstrap=bootstrap)
    elements = {e["id"]: e for e in bootstrap["elements"]}

    if summary_cache is None:
        # Pre-fetch element-summary for all players concurrently.
        pids = [pid for pid, p in elements.items()
                if p["team"] and not p.get("removed")]
        print(f"  Pre-fetching element-summary for {len(pids)} players ...")
        summary_cache = {}
        failed = []
        with ThreadPoolExecutor(max_workers=12) as ex:
            futs = {ex.submit(fetch_json, f"{FPL_API}/element-summary/{pid}/"): pid
                    for pid in pids}
            done = 0
            for fut in futs:
                pid = futs[fut]
                try:
                    summary_cache[pid] = fut.result()
                except Exception as e:
                    # Transient failures must not abort the whole run; default
                    # the player to empty history (no rolling/form features).
                    summary_cache[pid] = {"history": []}
                    failed.append(pid)
                done += 1
                if done % 100 == 0 or done == len(futs):
                    print(f"    fetched {done}/{len(futs)}", flush=True)
        print(f"  Fetch complete.")
        if failed:
            print(f"  WARNING: {len(failed)} players could not be fetched "
                  f"(using empty history)")

    rows = []
    for pid, player in elements.items():
        # Skip players not in any team / removed
        team_id = player["team"]
        if not team_id or player.get("removed"):
            continue

        # Use pre-fetched per-player history
        summary = summary_cache.get(pid, {"history": []})
        history = summary.get("history", [])

        # Filter history to prior gameweeks only (exclude target GW if present
        # and exclude any future/finished-after-target-rows)
        hist = [h for h in history if h["round"] < target_gw]

        # ---- Derive rolling features (same helper as feature_engine) ----
        # We only have current-season history here (no prior seasons from API),
        # so rolling windows use what's available. Total_points from history.
        rolling_cache = {}
        feats = {}
        for stat in ROLLING_SOURCE_COLS:
            series = pd.to_numeric(
                pd.Series([h.get(stat, 0) or 0 for h in hist]), errors="coerce"
            ).fillna(0)
            rolling_cache[stat] = series
        feats.update(get_inference_rolling_features(rolling_cache))

        # ---- Season-to-date features (reset per season = current season) ----
        n = len(hist)
        for stat in ROLLING_SOURCE_COLS:
            s = rolling_cache[stat]
            if n > 0:
                feats[f"std_avg_{stat}"] = s.mean()
            else:
                feats[f"std_avg_{stat}"] = np.nan

        # ---- Form: points_vs_rolling3 = last GW points - rolling3 ----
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
        # `play_prob` multiplies the points prediction by P(minutes > 30) to
        # correct a measured compression: the regression is trained only on
        # played rows (data_loader drops the 59.5% that are 0-minute), so it
        # scores a 15-minute cameo at 2.17 against an actual 1.20. These five
        # columns are shift(1) reductions over the SAME history the rolling
        # features use — bench rows included, because element-summary returns a
        # row for every gameweek and that is what training saw.
        feats.update(play_prob_extra_from_history(hist))

        # ---- Context (pre-match) ----
        round_col = target_gw
        opponent_team = None
        is_home = None
        fixture_difficulty = None

        # Find the fixture for this GW where this player's team plays
        team_fixtures = fixtures_df[
            (fixtures_df["team_h"] == team_id) | (fixtures_df["team_a"] == team_id)
        ]
        if not team_fixtures.empty:
            f = team_fixtures.iloc[0]
            is_home = bool(f["team_h"] == team_id)
            opponent_team = f["team_a"] if is_home else f["team_h"]

        # Player price for the target GW: use bootstrap now_cost (pre-deadline)
        value = player.get("now_cost", 0)

        # Opponent strengths + fixture difficulty from team data
        opp_attack, opp_defence, diff = np.nan, np.nan, np.nan
        if opponent_team and opponent_team in strength_lookup:
            t = strength_lookup[opponent_team]
            if is_home:
                opp_attack = t.get("strength_attack_away")
                opp_defence = t.get("strength_defence_away")
                diff = t.get("strength_overall_away")
            else:
                opp_attack = t.get("strength_attack_home")
                opp_defence = t.get("strength_defence_home")
                diff = t.get("strength_overall_home")

        row = {}
        row["position"] = player.get("element_type")
        row["opponent_team"] = opponent_team
        row["round"] = round_col
        row["value"] = value
        row["was_home"] = 1 if is_home else 0 if is_home is not None else np.nan
        row["transfer_velocity"] = feats["transfer_velocity"]
        for stat in ROLLING_SOURCE_COLS:
            for w in ROLLING_WINDOWS:
                row[f"rolling_{w}_avg_{stat}"] = feats[f"rolling_{w}_avg_{stat}"]
        for stat in ROLLING_SOURCE_COLS:
            row[f"std_avg_{stat}"] = feats[f"std_avg_{stat}"]
        row["points_vs_rolling3"] = feats["points_vs_rolling3"]
        row["xg_xa_ownership_ratio"] = feats["xg_xa_ownership_ratio"]
        row["short_form_trend"] = feats["short_form_trend"]
        row["differential_index"] = feats["differential_index"]
        row["opp_attack_strength"] = opp_attack
        row["opp_defence_strength"] = opp_defence
        row["fixture_difficulty"] = diff
        for _c in play_prob.EXTRA_COLS:
            row[_c] = feats.get(_c, np.nan)
        # For output only (not features)
        row["element_id"] = pid
        row["web_name"] = player.get("web_name")
        row["team_name"] = teams_map[team_id]["name"] if team_id in teams_map else None
        row["position_name"] = player.get("element_type")
        rows.append(row)

    return pd.DataFrame(rows)


def get_feature_columns():
    """Return the exact feature columns used in training (in order)."""
    # Mirrors the feature_cols order produced by feature_engine.build_features
    cols = [
        "position", "opponent_team", "round", "value", "was_home",
        "transfer_velocity",
    ]
    for stat in ROLLING_SOURCE_COLS:
        for w in ROLLING_WINDOWS:
            cols.append(f"rolling_{w}_avg_{stat}")
    for stat in ROLLING_SOURCE_COLS:
        cols.append(f"std_avg_{stat}")
    cols.append("points_vs_rolling3")
    cols.extend([
        "xg_xa_ownership_ratio",
        "short_form_trend",
        "differential_index",
        "opp_attack_strength",
        "opp_defence_strength",
        "fixture_difficulty",
    ])
    return cols


def load_models(models_dir):
    """Load the saved Ridge pipeline and LightGBM booster."""
    ridge_path = os.path.join(models_dir, "ridge_model.joblib")
    lgb_path = os.path.join(models_dir, "lgbm_model.txt")

    if not os.path.exists(ridge_path) or not os.path.exists(lgb_path):
        raise FileNotFoundError(
            "Models not found. Run `python src/model.py` first to train them."
        )

    ridge = joblib.load(ridge_path)
    booster = lgb.Booster(model_file=lgb_path)

    # Use best iteration for prediction (avoid overfit trees if saved with
    # more trees than best_iteration).
    import json
    try:
        best_iter = booster.best_iteration
    except Exception:
        best_iter = None

    def lgb_predict(X):
        if best_iter is not None:
            return booster.predict(X, num_iteration=best_iter)
        return booster.predict(X)

    return ridge, lgb_predict


def print_top_picks(out, target_gw, top_k, processed_dir):
    """
    Group predictions by position, print top-k per position to terminal,
    and save the filtered result to top_picks_gw<gw>.csv.
    """
    df = out.copy()

    # Normalize position to numeric element_type (1-4). If it arrives as a
    # label already, map back; otherwise use the numeric value directly.
    label_to_num = {v: k for k, v in POSITION_LABELS.items()}
    if df["position"].dtype == object:
        df["position_num"] = df["position"].str.upper().map(
            lambda p: label_to_num.get({"GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}.get(p, p), np.nan)
        )
    else:
        df["position_num"] = df["position"].astype(int)

    out_parts = []
    for pos in POSITION_ORDER:
        label = POSITION_LABELS[pos]
        group = df[df["position_num"] == pos].copy()
        if group.empty:
            continue
        group = group.sort_values("predicted_points", ascending=False).head(top_k)
        group = group.reset_index(drop=True)

        header = f"=== TOP {top_k} {label} (GW{target_gw}) ==="
        divider = "=" * len(header)

        print("\n" + header)
        print(divider)
        disp = group[["name", "team", "price_m", "predicted_points"]].copy()
        disp["price_m"] = disp["price_m"].round(1)
        disp["predicted_points"] = disp["predicted_points"].round(2)
        print(disp.rename(columns={"price_m": "price", "predicted_points": "pred_pts"})
              .to_string(index=False))

        export = group[["name", "team", "price_m", "predicted_points"]].copy()
        export["position"] = label
        export["gw"] = target_gw
        export = export[["gw", "position", "name", "team", "price_m", "predicted_points"]]
        out_parts.append(export)

    if not out_parts:
        print("\nNo players found to group by position.", file=sys.stderr)
        return

    final = pd.concat(out_parts, ignore_index=True)
    save_path = os.path.join(processed_dir, f"top_picks_gw{target_gw}.csv")
    final.to_csv(save_path, index=False)
    print(f"\nTop picks saved to {save_path}")


def generate_dashboard(out, target_gw, processed_dir):
    """
    Build a fully self-contained (no internet / no CDN) interactive HTML
    dashboard of all players, and save it to dashboard_gw<gw>.html.

    All CSS/JS are inline. Features: sortable columns, position filter,
    price-range filter, name/team search, mobile-friendly.
    """
    df = out.copy()

    # Normalize position to numeric element_type (1-4) for the filter dropdown.
    label_to_num = {v: k for k, v in POSITION_LABELS.items()}
    if df["position"].dtype == object:
        df["position_num"] = df["position"].str.upper().map(
            lambda p: label_to_num.get({"GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}.get(p, p), np.nan)
        )
    else:
        df["position_num"] = df["position"].astype(int)

    df["position_label"] = df["position_num"].map(POSITION_LABELS)
    df["price"] = df["price_m"].round(1)
    df["pred"] = df["predicted_points"].round(2)
    df["ha"] = df["home"].map({1: "H", 0: "A"}).fillna("-")

    # Build rows as JS array literals (escape quotes to stay valid JS).
    def _esc(v):
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return ""
        s = str(v)
        s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        s = s.replace('"', "&quot;").replace("'", "&#39;")
        return s

    rows = []
    for _, r in df.iterrows():
        if pd.isna(r["position_num"]):
            pos = 0
            pos_label = "Unknown"
        else:
            pos = int(r["position_num"])
            pos_label = POSITION_LABELS.get(pos, "Unknown")
        rows.append(
            "{pos:%d, name:'%s', team:'%s', price:%s, pred:%s, opp:'%s', ha:'%s', label:'%s', pen:%d, fk:%d, chance:%s}"
            % (
                pos,
                _esc(r.get("name", "")),
                _esc(r.get("team", "")),
                "null" if pd.isna(r["price"]) else repr(float(r["price"])),
                "null" if pd.isna(r["pred"]) else repr(float(r["pred"])),
                _esc(r.get("opponent", "")),
                _esc(r.get("ha", "")),
                _esc(pos_label),
                int(r.get("penalty_taker", 0) or 0),
                int(r.get("freekick_taker", 0) or 0),
                "null"
                if r.get("chance_pct") is None or pd.isna(r.get("chance_pct"))
                else repr(float(r["chance_pct"])),
            )
        )
    rows_js = ",\n".join(rows)

    gw = target_gw
    style_block = "<style>" + DASHBOARD_CSS + DASHBOARD_EXTRA + "</style>"
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FPL Predictions GW{gw}</title>
  {style_block}
</head>
<body>
<header>
  <h1>FPL Predictions — Gameweek {gw}</h1>
  <div class="sub">Generated offline from the local model. All {len(df)} players.</div>
</header>

<div class="card">
  <div class="filters">
    <div class="field">
      <label for="pos">Position</label>
      <select id="pos">
        <option value="all" selected>All</option>
        <option value="1">Goalkeeper</option>
        <option value="2">Defender</option>
        <option value="3">Midfielder</option>
        <option value="4">Forward</option>
      </select>
    </div>
    <div class="field">
      <label>Price range (£m)</label>
      <div class="price">
        <input type="number" id="minPrice" min="0" step="0.1" placeholder="Min">
        <input type="number" id="maxPrice" min="0" step="0.1" placeholder="Max">
      </div>
    </div>
    <div class="field">
      <label for="search">Search name / team</label>
      <input type="text" id="search" placeholder="e.g. Haaland or Man City">
    </div>
    <div class="field">
      <label>&nbsp;</label>
      <button type="button" id="reset">Reset</button>
    </div>
  </div>
  <div id="count"></div>
  <div class="table-wrap">
    <table id="tbl">
      <thead>
        <tr>
          <th data-k="label">Position <span class="arrow"></span></th>
          <th data-k="name">Player <span class="arrow"></span></th>
          <th data-k="team">Team <span class="arrow"></span></th>
          <th data-k="price" class="num">Price <span class="arrow"></span></th>
          <th data-k="pred" class="num">Pred pts <span class="arrow"></span></th>
          <th data-k="opp">Opponent <span class="arrow"></span></th>
          <th data-k="ha">H/A <span class="arrow"></span></th>
          <th data-k="pen">Pen <span class="arrow"></span></th>
          <th data-k="fk">FK <span class="arrow"></span></th>
          <th data-k="chance" class="num">Chance <span class="arrow"></span></th>
        </tr>
      </thead>
      <tbody id="tbody"></tbody>
    </table>
  </div>
</div>

<script>
var DATA = [
{rows_js}
];

var posFilter = "all";
var minP = null, maxP = null;
var searchTxt = "";
var sortKey = "pred";
var sortDir = -1; // -1 = descending (default highest first)

function cell(row, key) {{
  if (key === "label") return '<span class="pill '+row.label+'">'+row.label.slice(0,3)+'</span>';
  if (key === "ha")    return '<span class="pill '+row.ha+'">'+row.ha+'</span>';
  if (key === "pen")   return row[key] ? '<span class="pill setp">PK</span>' : '';
  if (key === "fk")    return row[key] ? '<span class="pill setp">FK</span>' : '';
  if (key === "chance") {{
    var c = row[key];
    if (c === null || c >= 100) return '';
    return '<span class="pill risk">'+c+'%</span>';
  }}
  var v = row[key];
  if (key === "price") return (v === null ? "-" : v.toFixed(1));
  if (key === "pred")  return (v === null ? "-" : v.toFixed(2));
  return v === "" || v === null ? "-" : v;
}}

function passes(row) {{
  if (posFilter !== "all" && row.pos !== Number(posFilter)) return false;
  if (minP !== null && (row.price === null || row.price < minP)) return false;
  if (maxP !== null && (row.price === null || row.price > maxP)) return false;
  if (searchTxt) {{
    var hay = (row.name + " " + row.team).toLowerCase();
    if (hay.indexOf(searchTxt) === -1) return false;
  }}
  return true;
}}

function render() {{
  var rows = DATA.filter(passes);
  var sortVal = function(a) {{
    var v = a[sortKey];
    return v === null || v === "" ? -Infinity : v;
  }};
  rows.sort(function(a, b) {{
    var av = sortVal(a), bv = sortVal(b);
    if (av === bv) return 0;
    var cmp = av > bv ? 1 : -1;
    return cmp * sortDir;
  }});
  var tbody = document.getElementById("tbody");
  var html = "";
  for (var i = 0; i < rows.length; i++) {{
    var r = rows[i];
    html += "<tr><td>"+cell(r,"label")+"</td><td>"+cell(r,"name")+"</td><td>"+cell(r,"team")
         + "</td><td class='num'>"+cell(r,"price")+"</td><td class='num'>"+cell(r,"pred")
         + "</td><td>"+cell(r,"opp")+"</td><td>"+cell(r,"ha")+"</td>"
         + "<td>"+cell(r,"pen")+"</td><td>"+cell(r,"fk")+"</td>"
         + "<td class='num'>"+cell(r,"chance")+"</td></tr>";
  }}
  tbody.innerHTML = html;
  document.getElementById("count").textContent = rows.length + " players shown";
}}

function setSort(key) {{
  if (sortKey === key) {{
    sortDir = -sortDir; // toggle direction
  }} else {{
    sortKey = key;
    sortDir = key === "price" ? 1 : -1; // price default ascending
  }}
  render();
}}

function reset() {{
  posFilter = "all"; document.getElementById("pos").value = "all";
  minP = null; maxP = null;
  document.getElementById("minPrice").value = "";
  document.getElementById("maxPrice").value = "";
  searchTxt = ""; document.getElementById("search").value = "";
  sortKey = "pred"; sortDir = -1;
  render();
}}

document.getElementById("pos").addEventListener("change", function(e) {{
  posFilter = e.target.value; render();
}});
document.getElementById("minPrice").addEventListener("input", function(e) {{
  var v = parseFloat(e.target.value);
  minP = isNaN(v) ? null : v; render();
}});
document.getElementById("maxPrice").addEventListener("input", function(e) {{
  var v = parseFloat(e.target.value);
  maxP = isNaN(v) ? null : v; render();
}});
document.getElementById("search").addEventListener("input", function(e) {{
  searchTxt = e.target.value.trim().toLowerCase(); render();
}});
document.getElementById("reset").addEventListener("click", reset);

var headers = document.querySelectorAll("th[data-k]");
for (var h = 0; h < headers.length; h++) {{
  (function(th) {{
    th.addEventListener("click", function() {{ setSort(th.getAttribute("data-k")); }});
  }})(headers[h]);
}}

render();
</script>
</body>
</html>
"""
    save_path = os.path.join(processed_dir, f"dashboard_gw{gw}.html")
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"\nDashboard saved to {save_path}")
    return save_path


def copy_to_storage(target_gw, processed_dir):
    """
    Copy the files produced for one gameweek to internal storage, routed into
    the matching subfolders (see utils.copy_to_storage): predictions_gwN.csv,
    top_picks_gwN.csv and dashboard_gwN.html. Best-effort and never fatal —
    the files remain in data/processed/ regardless.
    """
    for fname in (f"predictions_gw{target_gw}.csv",
                  f"top_picks_gw{target_gw}.csv",
                  f"dashboard_gw{target_gw}.html"):
        src = os.path.join(processed_dir, fname)
        if os.path.exists(src):
            from utils import copy_to_storage as _cts
            _cts(src)


def _posthoc_maps(bootstrap):
    """
    Post-hoc adjustment data, taken from the LIVE bootstrap-static snapshot
    ONLY (see README "Post-hoc live adjustments"): these fields are NOT
    available per-gameweek in the historical training data (merged_gw.csv), so
    they must never become model features (that would recreate the train/serve
    skew bug class).
    Returns:
      chance : {element_id: chance_of_playing_next_round (float) or None}
      penalty: {element_id: 1 if penalties_order == 1 else 0}
      freekick: {element_id: 1 if direct_freekicks_order == 1 else 0}
    """
    chance, penalty, freekick = {}, {}, {}
    for e in bootstrap.get("elements", []):
        pid = e["id"]
        c = e.get("chance_of_playing_next_round")
        try:
            chance[pid] = None if c is None else float(c)
        except (TypeError, ValueError):
            chance[pid] = None
        penalty[pid] = 1 if e.get("penalties_order") == 1 else 0
        freekick[pid] = 1 if e.get("direct_freekicks_order") == 1 else 0
    return chance, penalty, freekick


def chance_multiplier(chance):
    """1.0 when chance is None or >= 100; else chance/100 (per README sec 9)."""
    if chance is None:
        return 1.0
    try:
        c = float(chance)
    except (TypeError, ValueError):
        return 1.0
    if c >= 100.0:
        return 1.0
    return max(0.0, c) / 100.0


def run_prediction(bootstrap, fixtures_raw, target_gw, models_dir=None,
                   top=50, save=True, processed_dir=None, verbose=True,
                   summary_cache=None, strength_lookup=None):
    """
    Build feature vectors and predict all players for `target_gw` using the
    Ensemble (mean of Ridge + LightGBM). Optionally prints the top list and
    saves predictions_csv / top_picks / dashboard to processed_dir.

    Returns (out, save_path) where out is the sorted predictions DataFrame and
    save_path is the CSV path (or None if save=False).

    `summary_cache` / `strength_lookup` are forwarded to build_player_features
    so callers can reuse one element-summary fetch (see weekly_report).
    """
    if models_dir is None:
        models_dir = os.path.join(_project_root(), "models")
    if processed_dir is None:
        processed_dir = os.path.join(_project_root(), "data", "processed")

    # Build fixtures DataFrame for the target GW
    fixtures_df = pd.DataFrame(fixtures_raw)
    fixtures_df = fixtures_df[fixtures_df["event"] == target_gw]

    # Build feature vectors (matches training format)
    if summary_cache is None:
        print("Building player features (fetching element-summary per player)...")
    else:
        print("Building player features (shared element-summary cache)...")
    feats_df = build_player_features(bootstrap, target_gw, fixtures_df,
                                     summary_cache=summary_cache,
                                     strength_lookup=strength_lookup)
    print(f"  Feature rows: {len(feats_df)}")

    feature_cols = get_feature_columns()
    missing = [c for c in feature_cols if c not in feats_df.columns]
    if missing:
        raise ValueError(f"Missing feature columns in built df: {missing}")

    X = feats_df[feature_cols]

    # Load models and predict (ensemble = mean of ridge + lgbm)
    print("Loading models ...")
    ridge, lgb_predict = load_models(models_dir)
    y_ridge = ridge.predict(X)
    y_lgbm = lgb_predict(X)
    y_ens = 0.5 * y_ridge + 0.5 * y_lgbm

    # ---- POST-HOC adjustment (live-only fields, NEVER model features) ------
    # chance_of_playing_next_round is a live-snapshot field (not in the
    # historical training data). When present and < 100, discount raw points
    # by chance/100; None or >= 100 -> no change.
    chance, penalty, freekick = _posthoc_maps(bootstrap)
    fids = feats_df["element_id"].values
    adj = np.array([chance_multiplier(chance.get(int(pid))) for pid in fids],
                   dtype=float)
    y_post = y_ens * adj

    # ---- PLAY PROBABILITY (P(minutes > 30)) ----
    # BEFORE the chance discount, so an unavailable player still ends at 0.
    # The other order is wrong: the hurdle is p30*(a*prod+b), so discounting
    # first would give `0 * (a*0 + b) = 0` for a chance-0 player but the
    # intercept b would survive for anyone whose chance multiplier is nonzero
    # and whose p30 is small. Multiplying the finished hurdle by chance/100
    # keeps 0 at 0 and applies the two availability signals multiplicatively,
    # which is the only combination that cannot resurrect an unavailable
    # player.
    #
    # BEFORE the xM overrides, so an explicit override still has the last word
    # (it is a human saying "this player will play", which must beat a learned
    # probability).
    #
    # Measured on the 2025-26 test season: rho 0.3330 -> 0.3731, MAE
    # 2.0312 -> 1.9976, P@DEF and P@MID both +0.016. Validated on 2024-25
    # (+0.0188) and against a permuted-label control (fell back to baseline).
    # No-op when models/play_prob_* is missing, so a fresh checkout still runs.
    y_pp, _pp_info = play_prob.apply(feats_df, y_ens)
    y_post = y_pp * adj
    if _pp_info:
        print(f"  Play-probability multiplier applied "
              f"(mean p={_pp_info['p_mean']:.3f}, "
              f"calibration {_pp_info['slope']:.3f}x+{_pp_info['intercept']:.3f})")

    # ---- SYSTEM OVERRIDES (Expected Minutes xM) ----
    # Per-PLAYER error isolation: a single malformed entry (xM: null, a typo'd
    # string, an override whose value is not a dict) used to raise inside the
    # loop and be caught by the OUTER handler, which then discarded EVERY
    # override in the file. One bad row silently disabled all the good ones.
    # Now each entry is applied independently and a bad one is reported and
    # skipped, leaving the rest in force.
    # Keyed by ELEMENT ID, not web_name: `web_name` is not unique (18 duplicate
    # names live on 2026-10-22, three of them two real players each), so a
    # name-keyed lookup applied one entry to every namesake. See
    # `load_overrides_resolved`.
    by_id, ambiguous = load_overrides_resolved(bootstrap)
    if by_id:
        adjusted_y_post = []
        applied, rejected = 0, []
        for pid, name, pred in zip(feats_df["element_id"].values,
                                   feats_df["web_name"].values, y_post):
            ov = by_id.get(int(pid))
            if ov is None:
                adjusted_y_post.append(pred)
                continue
            try:
                xM = float(ov.get("xM", 90.0))
                adjusted_y_post.append(pred * (xM / 90.0))
                applied += 1
            except (TypeError, ValueError, AttributeError) as e:
                # Keep the model's own value for THIS player only.
                adjusted_y_post.append(pred)
                rejected.append(f"{name} ({e})")
        y_post = np.array(adjusted_y_post)
        print(f"  Applied system overrides from data/overrides.json "
              f"({applied} player(s))")
        if rejected:
            print("  WARNING: ignored malformed override entries: "
                  + "; ".join(rejected))
    for name, ids in ambiguous:
        print(f"  WARNING: override {name!r} is ambiguous — {len(ids)} players "
              f"share that web_name (ids {ids}); entry skipped. Add "
              f"\"id\": <element_id> to target one of them.")

    chance_series = pd.Series(
        [None if chance.get(int(pid)) is None else chance.get(int(pid))
         for pid in fids], index=range(len(fids)))
    adj_series = pd.Series(adj, index=range(len(fids)))

    # Assemble + sort output
    out = pd.DataFrame({
        "element_id": feats_df["element_id"].values,
        "name": feats_df["web_name"].values,
        "position": feats_df["position_name"].values,
        "team": feats_df["team_name"].values,
        "price_m": feats_df["value"].values / 10.0,
        "opponent_team": feats_df["opponent_team"].values,
        "home": feats_df["was_home"].values,
        "predicted_points": y_post,
        "ridge_pred": y_ridge,
        "lgbm_pred": y_lgbm,
        "chance_pct": chance_series.values,
        "adj_factor": adj_series.values,
        "penalty_taker": [penalty.get(int(pid), 0) for pid in fids],
        "freekick_taker": [freekick.get(int(pid), 0) for pid in fids],
    })
    # Map opponent team id -> name
    teams_map = load_teams_map(bootstrap)
    out["opponent"] = out["opponent_team"].map(
        lambda tid: teams_map[int(tid)]["name"] if pd.notna(tid) and int(tid) in teams_map else np.nan
    )

    # Sort by predicted points (post-hoc adjusted) descending
    out = out.sort_values("predicted_points", ascending=False).reset_index(drop=True)

    save_path = None
    if verbose:
        print("\n" + "=" * 76)
        print(f"TOP {top} PREDICTED PLAYERS FOR GW{target_gw} (Ensemble)")
        print("=" * 76)
        disp = out.head(top)[
            ["name", "position", "team", "price_m", "opponent", "home", "predicted_points"]
        ]
        disp["home"] = disp["home"].map({1: "H", 0: "A", np.nan: "?"})
        disp["predicted_points"] = disp["predicted_points"].round(2)
        print(disp.to_string(index=False))

    if save:
        os.makedirs(processed_dir, exist_ok=True)
        save_path = os.path.join(processed_dir, f"predictions_gw{target_gw}.csv")
        out.to_csv(save_path, index=False)
        print(f"\nFull predictions saved to {save_path}")

        # Group by position and print/save top-N per position
        print_top_picks(out, target_gw, top, processed_dir)

        # Build the offline interactive HTML dashboard (all players)
        generate_dashboard(out, target_gw, processed_dir)

    return out, save_path


def main():
    parser = argparse.ArgumentParser(description="Predict next-GW FPL points.")
    parser.add_argument("--gw", type=int, default=None,
                        help="Override target gameweek (auto-detect if omitted).")
    parser.add_argument("--top", type=int, default=50,
                        help="Number of top players to print (default 50).")
    parser.add_argument("--models", default=None,
                        help="Directory containing trained models.")
    args = parser.parse_args()

    models_dir = args.models or os.path.join(_project_root(), "models")

    # 1. Pull bootstrap + fixtures
    print("Fetching FPL bootstrap-static ...")
    bootstrap = fetch_json(f"{FPL_API}/bootstrap-static/")
    print("Fetching FPL fixtures ...")
    fixtures_raw = fetch_json(f"{FPL_API}/fixtures/")

    # 2. Detect target GW
    if args.gw:
        target_gw = args.gw
        print(f"Using provided gameweek: GW{target_gw}")
    else:
        target_gw = detect_next_gw(bootstrap)
        if target_gw is None:
            print("ERROR: could not detect next gameweek from API.")
            sys.exit(1)
        print(f"Auto-detected next gameweek: GW{target_gw}")

    processed_dir = os.path.join(_project_root(), "data", "processed")
    out, _ = run_prediction(bootstrap, fixtures_raw, target_gw,
                            models_dir=models_dir, top=args.top, save=True,
                            processed_dir=processed_dir, verbose=True)

    # Copy output files to internal storage (best-effort; never fatal)
    copy_to_storage(target_gw, processed_dir)


if __name__ == "__main__":
    main()
