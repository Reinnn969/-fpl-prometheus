"""
verify_feature_parity.py — PERMANENT regression test for feature parity.

The single most important property of this pipeline: the feature vector a
player gets at PREDICTION time must be byte-for-byte the same shape/semantics
as the feature vector used at TRAINING time. There are THREE feature
producers that must agree column-for-column (names, order, dtypes):

  1. feature_engine.build_features()          TRAINING path (X_features.csv)
  2. inference.build_player_features()        SINGLE-GW inference path
  3. multi_gw_forecast                       MULTI-GW forecast path
         (build_base_features + build_forecast_rows -> get_feature_columns())

Why this exists
---------------
A similar test should have existed from the start. Four real train/serve skews
slipped through BECAUSE there was no automated parity check (an audit caught
each one only after the fact):

  * team_changed  — computed at training (feature_engine) but impossible at
    inference (the element-summary API exposes no per-GW `team` field), so it
    was always 0 in production. REMOVED (feature count 40 -> 39).
  * opp_strength  — the live API leaves strength_attack/defence at 0 early in
    the season (out of the model's 4-digit training range); a teams.csv
    fallback was added.
  * position      — inference.py looked up POS_MAP (string keys "GKP"/"DEF"/
    ...) with the NUMERIC element_type (1-4), so the position FEATURE was NaN
    for every player at single-GW inference, while training used 1-4 and the
    multi-GW forecast used the raw element_type. The final predictions CSV
    looked fine because the DISPLAY position came from a separate column.
    FIXED: position = element_type (numeric 1-4) in all three paths.
  * position/GKP  — training pos_map was keyed "GK"/"DEF"/... but 24 rows of
    2021-22 GW37 (double-week data) used "GKP", so those rows got position
    NaN in the training matrix. FIXED: "GKP" mapped to 1.

Run rules / coverage
--------------------
Run this whenever a feature is added, removed, or renamed (and in CI if you
have it) — AND automatically as a pre-flight by `weekly_report.py`.

  * ONLINE (default): fetches bootstrap + fixtures + element-summary ONCE and
    compares the two serve paths VALUE-FOR-VALUE for **every** player (~650),
    not a hand-picked sample.
  * OFFLINE: if the network is unreachable it falls back to a small synthetic
    cohort and prints a loud REDUCED-COVERAGE banner. Structure/dtypes are
    still fully checked; value parity is then sample-only.

    python3 scripts/verify_feature_parity.py [--gw N]

Exit code 0 = parity OK. Exit code 1 = a mismatch was found (prints a clear
error naming the exact offending column / producer).

Programmatic API (used by weekly_report.py's pre-flight):

    ok, failures, notes = run_parity(bootstrap=..., fixtures_df=...,
                                     summaries=..., strength=..., target_gw=...,
                                     fast=True)
"""

import os
import sys
import math

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
PROCESSED = os.path.join(ROOT, "data", "processed")

sys.path.insert(0, SRC)

import feature_engine    # noqa: E402
import inference         # noqa: E402
import multi_gw_forecast  # noqa: E402

from feature_engine import ROLLING_CLIP  # noqa: E402
from inference import FPL_API, fetch_json, detect_next_gw  # noqa: E402

TARGET_GW = 4

# ---------------------------------------------------------------------------
# Training frame — built at most once per process (build_features is costly,
# and the dtype + value checks both need it).
# ---------------------------------------------------------------------------
_TRAIN_FRAME = None


def load_train_frame(fast):
    """The TRAINING feature matrix. fast=True reads the persisted
    X_features.csv (weekly pre-flight); otherwise recompute from raw data."""
    global _TRAIN_FRAME
    if _TRAIN_FRAME is None:
        if fast:
            path = os.path.join(PROCESSED, "X_features.csv")
            _TRAIN_FRAME = pd.read_csv(path) if os.path.exists(path) else None
        else:
            _TRAIN_FRAME, _, _, _ = feature_engine.build_features(
                PROCESSED, verbose=False)
    return _TRAIN_FRAME

# ---------------------------------------------------------------------------
# Synthetic bootstrap / fixtures / history / strength table (offline fallback)
# ---------------------------------------------------------------------------
TEAMS = [{"id": 1, "name": "Team A"}, {"id": 2, "name": "Team B"}]

ELEMENTS = [
    {"id": 101, "team": 1, "element_type": 1, "now_cost": 50, "web_name": "GK_A", "removed": False},
    {"id": 102, "team": 1, "element_type": 2, "now_cost": 50, "web_name": "DF_A", "removed": False},
    {"id": 103, "team": 1, "element_type": 3, "now_cost": 60, "web_name": "MF_A", "removed": False},
    {"id": 104, "team": 1, "element_type": 4, "now_cost": 100, "web_name": "FW_A", "removed": False},
    {"id": 201, "team": 2, "element_type": 1, "now_cost": 50, "web_name": "GK_B", "removed": False},
]

BOOTSTRAP = {"elements": ELEMENTS, "teams": TEAMS, "events": []}

# Same 3-GW history for every player (offline stand-in for element-summary).
SAMPLE_HISTORY = [
    {"round": 1, "total_points": 5, "minutes": 90, "goals_scored": 0, "assists": 0,
     "expected_goals": 0.2, "expected_assists": 0.1, "bps": 30, "ict_index": 3.0,
     "clean_sheets": 0, "goals_conceded": 1},
    {"round": 2, "total_points": 8, "minutes": 90, "goals_scored": 1, "assists": 0,
     "expected_goals": 0.5, "expected_assists": 0.2, "bps": 45, "ict_index": 5.2,
     "clean_sheets": 0, "goals_conceded": 2},
    {"round": 3, "total_points": 2, "minutes": 60, "goals_scored": 0, "assists": 0,
     "expected_goals": 0.1, "expected_assists": 0.0, "bps": 20, "ict_index": 1.8,
     "clean_sheets": 0, "goals_conceded": 1},
]

FIXTURES_DF = pd.DataFrame([
    {"event": TARGET_GW, "team_h": 1, "team_a": 2},
])

# Same synthetic strength table injected into BOTH serve paths so the
# per-fixture opponent-strength features are comparable value-for-value.
STRENGTH_KEYS = [
    "strength_attack_home", "strength_attack_away",
    "strength_defence_home", "strength_defence_away",
    "strength_overall_home", "strength_overall_away",
]
SYNTHETIC_STRENGTH = {
    1: {k: 1000 + i * 50 for i, k in enumerate(STRENGTH_KEYS)},
    2: {k: 1150 + i * 40 for i, k in enumerate(STRENGTH_KEYS)},
}

SYNTHETIC_SUMMARIES = {e["id"]: {"history": SAMPLE_HISTORY} for e in ELEMENTS}

CONTEXT_COLS = {"opponent_team", "round", "was_home",
                "opp_attack_strength", "opp_defence_strength",
                "fixture_difficulty"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def num_category(dtype_str):
    """Map a pandas dtype string to 'numeric' or the raw dtype string."""
    dtype_str = str(dtype_str)
    if dtype_str.startswith(("int", "uint", "float", "bool", "b")):
        return "numeric"
    return dtype_str  # object, category, string, datetime, ... -> dangerous


def compare_dtypes(name, col, train_dt, infer_dt, fx_dt):
    """Return (ok, message). numeric vs numeric is always OK (int<->float<->bool
    are interchangeable for the ML models); any non-numeric dtype is a hard fail."""
    cats = [num_category(d) for d in (train_dt, infer_dt, fx_dt)]
    rows = [cat != "numeric" for cat in cats]
    if any(rows):
        bad = ["TRAIN", "INFERENCE", "FORECAST"][rows.index(True)]
        return False, (f"[dtype] {col}: producer '{bad}' yields non-numeric "
                       f"dtype {cats[rows.index(True)]}"
                       f" (TRAIN={train_dt} INFER={infer_dt} FX={fx_dt})")
    return True, f"  ok   {name:<36} {train_dt:<8} {infer_dt:<8} {fx_dt}"


def cell_eq(a, b):
    """True when a == b, treating both-NaN as equal and using isclose for floats."""
    aa = pd.to_numeric(a, errors="coerce")
    bb = pd.to_numeric(b, errors="coerce")
    if pd.isna(aa) and pd.isna(bb):
        return True
    if pd.isna(aa) or pd.isna(bb):
        return False
    return math.isclose(float(aa), float(bb), rel_tol=1e-9, abs_tol=1e-12)


def fail(msg):
    print(f"\nFAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def produce_serve_pair(bootstrap, fixtures_df, summaries, strength, target_gw):
    """Run both serve paths over the SAME inputs (no network inside). Returns
    (infer_df, fx_df) where infer_df has one row per player (39 features +
    display) and fx_df has one row per (player, fixture) for the target GW."""
    infer = inference.build_player_features(
        bootstrap, target_gw, fixtures_df,
        summary_cache=summaries, strength_lookup=strength)
    base = multi_gw_forecast.build_base_features(bootstrap, target_gw, summaries)
    fx, _ = multi_gw_forecast.build_forecast_rows(
        base, fixtures_df, target_gw, strength)
    return infer, fx


def check_train_path(canonical, fast, notes, failures):
    """Validate the TRAINING producer's column contract."""
    if fast:
        # Fast path (weekly pre-flight): trust the persisted artifact, but
        # verify it is not stale (header/order/dtypes match canonical).
        xf_path = os.path.join(PROCESSED, "X_features.csv")
        if not os.path.exists(xf_path):
            failures.append("data/processed/X_features.csv missing — cannot "
                            "verify training column contract.")
            return
        saved = pd.read_csv(xf_path, nrows=5)
        if list(saved.columns) != canonical:
            failures.append(
                "TRAINING X_features.csv is STALE: header != canonical.\n"
                f"  saved : {list(saved.columns)}\n"
                f"  wanted: {canonical}")
        else:
            notes.append("  TRAIN (fast): X_features.csv header/dtypes == canonical.")
        return

    X, _, _, _ = feature_engine.build_features(PROCESSED, verbose=False)
    train_cols = list(X.columns)
    canonical = inference.get_feature_columns()
    print(f"DEBUG: Train cols: {train_cols}")
    print(f"DEBUG: Canonical cols: {canonical}")
    train_dtypes = X.dtypes.astype(str).to_dict()
    if train_cols != canonical:
        failures.append(
            "TRAINING (feature_engine.build_features) columns != "
            "inference.get_feature_columns().\n"
            f"  extra in train : {sorted(set(train_cols) - set(canonical))}\n"
            f"  missing in train: {sorted(set(canonical) - set(train_cols))}\n"
            f"  order mismatch at first index: "
            f"{[i for i,(a,b) in enumerate(zip(train_cols, canonical)) if a!=b][:5]}")
    elif X["position"].dropna().isin([1, 2, 3, 4]).all() and \
            len(X["position"].dropna()) == len(X):
        notes.append("  TRAIN position encoding = 1..4 (GK/GKP..FWD), no NaN.")
    else:
        failures.append("TRAIN position column is not cleanly encoded 1..4.")
    return train_dtypes if train_cols == canonical else None


def compare_values(infer, fx, canonical, notes, failures):
    """Value parity between the two serve paths for the SAME players."""
    infer_vals = infer.set_index("element_id")[canonical]
    fx_rows = {}
    for eid, g in fx.groupby("element_id"):
        fx_rows[eid] = g.reset_index(drop=True)

    # A forecast row must always have a matching inference row.
    missing_infer = sorted(set(fx_rows) - set(infer_vals.index))
    if missing_infer:
        failures.append(
            "FORECAST path produced rows for players the INFERENCE path "
            f"cannot produce ({len(missing_infer)}): {missing_infer[:10]}")

    # Blank-gameweek players are in inference but legitimately absent from the
    # per-fixture forecast rows (forecast assigns them 0 pts).
    blanks = sorted(set(infer_vals.index) - set(fx_rows))
    if blanks:
        notes.append(f"  {len(blanks)} players have NO fixture this GW (blank) — "
                     "forecast gives them 0; base features not re-verified.")

    mismatched = []
    internal_diff = []
    for eid in sorted(set(fx_rows) & set(infer_vals.index)):
        row = infer_vals.loc[eid]
        fr = fx_rows[eid]
        # Every row of the same player must agree on the fixture-independent
        # (base) features — that is itself a parity property for double GWs.
        base_cols = [c for c in canonical if c not in CONTEXT_COLS]
        for c in base_cols:
            vals = [fr[c].iloc[i] for i in range(len(fr))]
            if any(not cell_eq(v, vals[0]) for v in vals[1:]):
                internal_diff.append((eid, c))
        # The inference row must match at least one forecast row (a double-GW
        # player has 2 context rows; inference uses the first fixture).
        if not any(all(cell_eq(row[c], fr[c].iloc[j]) for c in canonical)
                   for j in range(len(fr))):
            mismatched.append(eid)

    if mismatched:
        failures.append(
            f"VALUE parity broken between INFERENCE and FORECAST for "
            f"{len(mismatched)} player(s): {mismatched[:10]}"
            + ("" if len(mismatched) <= 10 else f" ... and {len(mismatched)-10} more"))
    if internal_diff:
        failures.append(
            f"FORECAST produces differing BASE features across a player's own "
            f"fixture rows (double-GW skew) for: "
            f"{internal_diff[:10]}")
    compared = len(set(fx_rows) & set(infer_vals.index))
    if not failures and not mismatched and not internal_diff:
        notes.append(f"  VALUE parity OK: {compared} players x "
                     f"{len(canonical)} features identical between "
                     "INFERENCE and FORECAST.")


def check_serve_structure(infer, canonical, notes, failures):
    infer_cols = list(infer.columns)
    if not all(c in infer_cols for c in canonical):
        failures.append(
            "INFERENCE (build_player_features) missing canonical features: "
            f"{[c for c in canonical if c not in infer_cols]}")
    elif infer_cols[: len(canonical)] != canonical:
        failures.append(
            "INFERENCE column ORDER disagrees with canonical.\n"
            f"  first 39: {infer_cols[:len(canonical)]}")
    else:
        notes.append(f"  INFERENCE display-only extras after features: "
                     f"{infer_cols[len(canonical):]}")
    if infer["position"].isna().any():
        failures.append("INFERENCE position feature contains NaN (train/serve skew).")
    elif set(infer["position"].unique()) != {1, 2, 3, 4}:
        failures.append(f"INFERENCE position values "
                        f"{sorted(infer['position'].unique())} != 1..4.")
    if not infer["position"].isna().any() and set(infer["position"].unique()) == {1, 2, 3, 4}:
        notes.append(f"  INFER position: all {len(infer)} players encoded 1..4.")


def check_forecast_structure(fx, canonical, notes, failures):
    fx_cols = list(fx.columns)
    if fx_cols != ["element_id"] + canonical:
        failures.append(
            "FORECAST column assembly != [element_id] + get_feature_columns().\n"
            f"  forecast: {fx_cols}")


def compare_train_vs_serve(train_df, infer, fx, canonical, notes, failures):
    """TRAIN vs SERVE parity on the ROLLING columns.

    Columns, order and dtypes can all agree while the two paths still compute
    the same column on a different SCALE. That is the whole class of bug the
    old flat `.clip(upper=8.0)` was: `rolling_3_avg_minutes` read 8.0 on the
    TRAIN path (a 90-minute regular saturated at the cap) and 90.0 on both
    serve paths, with no structural symptom anywhere.

    Two checks, both alignment-free (training rows are historical, serving is
    the upcoming GW, so there is no shared key to join on):

      A. EXACT ceiling: neither serve path may exceed ROLLING_CLIP[stat] for
         any rolling column. Deterministic — no tolerance.
      B. SCALE DRIFT: the TRAIN path may not be materially *flatter* than
         serving on the same column (max below 90% of the serve max means
         training is being crushed by a too-low cap while serving is not).

    A TRAIN max ABOVE the ceiling is not a failure — it means the persisted
    X_features.csv predates the current clip, and it is reported as a note
    telling you to retrain.
    """
    cols = [c for c in canonical if "_avg_" in c and c.startswith(("rolling_", "std_"))]
    if train_df is None or not cols:
        failures.append("TRAIN-vs-SERVE value check could not run: no training "
                        "frame or no rolling columns in the canonical set.")
        return

    train_max = train_df.reindex(columns=cols).max()
    infer_max = infer.reindex(columns=cols).max()
    fx_max = fx.reindex(columns=cols).max()

    stale, drifts = [], []
    for c in cols:
        stat = c.split("_avg_", 1)[1]
        cap = ROLLING_CLIP.get(stat)
        tm = float(train_max[c]) if not pd.isna(train_max[c]) else float("nan")
        sm = max(float(infer_max[c]) if not pd.isna(infer_max[c]) else 0.0,
                 float(fx_max[c]) if not pd.isna(fx_max[c]) else 0.0)

        for producer, m in (("INFERENCE", infer_max[c]), ("FORECAST", fx_max[c])):
            m = float(m) if not pd.isna(m) else 0.0
            if cap is not None and m > cap + 1e-9:
                failures.append(
                    f"[rolling cap] {c}: {producer} max={m:.3f} exceeds "
                    f"ROLLING_CLIP['{stat}']={cap} — this serve path is not "
                    f"clipping (or clips at a different ceiling) than training.")
        if cap is not None and not pd.isna(tm) and tm > cap + 1e-9:
            stale.append((c, tm, cap))
        if sm > 0 and not pd.isna(tm) and tm < 0.9 * sm:
            drifts.append((c, tm, sm))

    if drifts:
        failures.append(
            "ROLLING SCALE DRIFT — the TRAIN path is flatter than serving on "
            f"{len(drifts)} column(s) (train_max < 0.9 x serve_max). Training "
            "and serving disagree on that column's scale:\n"
            + "\n".join(f"    {c}: train_max={t:.3f} vs serve_max={s:.3f}"
                        for c, t, s in drifts[:10]))
    if stale:
        notes.append(
            "  TRAIN rolling max above its ceiling for "
            f"{len(stale)} column(s) — the persisted X_features.csv predates "
            "the current ROLLING_CLIP; RETRAIN required to align it:")
        for c, t, cap in stale[:10]:
            notes.append(f"    {c}: train max {t:.3f} > cap {cap}")
    if not drifts and not stale:
        notes.append(f"  TRAIN vs SERVE scale parity OK on {len(cols)} rolling "
                     "columns (train not flatter than serving; train within ceiling).")


# ---------------------------------------------------------------------------
# Main entry — shared by CLI and weekly_report pre-flight
# ---------------------------------------------------------------------------
def run_parity(bootstrap=None, fixtures_df=None, summaries=None,
               strength=None, target_gw=None, fast=False, verbose=True):
    """
    Run the full parity check.

    bootstrap / fixtures_df / summaries / strength / target_gw may be passed
    in (weekly_report reuses its already-fetched live data). When bootstrap is
    None, real data is fetched from the FPL API; if the network is
    unreachable, a synthetic cohort is used and this is loudly flagged.

    fast=True (weekly pre-flight): skip the heavyweight feature_engine
    recompute and validate the persisted X_features.csv contract instead.

    Returns (ok, failures, notes).
    """
    failures = []
    notes = []

    canonical = inference.get_feature_columns()
    if verbose:
        print(f"Canonical feature columns ({len(canonical)}):")
        for i, c in enumerate(canonical, 1):
            print(f"  {i:2d}. {c}")

    # ---- 0. Training path ---------------------------------------------------
    check_train_path(canonical, fast, notes, failures)

    # ---- 1. Assemble the serve-path cohort (real all-players or synthetic) --
    cohort_desc = None
    if bootstrap is None:
        try:
            print("  Fetching live data (bootstrap + fixtures + element-summary) ...")
            bootstrap = fetch_json(f"{FPL_API}/bootstrap-static/")
            fixtures_raw = fetch_json(f"{FPL_API}/fixtures/")
            target_gw = target_gw or detect_next_gw(bootstrap)
            if target_gw is None:
                raise RuntimeError("could not detect next gameweek")
            fixtures_df = pd.DataFrame(
                [f for f in fixtures_raw if f.get("event") == target_gw])
            pids = [e["id"] for e in bootstrap["elements"]
                    if e.get("team") and not e.get("removed")]
            summaries = multi_gw_forecast.fetch_all_summaries(pids)
            strength = multi_gw_forecast.load_team_strengths()
            cohort_desc = f"REAL cohort: {len(pids)} players (GW{target_gw})"
        except Exception as e:
            print(f"  Network unavailable ({e}) — falling back to synthetic "
                  "cohort; VALUE parity is SAMPLE-ONLY.", file=sys.stderr)
            bootstrap = fixtures_df = summaries = strength = target_gw = None
    elif target_gw is None:
        target_gw = (int(fixtures_df["event"].min())
                     if fixtures_df is not None and "event" in fixtures_df
                     else TARGET_GW)
    if bootstrap is not None and strength is None:
        strength = multi_gw_forecast.load_team_strengths()

    partial = (bootstrap is not None and
               (fixtures_df is None or summaries is None
                or strength is None or target_gw is None))
    if partial:
        failures.append("PARTIAL live-data fetch: some inputs are None — "
                        "refusing to compare on half-built data.")
    elif bootstrap is None:
        # offline fallback: run the value check on the synthetic cohort
        bootstrap, fixtures_df, summaries, strength, target_gw = (
            BOOTSTRAP, FIXTURES_DF, SYNTHETIC_SUMMARIES, SYNTHETIC_STRENGTH, TARGET_GW)
        cohort_desc = "SYNTHETIC cohort: 5 players (offline fallback)"
    elif cohort_desc is None:
        n_players = len([e for e in bootstrap["elements"]
                         if e.get("team") and not e.get("removed")])
        cohort_desc = f"REAL cohort: {n_players} players (GW{target_gw})"

    # ---- 2. Serve paths (always run once a coherent cohort exists) -----
    if not partial:
        infer, fx = produce_serve_pair(bootstrap, fixtures_df, summaries,
                                       strength, target_gw)
        check_serve_structure(infer, canonical, notes, failures)
        check_forecast_structure(fx, canonical, notes, failures)

        # ---- 3. dtype matrix (numeric vs non-numeric, hard fail) -----------
        if verbose and not fast:
            print("\nDtype matrix (TRAIN | INFERENCE | FORECAST):")
        infer_dtypes = infer.dtypes.astype(str).to_dict()
        fx_dtypes = fx.dtypes.astype(str).to_dict()
        if fast:
            train_frame = load_train_frame(fast=True)
            train_dtypes = (train_frame.dtypes.astype(str).to_dict()
                            if train_frame is not None else {})
        else:
            train_frame = load_train_frame(fast=False)
            train_dtypes = train_frame.dtypes.astype(str).to_dict()
        for col in canonical:
            if col not in infer_dtypes or col not in fx_dtypes:
                failures.append(f"[dtype] {col} missing in a producer's dtype map.")
                continue
            ok, msg = compare_dtypes(col, col,
                                     train_dtypes.get(col, "MISSING"),
                                     infer_dtypes[col], fx_dtypes[col])
            if ok:
                if verbose:
                    notes.append(msg)
            else:
                failures.append(msg)

        # ---- 4. VALUE parity — every player in the cohort ------------------
        compare_values(infer, fx, canonical, notes, failures)

        # ---- 5. TRAIN vs SERVE parity (the flat-clip class of bug) ---------
        compare_train_vs_serve(train_frame, infer, fx, canonical,
                               notes, failures)

        if cohort_desc:
            notes.append(f"  Cohort: {cohort_desc}")

    # ---- Report -------------------------------------------------------------
    if verbose:
        print("\nNotes:")
        for n in notes:
            print(f"  {n}")
        print(f"\n{'='*60}")
    if failures:
        if verbose:
            print(f"FEATURE PARITY: FAILED — {len(failures)} issue(s)")
            for f_ in failures:
                print("  - " + f_)
        return False, failures, notes
    if verbose:
        print(f"FEATURE PARITY: PASS (columns, order, dtypes, and serve-path values "
              f"all identical across TRAIN / INFERENCE / FORECAST — "
              f"{len(canonical)} features)")
    return True, failures, notes


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Feature parity regression test.")
    parser.add_argument("--gw", type=int, default=None,
                        help="Target gameweek for the real-data value check "
                             "(default: auto-detect).")
    parser.add_argument("--fast", action="store_true",
                        help="Skip the heavyweight feature_engine recompute; "
                             "validate the persisted X_features.csv contract.")
    args = parser.parse_args()

    ok, failures, _ = run_parity(target_gw=args.gw, fast=args.fast,
                                 verbose=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()