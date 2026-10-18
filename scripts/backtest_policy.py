#!/usr/bin/env python3
"""
backtest_policy.py — WALK-FORWARD PREDICTION HARNESS for a past season.

Purpose (Phase 0 of the Geromball hardening work): produce honest, leakage-free
model predictions for every (player, gameweek) of a historical season, so that
DECISION POLICIES (safe vs aggressive vs chase) can be compared on real
outcomes. src/backtest.py — which just predicts each player's own mean past
total_points — cannot serve this purpose.

Why it reuses feature_engine.build_features
-------------------------------------------
Every engineered feature in that module is causal by construction: rolling and
season-to-date stats are SHIFT(1)-ed within (element, season), and raw same-GW
performance columns are dropped. So a feature matrix built from the FULL season
is, at row (element, season, round=N), a function of GWs < N only — there is no
future information in it. That means the harness needs no per-GW reslicing: one
build_features per season yields the identical 43-column vector that live
serving would have produced before GW N. scripts/verify_sorting.py already
guards this property.

Everything is written under data/experimental/ (never data/processed/), so the
committed prediction artifacts are not touched.

Usage:
    python3 scripts/backtest_policy.py --season 2025-26 --report-only
    python3 scripts/backtest_policy.py --seasons 2024-25,2025-26
"""

import argparse
import os
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from data_loader import clean_merged_gw                      # noqa: E402
from feature_engine import build_features                    # noqa: E402
from inference import get_feature_columns, load_models       # noqa: E402

RAW_DIR = os.path.join(ROOT, "data", "raw")
MODELS_DIR = os.path.join(ROOT, "models")
CACHE_DIR = os.path.join(ROOT, "data", "experimental", "backtest_cache")


# ---------------------------------------------------------------------------
# Stage A — season feature matrix (cached)
# ---------------------------------------------------------------------------

def _stage_tmp_inputs(tmp_dir, season):
    """
    Write the three files feature_engine._load_raw expects, for ONE season.

    training_data.csv must go through data_loader.clean_merged_gw — the exact
    preprocessing the committed training_data.csv went through (drop lookahead
    columns like xP, drop minutes==0 rows, parse string stats to float).
    Skipping it would silently change the feature distribution.
    """
    gw = pd.read_csv(os.path.join(RAW_DIR, season, "merged_gw.csv"))
    gw = clean_merged_gw(gw, season)
    gw.to_csv(os.path.join(tmp_dir, "training_data.csv"), index=False)

    teams = pd.read_csv(os.path.join(RAW_DIR, season, "teams.csv"))
    teams["season"] = season
    teams.to_csv(os.path.join(tmp_dir, "teams_strength.csv"), index=False)

    fixtures = pd.read_csv(os.path.join(RAW_DIR, season, "fixtures.csv"))
    fixtures["season"] = season
    fixtures.to_csv(os.path.join(tmp_dir, "fixtures_all.csv"), index=False)


def build_season_matrix(season, cache_dir=CACHE_DIR, rebuild=False):
    """
    Return the (43 features + element/season/round + total_points/selected/...)
    matrix for `season`, cached as CSV under data/experimental/backtest_cache/.
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"features_{season}.csv")
    if os.path.exists(cache_path) and not rebuild:
        return pd.read_csv(cache_path)

    tmp_dir = tempfile.mkdtemp(prefix=f"bt_{season}_")
    try:
        _stage_tmp_inputs(tmp_dir, season)
        X, y, meta, _weights = build_features(tmp_dir, verbose=False)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # build_features does not carry identity/outcome columns; re-attach the ones
    # a policy simulation needs. A double gameweek gives one (element, round)
    # TWO rows on both sides, so the join key carries an occurrence ordinal —
    # without it the merge fans out 2x2 and the row count no longer matches y.
    raw = clean_merged_gw(
        pd.read_csv(os.path.join(RAW_DIR, season, "merged_gw.csv")), season)
    keep = ["element", "round", "position", "team", "value", "selected",
            "total_points", "was_home", "opponent_team"]
    raw = raw[keep].copy()
    # Prefix everything except the join keys: X already owns `position` (the
    # numeric encoding) and concatenating both would leave two columns of that
    # name, with the string one winning the lookup.
    raw = raw.rename(columns={c: f"raw_{c}" for c in keep
                              if c not in ("element", "round")})
    for frame in (meta, raw):
        frame["_occ"] = frame.groupby(["element", "round"]).cumcount()
    df = meta.merge(raw, on=["element", "round", "_occ"], how="left")
    df = df.drop(columns=["_occ", "raw_total_points"])
    df["total_points"] = y.to_numpy()
    df["season"] = season

    cols = get_feature_columns()
    # POSITIONAL, not label, alignment. build_features drops GW1 rows and keeps
    # the pre-drop index, so X.index is 1..N *with holes*, while `df` here comes
    # out of a merge with a fresh 0..N-1 index. concat(axis=1) would align on
    # labels: it takes the index union (inventing NaN rows) and pairs df[i] with
    # X[i] — a different player, one round later. That silently scored every
    # prediction against the wrong gameweek. meta and X are row-aligned, so
    # resetting both to 0..N-1 restores the intended pairing.
    df = pd.concat([df.reset_index(drop=True), X[cols].reset_index(drop=True)],
                   axis=1)
    # Fail loud if the positional pairing ever drifts again: row i of the merged
    # frame must still be row i of the feature matrix. `round` is duplicated
    # here (identity column + feature #3, same values) so compare the first.
    assert len(df) == len(X) and (
        df["round"].to_numpy()[:, 0] == X["round"].to_numpy()).all(), (
        "backtest feature/identity misalignment — positional concat broken")
    # `round` exists on both sides (an identity column from metadata and
    # feature #3). Same values, but a duplicate name breaks sklearn.
    df = df.loc[:, ~df.columns.duplicated()]
    df.to_csv(cache_path, index=False)
    return df


# ---------------------------------------------------------------------------
# Stage B — predictions
# ---------------------------------------------------------------------------

def predict_season(season, cache_dir=CACHE_DIR, models_dir=MODELS_DIR,
                   rebuild=False):
    """
    Walk-forward predictions for one season.

    The model is the committed ensemble (Ridge + LightGBM, 0.5/0.5 — mirrors
    inference.run_prediction and multi_gw_forecast exactly). No retrain.

    Deliberately NOT applied: the live path's chance_multiplier availability
    discount and the data/overrides.json xM overrides. Both are post-hoc,
    availability-only adjustments that scale every candidate the same way in a
    given GW; they would not change which policy wins, and reproducing them
    historically needs per-GW injury news that this repo does not store.
    """
    df = build_season_matrix(season, cache_dir=cache_dir, rebuild=rebuild)
    ridge, lgb_predict = load_models(models_dir)
    cols = get_feature_columns()

    X = df[cols].astype(float)
    df["pred_ridge"] = ridge.predict(X)
    df["pred_lgbm"] = lgb_predict(X)
    df["pred"] = 0.5 * df["pred_ridge"] + 0.5 * df["pred_lgbm"]
    return df


# ---------------------------------------------------------------------------
# Stage C — accuracy report
# ---------------------------------------------------------------------------

def accuracy_by_gw(df, season):
    """Per-GW MAE / RMSE / Spearman + the prediction-compression diagnostic."""
    rows = []
    for gw, g in df.groupby("round"):
        if len(g) < 20:
            continue
        err = g["pred"] - g["total_points"]
        sp = g["pred"].corr(g["total_points"], method="spearman")
        rows.append({
            "gw": int(gw), "n": len(g),
            "mae": float(np.abs(err).mean()),
            "rmse": float(np.sqrt((err ** 2).mean())),
            "spearman": float(sp) if pd.notna(sp) else np.nan,
            "bias": float(err.mean()),
            "std_pred": float(g["pred"].std()),
            "std_actual": float(g["total_points"].std()),
        })
    rep = pd.DataFrame(rows)
    return rep


def print_report(df, season):
    rep = accuracy_by_gw(df, season)
    if rep.empty:
        print(f"\n{season}: tidak ada GW dengan cukup baris untuk dievaluasi.")
        return rep

    print(f"\n{'=' * 72}")
    print(f"BACKTEST ACCURACY — {season} (walk-forward, model apa adanya)")
    print("=" * 72)
    print(f"Rows: {len(df):,} | GW: {int(rep.gw.min())}-{int(rep.gw.max())} "
          f"| Players/GW avg: {rep.n.mean():.0f}")
    print(f"\n{'GW':>4}{'N':>6}{'MAE':>8}{'RMSE':>8}{'SPEAR':>8}{'BIAS':>8}"
          f"{'sPred':>8}{'sAct':>8}")
    print("-" * 58)
    for _, r in rep.iterrows():
        print(f"{r.gw:>4}{r.n:>6}{r.mae:>8.3f}{r.rmse:>8.3f}"
              f"{r.spearman:>8.3f}{r.bias:>8.3f}{r.std_pred:>8.2f}"
              f"{r.std_actual:>8.2f}")
    print("-" * 58)
    print(f"{'ALL':>4}{len(df):>6}{np.abs(df.pred - df.total_points).mean():>8.3f}"
          f"{np.sqrt(((df.pred - df.total_points) ** 2).mean()):>8.3f}"
          f"{df.pred.corr(df.total_points, method='spearman'):>8.3f}"
          f"{(df.pred - df.total_points).mean():>8.3f}"
          f"{df.pred.std():>8.2f}{df.total_points.std():>8.2f}")
    print("\nCatatan: sPred << sAct = prediksi terkompresi (diagnosis yang sama "
          "dengan\nscripts/core_insights/experiment_s2.py). Ini plafon nyata "
          "untuk strategi ceiling.")
    return rep


def main():
    ap = argparse.ArgumentParser(
        description="Walk-forward prediction harness for a past season.")
    ap.add_argument("--season", default="2025-26")
    ap.add_argument("--seasons", default=None,
                    help="Comma-separated list; overrides --season.")
    ap.add_argument("--models-dir", default=MODELS_DIR)
    ap.add_argument("--cache-dir", default=CACHE_DIR)
    ap.add_argument("--rebuild", action="store_true",
                    help="Ignore the cached feature matrix and rebuild.")
    ap.add_argument("--report-only", action="store_true",
                    help="Print the accuracy report only (default behaviour).")
    args = ap.parse_args()

    seasons = ([s.strip() for s in args.seasons.split(",")]
               if args.seasons else [args.season])

    for season in seasons:
        df = predict_season(season, cache_dir=args.cache_dir,
                            models_dir=args.models_dir, rebuild=args.rebuild)
        rep = print_report(df, season)
        if not rep.empty:
            out = os.path.join(args.cache_dir, f"accuracy_{season}.csv")
            rep.to_csv(out, index=False)
            print(f"\nPer-GW accuracy → {out}")


if __name__ == "__main__":
    main()
