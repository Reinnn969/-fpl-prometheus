"""Idea C: feature engineering — and the train/serve skew found in exp04.

exp04 measured that production's stage-2 is trained on PLAYED-ONLY rolling
windows while the serve path computes DNP-DILUTED ones (element-summary has a
row for every gameweek, bench rows included). 30.8% of rows differ, by 8.8
minutes on average. That is not a modelling choice, it is a bug in the feature
contract, and it is worth more than any new interaction term.

Three variants, all on the production 43-column architecture so the comparison
is one-variable-at-a-time:

  C1  skew fix      rebuild the whole feature matrix with DNP-diluted rolling
                    windows, which is what the serve path already produces.
  C2  interactions  add xG*xA-style interaction terms: attacking output vs
                    opponent defence strength, and 3-vs-5 GW momentum.
  C3  both          C1 features plus C2 additions.

Nothing here changes the model class, so a win is attributable to the features.
"""

import os
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb
import joblib
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
import exp02_ideaA_playprob as A

sys.path.insert(0, H.SRC)
import feature_engine as fe
from inference import load_models, get_feature_columns


def build_matrix(dnp_diluted, interactions):
    """Rebuild the full feature matrix from raw with the chosen semantics."""
    fp = A.load_full_pool()
    teams = pd.read_csv(os.path.join(H.PROC, "teams_strength.csv"))

    df = fp.copy()
    df = fe._compute_transfer_velocity(df)
    # congestion_factor and price_velocity_momentum are in UNSERVED_COLS and
    # are dropped before the matrix is returned, so skip computing them: they
    # need the `team` column that load_full_pool drops, and building them only
    # to throw them away would fail for no benefit.
    df = fe._clean_raw(df)

    if dnp_diluted:
        # Keep bench rows in the window: this is what element-summary gives
        # the serve path.
        df = fe._compute_rolling_features(df)
        df = fe._compute_std_features(df)
        df = fe._compute_form_feature(df)
        df = fe._compute_differential_features(df)
    else:
        # Production semantics: drop bench rows first, then window.
        df = df[df["minutes"] > 0].copy()
        df = fe._compute_rolling_features(df)
        df = fe._compute_std_features(df)
        df = fe._compute_form_feature(df)
        df = fe._compute_differential_features(df)

    df = fe._compute_opponent_features(df, teams)
    df = fe._compute_player_season_weight(df)

    if interactions:
        r3g = df["rolling_3_avg_expected_goals"].fillna(0)
        r3a = df["rolling_3_avg_expected_assists"].fillna(0)
        oppd = df["opp_defence_strength"].fillna(df["opp_defence_strength"].median())
        oppa = df["opp_attack_strength"].fillna(df["opp_attack_strength"].median())
        df["xgxa_vs_opp_defence"] = (r3g + r3a) * (100.0 / (oppd + 1.0))
        df["xg_vs_opp_defence"] = r3g * (100.0 / (oppd + 1.0))
        df["cs_vs_opp_attack"] = (df["rolling_3_avg_clean_sheets"].fillna(0)
                                  * (100.0 / (oppa + 1.0)))
        df["points_trend_3v5"] = (df["rolling_3_avg_total_points"].fillna(0)
                                  - df["rolling_5_avg_total_points"].fillna(0))
        df["minutes_trend_3v5"] = (df["rolling_3_avg_minutes"].fillna(0)
                                   - df["rolling_5_avg_minutes"].fillna(0))
        df["bps_per_minute"] = (df["rolling_3_avg_bps"].fillna(0)
                                / (df["rolling_3_avg_minutes"].fillna(0) + 1.0))
        df["xg_per_minute"] = (r3g / (df["rolling_3_avg_minutes"].fillna(0) + 1.0))

    df = df[df["round"] > 1].copy()
    # Keep the played/bench label: _drop_raw_columns removes `minutes` because
    # it is a post-match column, but the evaluation needs it to restrict
    # scoring to the same played pool production is judged on.
    played = (df["minutes"] > 0).astype(int)
    df = fe._drop_raw_columns(df)
    df = fe._encode_position(df)
    df = df.drop(columns=["season_order"], errors="ignore")
    df = df.drop(columns=[c for c in fe.UNSERVED_COLS if c in df.columns],
                 errors="ignore")

    y = df["total_points"].copy()
    meta = df[["element", "season", "round"]].copy()
    meta["minutes"] = played.values
    w = df["sample_weight"].copy()
    feat = [c for c in df.columns
            if c not in ["total_points", "element", "season", "sample_weight"]]
    return df[feat].copy(), y, meta, w


def fit(X, y, meta, w):
    """Train and score on the PLAYED pool only.

    The DNP-diluted variants are built on the full pool (bench rows kept so the
    rolling windows see them), which means their matrix also CONTAINS the bench
    rows. Scoring them over that matrix would compare them against production
    on 29,065 rows instead of 11,198 — and 61% of those extra rows are y in
    {-1, 0}, which are trivially rankable. That inflates rho to ~0.71 and is a
    metric artifact, not a model gain. Filter to minutes>0 before scoring so
    every variant is judged on the same rows production is judged on.
    """
    tr = meta["season"].isin(H.TRAIN_SEASONS).values
    va = meta["season"].isin(H.VAL_SEASONS).values
    te = meta["season"].isin(H.TEST_SEASONS).values

    # Drop bench rows from train and test. (The windows were already computed
    # over them, which is the point of the DNP-diluted variant.)
    if "minutes" in meta.columns:
        played = (meta["minutes"] > 0).values
        tr = tr & played
        te = te & played
        va = va & played

    ridge = Pipeline([("i", SimpleImputer(strategy="median")),
                      ("s", StandardScaler()),
                      ("r", Ridge(alpha=1.0))])
    ridge.fit(X[tr], y[tr], r__sample_weight=w[tr])

    m = lgb.LGBMRegressor(
        objective="regression", metric="mae", num_leaves=31,
        min_data_in_leaf=30, learning_rate=0.05, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.8, n_estimators=800,
        random_state=42, verbose=-1, n_jobs=-1)
    m.fit(X[tr], y[tr], sample_weight=w[tr],
          eval_set=[(X[va], y[va])],
          callbacks=[lgb.early_stopping(30, verbose=False)])
    pred = 0.5 * ridge.predict(X[te]) + 0.5 * m.predict(
        X[te], num_iteration=m.best_iteration_)
    return pred, meta.loc[te, "round"].values, y[te].values, int(te.sum())


def main():
    X0, y0, m0, w0 = H.load_all()
    ridge, lgb_predict = load_models(H.MODELS)
    _, _, te0 = H.split(m0)
    base_pred = 0.5 * ridge.predict(X0[te0]) + 0.5 * lgb_predict(X0[te0])
    rows = [H.score(y0[te0], base_pred, m0.loc[te0, "round"].values,
                    "production (43 cols, played-only)")]

    for name, dnp, inter in [
        ("C1  DNP-diluted windows (skew fix)", True, False),
        ("C2  +6 interaction features", False, True),
        ("C3  DNP-diluted + interactions", True, True),
    ]:
        print(f"\n--- building {name} ---")
        X, y, meta, w = build_matrix(dnp, inter)
        print(f"    {X.shape[1]} features, {len(X):,} rows")
        pred, rounds, yt, n = fit(X, y, meta, w)
        print(f"    scored on {n:,} played rows")
        rows.append(H.score(yt, pred, rounds, name))

    df = H.report(rows)
    df.to_csv(os.path.join(H.OUT, "exp05_ideaC_results.csv"), index=False)


if __name__ == "__main__":
    main()
