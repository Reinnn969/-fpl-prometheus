"""Idea A: learn P(plays) and use it as a multiplier on production's prediction.

Why this and not a full hurdle model: production's stage-2 (the 43-column
ensemble) is already good at "how many points does this player score when he
plays". The failure measured in exp01 is upstream of that — the model gives a
15-minute cameo 2.17 predicted points against an actual 1.20, because 59.5% of
historical rows are bench rows and `data_loader` deletes every one of them
before training. The model literally never saw a player who would not play.

So: keep production's regression untouched, and multiply it by a probability
of playing. That is a one-model change, it keeps the 43-column contract intact,
and the multiplier is exactly the correction the diagnosis calls for.

Two variants of the multiplier:
  p0  = P(minutes > 0)   — plays at all
  p30 = P(minutes > 30)  — plays a meaningful part

And two ways to apply it:
  hard  : pred * p                    (full multiplication)
  soft  : pred * (a + (1-a) * p)      (a floor, so a nailed starter is barely
                                       touched while a bench player collapses)

The stage-1 features are built with DNP-DILUTED rolling semantics — bench rows
included in the window — because that is what the serve path produces:
`inference.build_player_features` reads element-summary history, which
contains a row for every gameweek including the 0-minute ones. Training stage 1
on played-only windows would recreate the very skew this is meant to fix.
"""

import os
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, brier_score_loss

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H

sys.path.insert(0, H.SRC)
import feature_engine as fe
from inference import load_models

SEASONS = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]


def load_full_pool():
    frames = []
    for s in SEASONS:
        d = pd.read_csv(os.path.join(H.PROJECT, "data", "raw", s, "merged_gw.csv"))
        d["season"] = s
        frames.append(d)
    fp = pd.concat(frames, ignore_index=True)
    drop = ["name", "xP", "modified", "kickoff_time", "team_h_score",
            "team_a_score", "GW", "team", "fixture",
            "transfers_balance", "transfers_in", "transfers_out",
            "mng_clean_sheets", "mng_draw", "mng_goals_scored", "mng_loss",
            "mng_underdog_draw", "mng_underdog_win", "mng_win",
            "clearances_blocks_interceptions", "defensive_contribution",
            "recoveries", "tackles"]
    fp = fp.drop(columns=[c for c in drop if c in fp.columns])
    for c in fe.FILL_ZERO_COLS:
        if c in fp.columns:
            fp[c] = fp[c].fillna(0)
    for c in ["ict_index", "influence", "creativity", "threat",
              "expected_goals", "expected_assists",
              "expected_goal_involvements", "expected_goals_conceded"]:
        if c in fp.columns and fp[c].dtype == object:
            fp[c] = pd.to_numeric(fp[c], errors="coerce")
    return fp


def build_stage1(fp, teams):
    """Serve-consistent stage-1 matrix: windows include bench rows."""
    df = fp.copy()
    df = fe._encode_position(df)
    df = fe._compute_rolling_features(df)      # rolling over ALL rows
    df = fe._compute_std_features(df)
    df = fe._compute_form_feature(df)
    df = fe._compute_opponent_features(df, teams)
    df = fe._compute_player_season_weight(df)

    df = df.sort_values(["element", "season_order", "round"]).reset_index(drop=True)
    if "starts" not in df.columns:
        df["starts"] = 0.0
    g = df.groupby(["element", "season"], sort=False)
    df["rolling_3_avg_starts"] = g["starts"].transform(
        lambda x: x.rolling(3, min_periods=1).mean().shift(1))
    df["rolling_5_avg_starts"] = g["starts"].transform(
        lambda x: x.rolling(5, min_periods=1).mean().shift(1))
    df["prev_starts"] = g["starts"].shift(1)
    df["prev_played"] = (g["minutes"].shift(1) > 0).astype(float)
    df["prev_minutes"] = g["minutes"].shift(1)

    # "played at all" is not predictable at GW1; production drops those too.
    df = df[df["round"] > 1].reset_index(drop=True)

    labels = df[["element", "season", "round", "position", "minutes",
                 "total_points"]].copy()
    labels["p0"] = (df["minutes"] > 0).astype(int)
    labels["p30"] = (df["minutes"] > 30).astype(int)

    exclude = set(fe.RAW_PERF_COLS) | {"total_points", "element", "season",
                                       "season_order", "sample_weight"}
    cols = [c for c in df.columns if c not in exclude]
    return labels, df[cols].reset_index(drop=True)


def train_clf(Xtr, ytr, wtr, Xv, yv, label):
    pos = max(int((ytr == 1).sum()), 1)
    neg = int((ytr == 0).sum())
    m = lgb.LGBMClassifier(
        objective="binary", metric="auc", learning_rate=0.05,
        num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8,
        bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
        n_estimators=1200, random_state=42, verbose=-1, n_jobs=-1,
        scale_pos_weight=neg / pos)
    m.fit(Xtr, ytr, sample_weight=wtr, eval_set=[(Xv, yv)],
          eval_metric="auc",
          callbacks=[lgb.early_stopping(40, verbose=False)])
    p = m.predict_proba(Xv, num_iteration=m.best_iteration_)[:, 1]
    print(f"  {label}: val AUC={roc_auc_score(yv, p):.4f} "
          f"trees={m.best_iteration_}")
    return m


def main():
    print("=" * 78)
    print("STAGE 1 — build full-pool matrix (bench rows INCLUDED)")
    print("=" * 78)
    fp = load_full_pool()
    teams = pd.read_csv(os.path.join(H.PROC, "teams_strength.csv"))
    labels, X1 = build_stage1(fp, teams)
    print(f"  full pool: {labels.shape[0]:,} rows, {X1.shape[1]} features")
    print(f"  plays>0 rate: {labels['p0'].mean():.3f} | "
          f"plays>30 rate: {labels['p30'].mean():.3f}")

    m_tr = labels["season"].isin(H.TRAIN_SEASONS).values
    m_va = labels["season"].isin(H.VAL_SEASONS).values
    m_te = labels["season"].isin(H.TEST_SEASONS).values
    w1 = np.where(labels.groupby(["element", "season"])["round"]
                  .transform("count") < 7, 0.3, 1.0)

    print("\n" + "=" * 78)
    print("STAGE 2 — train the two play-probability classifiers")
    print("=" * 78)
    clf = {}
    for tgt in ("p0", "p30"):
        clf[tgt] = train_clf(X1[m_tr], labels[tgt][m_tr], w1[m_tr],
                             X1[m_va], labels[tgt][m_va], tgt)
        p_te = clf[tgt].predict_proba(X1[m_te],
                                      num_iteration=clf[tgt].best_iteration_)[:, 1]
        print(f"    test AUC={roc_auc_score(labels[tgt][m_te], p_te):.4f} "
              f"Brier={brier_score_loss(labels[tgt][m_te], p_te):.4f}")

    # Baselines: how much of this is just "did he play last week"?
    for tgt in ("p0", "p30"):
        for nm, s in [("prev_played", X1.loc[m_te, "prev_played"]),
                      ("roll3_minutes/90", X1.loc[m_te, "rolling_3_avg_minutes"] / 90.0)]:
            try:
                print(f"    baseline {nm:<18} AUC="
                      f"{roc_auc_score(labels[tgt][m_te], s):.4f}")
            except ValueError:
                pass

    print("\n" + "=" * 78)
    print("STAGE 3 — combine with production regression (played pool)")
    print("=" * 78)
    X, y, meta, w = H.load_all()
    _, _, te = H.split(meta)
    ridge, lgb_predict = load_models(H.MODELS)
    prod = 0.5 * ridge.predict(X[te]) + 0.5 * lgb_predict(X[te])

    # Align stage-1 predictions to the production test rows.
    key1 = list(zip(labels["element"], labels["season"], labels["round"]))
    idx = {(a, b, c): i for i, (a, b, c) in enumerate(key1)}
    key_p = list(zip(meta.loc[te, "element"], meta.loc[te, "season"],
                     meta.loc[te, "round"]))
    pos = np.array([idx[k] for k in key_p])
    p0 = clf["p0"].predict_proba(X1.iloc[pos],
                                 num_iteration=clf["p0"].best_iteration_)[:, 1]
    p30 = clf["p30"].predict_proba(X1.iloc[pos],
                                   num_iteration=clf["p30"].best_iteration_)[:, 1]

    rounds = meta.loc[te, "round"].values
    yt = y[te].values
    rows = [H.score(yt, prod, rounds, "production (baseline)")]
    rows.append(H.score(yt, prod * p0, rounds, "A1  prod * p0"))
    rows.append(H.score(yt, prod * p30, rounds, "A2  prod * p30"))
    for a in (0.5, 0.7, 0.85):
        rows.append(H.score(yt, prod * (a + (1 - a) * p0), rounds,
                            f"A3  prod*(a={a} + {(1-a):.2f}*p0)"))
    for a in (0.5, 0.7, 0.85):
        rows.append(H.score(yt, prod * (a + (1 - a) * p30), rounds,
                            f"A4  prod*(a={a} + {(1-a):.2f}*p30)"))
    df = H.report(rows)
    df.to_csv(os.path.join(H.OUT, "exp02_ideaA_results.csv"), index=False)

    print("\n  p0 distribution on the played test pool:",
          np.round(np.percentile(p0, [5, 25, 50, 75, 95]), 3))
    print("  production prediction std:", round(float(np.std(prod)), 3),
          "| actual std:", round(float(np.std(yt)), 3))


if __name__ == "__main__":
    main()
