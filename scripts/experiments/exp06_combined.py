"""Combine the two winners, and fix the level bias the multiplier introduces.

exp02 (Idea A) gave +0.0513 rho by multiplying production's prediction by
P(plays > 30). exp05 (Idea C1) gave +0.0162 by fixing the train/serve skew in
the rolling windows. They attack different things, so they may stack.

One problem to solve first. The multiplier is biased LOW: mean prediction drops
from 2.816 to 2.196 while the actual mean is 2.987. Ranking does not care (a
monotone transform leaves Spearman untouched), but the transfer planner uses
these numbers as absolute expected points — a uniform -0.8 would understate
every bench-boost gain and every hit.

So each combination is also fitted with a monotone recalibration on the
VALIDATION season: a single linear rescale, which cannot change the ranking by
construction. If rho moves under recalibration, something is wrong with the
harness.
"""

import os
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LinearRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
import exp02_ideaA_playprob as A
import exp05_ideaC_features as C

sys.path.insert(0, H.SRC)
from inference import load_models


def calibrate(pred_val, y_val, pred_test):
    """Fit a monotone (linear) map on validation, apply to test.

    A positive-slope linear map preserves order exactly, so the test rho is
    unchanged; only the level and scale are corrected.
    """
    lr = LinearRegression().fit(pred_val.reshape(-1, 1), y_val)
    return lr.predict(pred_test.reshape(-1, 1)), lr


def main():
    print("=" * 78)
    print("BUILD: stage-1 classifier on DNP-diluted features")
    print("=" * 78)
    fp = A.load_full_pool()
    teams = pd.read_csv(os.path.join(H.PROC, "teams_strength.csv"))
    labels, X1 = A.build_stage1(fp, teams)

    m_tr = labels["season"].isin(H.TRAIN_SEASONS).values
    m_va = labels["season"].isin(H.VAL_SEASONS).values
    w1 = np.where(labels.groupby(["element", "season"])["round"]
                  .transform("count") < 7, 0.3, 1.0)
    pos = max(int((labels["p30"][m_tr] == 1).sum()), 1)
    neg = int((labels["p30"][m_tr] == 0).sum())
    clf = lgb.LGBMClassifier(
        objective="binary", metric="auc", learning_rate=0.05, num_leaves=31,
        min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8,
        bagging_freq=1, lambda_l2=1.0, n_estimators=1200, random_state=42,
        verbose=-1, n_jobs=-1, scale_pos_weight=neg / pos)
    clf.fit(X1[m_tr], labels["p30"][m_tr], sample_weight=w1[m_tr],
            eval_set=[(X1[m_va], labels["p30"][m_va])], eval_metric="auc",
            callbacks=[lgb.early_stopping(40, verbose=False)])
    print(f"  stage-1 trained, trees={clf.best_iteration_}")

    def probs(meta, mask):
        key1 = {(a, b, c): i for i, (a, b, c) in enumerate(
            zip(labels["element"], labels["season"], labels["round"]))}
        k = [key1[(a, b, c)] for a, b, c in
             zip(meta.loc[mask, "element"], meta.loc[mask, "season"],
                 meta.loc[mask, "round"])]
        return clf.predict_proba(X1.iloc[k],
                                 num_iteration=clf.best_iteration_)[:, 1]

    print("\n" + "=" * 78)
    print("BASELINE: production features, played-only windows")
    print("=" * 78)
    X0, y0, meta0, w0 = H.load_all()
    _, va0, te0 = H.split(meta0)
    ridge, lgb_predict = load_models(H.MODELS)
    base = 0.5 * ridge.predict(X0) + 0.5 * lgb_predict(X0)
    rows = [H.score(y0[te0], base[te0], meta0.loc[te0, "round"].values,
                    "production")]

    print("\n" + "=" * 78)
    print("CANDIDATE: DNP-diluted features (C1) + P(plays>30) multiplier (A)")
    print("=" * 78)
    X1f, y1, meta1, w1f = C.build_matrix(dnp_diluted=True, interactions=False)
    print(f"  {X1f.shape[1]} features, {len(X1f):,} rows")
    # Restrict to played rows for training and scoring, matching production.
    played1 = (meta1["minutes"] > 0).values
    tr1 = meta1["season"].isin(H.TRAIN_SEASONS).values & played1
    va1 = meta1["season"].isin(H.VAL_SEASONS).values & played1
    te1 = meta1["season"].isin(H.TEST_SEASONS).values & played1

    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    r1 = Pipeline([("i", SimpleImputer(strategy="median")),
                   ("s", StandardScaler()), ("r", Ridge(alpha=1.0))])
    r1.fit(X1f[tr1], y1[tr1], r__sample_weight=w1f[tr1])
    g1 = lgb.LGBMRegressor(
        objective="regression", metric="mae", num_leaves=31,
        min_data_in_leaf=30, learning_rate=0.05, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.8, n_estimators=800,
        random_state=42, verbose=-1, n_jobs=-1)
    g1.fit(X1f[tr1], y1[tr1], sample_weight=w1f[tr1],
           eval_set=[(X1f[va1], y1[va1])],
           callbacks=[lgb.early_stopping(30, verbose=False)])
    c1 = 0.5 * r1.predict(X1f) + 0.5 * g1.predict(
        X1f, num_iteration=g1.best_iteration_)

    # Align the multiplier to each frame separately (element ids are the key).
    p_va0 = probs(meta0, va0)
    p_te0 = probs(meta0, te0)

    rounds_te0 = meta0.loc[te0, "round"].values
    yt0 = y0[te0].values
    rows.append(H.score(yt0, c1[te1], meta1.loc[te1, "round"].values,
                        "C1  DNP-diluted features"))

    a_te = base[te0] * p_te0
    a_va = base[va0] * p_va0
    rows.append(H.score(yt0, a_te, rounds_te0, "A   prod * p30"))

    # C1 features + multiplier, on the C1 prediction.
    c1a_te = c1[te1] * p_te0
    rows.append(H.score(yt0, c1a_te, rounds_te0, "A+C1  c1 * p30"))

    # Calibrated versions (monotone; rho must not move).
    a_cal, _ = calibrate(a_va, y0[va0].values, a_te)
    rows.append(H.score(yt0, a_cal, rounds_te0, "A + linear calibration"))

    # C1 predictions on validation, for calibrating the combined variant.
    c1_va = c1[va1]
    c1a_va = c1_va * p_va0
    c1a_cal, _ = calibrate(c1a_va, y1[va1].values, c1a_te)
    rows.append(H.score(yt0, c1a_cal, rounds_te0, "A+C1 + linear calibration"))

    df = H.report(rows)
    df.to_csv(os.path.join(H.OUT, "exp06_combined_results.csv"), index=False)

    print("\n" + "=" * 78)
    print("SEED STABILITY — does A survive a different random_state?")
    print("=" * 78)
    for seed in (7, 123, 2026):
        m = lgb.LGBMClassifier(
            objective="binary", metric="auc", learning_rate=0.05,
            num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8,
            bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
            n_estimators=1200, random_state=seed, verbose=-1, n_jobs=-1,
            scale_pos_weight=neg / pos)
        m.fit(X1[m_tr], labels["p30"][m_tr], sample_weight=w1[m_tr],
              eval_set=[(X1[m_va], labels["p30"][m_va])], eval_metric="auc",
              callbacks=[lgb.early_stopping(40, verbose=False)])
        key1 = {(a, b, c): i for i, (a, b, c) in enumerate(
            zip(labels["element"], labels["season"], labels["round"]))}
        k = [key1[(a, b, c)] for a, b, c in
             zip(meta0.loc[te0, "element"], meta0.loc[te0, "season"],
                 meta0.loc[te0, "round"])]
        p = m.predict_proba(X1.iloc[k],
                            num_iteration=m.best_iteration_)[:, 1]
        s = H.score(yt0, base[te0] * p, rounds_te0, f"seed {seed}")
        print(f"  seed {seed:>4}: rho={s['rho']:.4f} "
              f"(d={s['rho']-H.BASELINE_RHO:+.4f}) trees={m.best_iteration_}")


if __name__ == "__main__":
    main()
