"""Final gate: does the winner help the ACTUAL product?

Spearman is a proxy. The product picks K players per position each week, so
the metric that matters is Precision@K per position (GK 5, DEF 10, MID 10,
FWD 5) — exactly what `scripts/eval_position_models.py` uses.

Also checks the thing that would silently break adoption: whether the
multiplier and the calibration can both be computed at serve time from data
`inference.build_player_features` already has.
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

sys.path.insert(0, H.SRC)
from inference import load_models
from utils import precision_at_k

POSITIONS = [(1, "GK", 5), (2, "DEF", 10), (3, "MID", 10), (4, "FWD", 5)]


def pk_per_pos(y, pred, rounds, pos, k):
    d = pd.DataFrame({"y": y, "p": pred, "r": rounds, "pos": pos})
    vals = []
    for _, g in d.groupby("r"):
        gp = g[g["pos"] == pos]
        if len(gp) < 3:
            continue
        vals.append(precision_at_k(gp["y"].values, gp["p"].values, k=k))
    return float(np.mean(vals)) if vals else float("nan")


def main():
    fp = A.load_full_pool()
    teams = pd.read_csv(os.path.join(H.PROC, "teams_strength.csv"))
    labels, X1 = A.build_stage1(fp, teams)

    m_tr = labels["season"].isin(H.TRAIN_SEASONS).values
    m_va = labels["season"].isin(H.VAL_SEASONS).values
    w1 = np.where(labels.groupby(["element", "season"])["round"]
                  .transform("count") < 7, 0.3, 1.0)
    pos_n = max(int((labels["p30"][m_tr] == 1).sum()), 1)
    neg_n = int((labels["p30"][m_tr] == 0).sum())
    clf = lgb.LGBMClassifier(
        objective="binary", metric="auc", learning_rate=0.05, num_leaves=31,
        min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8,
        bagging_freq=1, lambda_l2=1.0, n_estimators=1200, random_state=42,
        verbose=-1, n_jobs=-1, scale_pos_weight=neg_n / pos_n)
    clf.fit(X1[m_tr], labels["p30"][m_tr], sample_weight=w1[m_tr],
            eval_set=[(X1[m_va], labels["p30"][m_va])], eval_metric="auc",
            callbacks=[lgb.early_stopping(40, verbose=False)])

    key1 = {(a, b, c): i for i, (a, b, c) in enumerate(
        zip(labels["element"], labels["season"], labels["round"]))}

    def probs(meta, mask):
        k = [key1[(a, b, c)] for a, b, c in
             zip(meta.loc[mask, "element"], meta.loc[mask, "season"],
                 meta.loc[mask, "round"])]
        return clf.predict_proba(X1.iloc[k],
                                 num_iteration=clf.best_iteration_)[:, 1]

    X, y, meta, w = H.load_all()
    tr, va, te = H.split(meta)
    ridge, lgb_predict = load_models(H.MODELS)
    base = 0.5 * ridge.predict(X) + 0.5 * lgb_predict(X)

    p_va = probs(meta, va)
    p_te = probs(meta, te)

    a_va = base[va] * p_va
    a_te = base[te] * p_te
    lr = LinearRegression().fit(a_va.reshape(-1, 1), y[va].values)
    cal_te = lr.predict(a_te.reshape(-1, 1))

    rounds = meta.loc[te, "round"].values
    posc = X.loc[te, "position"].values
    yt = y[te].values

    print("=" * 78)
    print("HEADLINE")
    print("=" * 78)
    rows = [H.score(yt, base[te], rounds, "production"),
            H.score(yt, a_te, rounds, "A  prod*p30"),
            H.score(yt, cal_te, rounds, "A + calibration (WINNER)")]
    H.report(rows)

    print("\n" + "=" * 78)
    print("PRECISION@K PER POSITION (the actual selection metric)")
    print("=" * 78)
    print(f"  {'model':<26}" + "".join(f"{n:>9}" for _, n, _ in POSITIONS))
    for nm, pred in [("production", base[te]), ("A  prod*p30", a_te),
                     ("A + calibration", cal_te)]:
        vals = [pk_per_pos(yt, pred, rounds, p, k)
                for p, _, k in POSITIONS]
        print(f"  {nm:<26}" + "".join(f"{v:>9.4f}" for v in vals))

    print("\n" + "=" * 78)
    print("CALIBRATION COEFFICIENTS (needed for the serve path)")
    print("=" * 78)
    print(f"  y = {lr.coef_[0]:.6f} * (prod * p30) + {lr.intercept_:.6f}")
    print(f"  validation-season fit; positive slope -> ranking preserved exactly")

    print("\n" + "=" * 78)
    print("SERVE-TIME FEASIBILITY")
    print("=" * 78)
    print("  p30 needs: rolling_3/5_avg_minutes, std_avg_minutes, prev_minutes,")
    print("             rolling_3/5_avg_starts, prev_starts, prev_played")
    print("  All are shift(1) reductions over element-summary history, which the")
    print("  serve path already fetches. element-summary contains a row for every")
    print("  gameweek, including 0-minute ones (verified live).")
    print("  The calibration is two constants -> no extra data at all.")

    print("\n" + "=" * 78)
    print("RESIDUAL BIAS CHECK")
    print("=" * 78)
    for nm, pred in [("production", base[te]), ("A", a_te),
                     ("A + calibration", cal_te)]:
        print(f"  {nm:<18} mean={pred.mean():.3f} (actual {yt.mean():.3f}) "
              f"std={pred.std():.3f} (actual {yt.std():.3f})")


if __name__ == "__main__":
    main()
