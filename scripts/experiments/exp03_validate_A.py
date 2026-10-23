"""Validate Idea A before believing it.

Four checks. Any one of them failing kills the adoption, because a +0.05 rho
that comes from a leak or from one lucky season is worse than no gain at all.

  1. LABEL PERMUTATION. Shuffle the stage-1 target and rerun. If the gain
     survives a shuffled label, the multiplier is not carrying information —
     something else is doing the work.
  2. VALIDATION SEASON. The gain must also appear on 2024-25, which the
     classifier never trained on and which was not used to pick anything.
  3. FEATURE IMPORTANCE. The classifier must be driven by minutes/starts
     history, not by a column that is secretly post-match.
  4. SCALE SANITY. std(pred) must move toward std(y), not away from it. If a
     variant "wins" rho by inflating variance arbitrarily, it will not
     generalise to next season's serve path.
"""

import os
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
import exp02_ideaA_playprob as A

sys.path.insert(0, H.SRC)
from inference import load_models


def fit_p30(X1, labels, permute=False):
    m_tr = labels["season"].isin(H.TRAIN_SEASONS).values
    m_va = labels["season"].isin(H.VAL_SEASONS).values
    y = labels["p30"].values.copy()
    if permute:
        rng = np.random.default_rng(0)
        rng.shuffle(y)
    w1 = np.where(labels.groupby(["element", "season"])["round"]
                  .transform("count") < 7, 0.3, 1.0)
    pos = max(int((y[m_tr] == 1).sum()), 1)
    neg = int((y[m_tr] == 0).sum())
    m = lgb.LGBMClassifier(
        objective="binary", metric="auc", learning_rate=0.05,
        num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8,
        bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
        n_estimators=1200, random_state=42, verbose=-1, n_jobs=-1,
        scale_pos_weight=neg / pos)
    m.fit(X1[m_tr], y[m_tr], sample_weight=w1[m_tr],
          eval_set=[(X1[m_va], y[m_va])], eval_metric="auc",
          callbacks=[lgb.early_stopping(40, verbose=False)])
    return m


def apply_multiplier(clf, X1, labels, meta, mask):
    key1 = list(zip(labels["element"], labels["season"], labels["round"]))
    idx = {(a, b, c): i for i, (a, b, c) in enumerate(key1)}
    keys = list(zip(meta.loc[mask, "element"], meta.loc[mask, "season"],
                    meta.loc[mask, "round"]))
    pos = np.array([idx[k] for k in keys])
    return clf.predict_proba(X1.iloc[pos],
                             num_iteration=clf.best_iteration_)[:, 1]


def main():
    print("=" * 78)
    print("BUILD")
    print("=" * 78)
    fp = A.load_full_pool()
    teams = pd.read_csv(os.path.join(H.PROC, "teams_strength.csv"))
    labels, X1 = A.build_stage1(fp, teams)
    X, y, meta, w = H.load_all()
    tr, va, te = H.split(meta)
    ridge, lgb_predict = load_models(H.MODELS)
    prod_all = 0.5 * ridge.predict(X) + 0.5 * lgb_predict(X)
    print(f"  stage-1 matrix {X1.shape} | production {X.shape}")

    print("\n" + "=" * 78)
    print("CHECK 1 — label permutation")
    print("=" * 78)
    clf = fit_p30(X1, labels)
    clf_perm = fit_p30(X1, labels, permute=True)
    for nm, c in [("real labels", clf), ("permuted labels", clf_perm)]:
        p = apply_multiplier(c, X1, labels, meta, te)
        pred = prod_all[te] * p
        s = H.score(y[te], pred, meta.loc[te, "round"].values, nm)
        print(f"  {nm:<18} rho={s['rho']:.4f} "
              f"(baseline {H.BASELINE_RHO:.4f}, d={s['rho']-H.BASELINE_RHO:+.4f})")
    p_perm = apply_multiplier(clf_perm, X1, labels, meta, te)
    print(f"  permuted p30 mean={p_perm.mean():.3f} "
          f"std={p_perm.std():.3f} (real std={apply_multiplier(clf, X1, labels, meta, te).std():.3f})")

    print("\n" + "=" * 78)
    print("CHECK 2 — validation season 2024-25 (never used to pick anything)")
    print("=" * 78)
    p_va = apply_multiplier(clf, X1, labels, meta, va)
    prod_va = prod_all[va]
    rv = meta.loc[va, "round"].values
    rows = [
        H.score(y[va], prod_va, rv, "production (val)"),
        H.score(y[va], prod_va * p_va, rv, "prod * p30 (val)"),
    ]
    H.report(rows, baseline_rho=rows[0]["rho"], gate=0.01)

    print("\n" + "=" * 78)
    print("CHECK 3 — what is the classifier actually using?")
    print("=" * 78)
    imp = pd.Series(clf.feature_importances_, index=X1.columns)
    print(imp.sort_values(ascending=False).head(12).to_string())
    leaky = [c for c in X1.columns
             if c in ("total_points", "minutes", "goals_scored", "assists",
                      "bps", "ict_index", "bonus", "clean_sheets")]
    print(f"\n  raw same-GW columns present: {leaky if leaky else 'none'}")

    print("\n" + "=" * 78)
    print("CHECK 4 — scale")
    print("=" * 78)
    p_te = apply_multiplier(clf, X1, labels, meta, te)
    for nm, pred in [("production", prod_all[te]),
                     ("prod * p30", prod_all[te] * p_te)]:
        print(f"  {nm:<12} std={np.std(pred):.3f} mean={np.mean(pred):.3f}")
    print(f"  {'actual':<12} std={np.std(y[te]):.3f} mean={np.mean(y[te]):.3f}")

    print("\n" + "=" * 78)
    print("CHECK 5 — per-gameweek win rate on test")
    print("=" * 78)
    d = pd.DataFrame({
        "round": meta.loc[te, "round"].values,
        "y": y[te].values,
        "base": prod_all[te],
        "cand": prod_all[te] * p_te,
    })
    wins = losses = ties = 0
    deltas = []
    for _, g in d.groupby("round"):
        if len(g) < 3:
            continue
        from scipy.stats import spearmanr
        a = spearmanr(g["y"], g["base"])[0]
        b = spearmanr(g["y"], g["cand"])[0]
        deltas.append(b - a)
        if b > a + 1e-9:
            wins += 1
        elif b < a - 1e-9:
            losses += 1
        else:
            ties += 1
    print(f"  wins={wins} losses={losses} ties={ties} "
          f"| mean delta={np.mean(deltas):+.4f} "
          f"| median={np.median(deltas):+.4f}")
    print(f"  worst GW: {np.min(deltas):+.4f} | best GW: {np.max(deltas):+.4f}")


if __name__ == "__main__":
    main()
