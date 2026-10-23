"""Train the production play-probability model and its calibration.

Produces exactly two artifacts, both consumed by `src/play_prob.py`:

  models/play_prob_lgbm.txt   LightGBM binary classifier, P(minutes > 30)
  models/play_prob_meta.json  feature order, calibration constants, provenance

Why a separate model instead of a hurdle rewrite: production's 43-column
ensemble is good at "how many points if he plays" and the 43-column contract is
load-bearing (feature_engine.build_features must emit exactly what
inference.get_feature_columns lists). A second model that only multiplies the
first leaves that contract untouched — the regression still consumes 43
columns, and stage 1 consumes 43 + 5 minutes-history columns it builds from the
same element-summary payload the serve path already fetches.

The five extra columns, all shift(1) reductions over history that INCLUDES
bench rows (element-summary carries a row for every gameweek, so this matches
what the serve path sees):
  rolling_3_avg_starts, rolling_5_avg_starts, prev_starts, prev_played,
  prev_minutes
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score, brier_score_loss

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "experiments"))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import harness as H
import exp02_ideaA_playprob as A
from inference import load_models

OUT_MODEL = os.path.join(H.MODELS, "play_prob_lgbm.txt")
OUT_META = os.path.join(H.MODELS, "play_prob_meta.json")


def main():
    print("Building stage-1 matrix (bench rows kept in the windows)...")
    fp = A.load_full_pool()
    teams = pd.read_csv(os.path.join(H.PROC, "teams_strength.csv"))
    labels, X1 = A.build_stage1(fp, teams)
    print(f"  {X1.shape[0]:,} rows x {X1.shape[1]} features")

    m_tr = labels["season"].isin(H.TRAIN_SEASONS).values
    m_va = labels["season"].isin(H.VAL_SEASONS).values
    m_te = labels["season"].isin(H.TEST_SEASONS).values
    w1 = np.where(labels.groupby(["element", "season"])["round"]
                  .transform("count") < 7, 0.3, 1.0)

    pos = max(int((labels["p30"][m_tr] == 1).sum()), 1)
    neg = int((labels["p30"][m_tr] == 0).sum())
    print(f"  class balance: {pos:,} positive / {neg:,} negative "
          f"(scale_pos_weight={neg/pos:.2f})")

    clf = lgb.LGBMClassifier(
        objective="binary", metric="auc", learning_rate=0.05, num_leaves=31,
        min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8,
        bagging_freq=1, lambda_l2=1.0, n_estimators=1200, random_state=42,
        verbose=-1, n_jobs=-1, scale_pos_weight=neg / pos)
    clf.fit(X1[m_tr], labels["p30"][m_tr], sample_weight=w1[m_tr],
            eval_set=[(X1[m_va], labels["p30"][m_va])], eval_metric="auc",
            callbacks=[lgb.early_stopping(40, verbose=False)])
    print(f"  trained, best_iteration={clf.best_iteration_}")

    for split, mask in [("val 2024-25", m_va), ("test 2025-26", m_te)]:
        p = clf.predict_proba(X1[mask], num_iteration=clf.best_iteration_)[:, 1]
        print(f"  {split}: AUC={roc_auc_score(labels['p30'][mask], p):.4f} "
              f"Brier={brier_score_loss(labels['p30'][mask], p):.4f}")

    # ---- calibration on the VALIDATION season only ----
    X, y, meta, w = H.load_all()
    _, va, te = H.split(meta)
    ridge, lgb_predict = load_models(H.MODELS)
    base = 0.5 * ridge.predict(X) + 0.5 * lgb_predict(X)

    key1 = {(a, b, c): i for i, (a, b, c) in enumerate(
        zip(labels["element"], labels["season"], labels["round"]))}

    def probs(mask):
        k = [key1[(a, b, c)] for a, b, c in
             zip(meta.loc[mask, "element"], meta.loc[mask, "season"],
                 meta.loc[mask, "round"])]
        return clf.predict_proba(X1.iloc[k],
                                 num_iteration=clf.best_iteration_)[:, 1]

    p_va, p_te = probs(va), probs(te)

    # The calibration is fitted INSIDE the multiplier:
    #     y = p30 * (a * prod + b)
    # A plain affine map (slope*x + intercept) was tried first and rejected:
    # its intercept is paid by EVERY player, so on the GW8 live snapshot a
    # player with chance_of_playing_next_round = 0 still scored 1.03 points
    # (0 * p + 1.03). 174 of 668 players collapsed onto that floor. Fitting
    # a and b as coefficients of (p30*prod) and p30 keeps both terms zero at
    # p30 = 0, so a non-player scores 0 while the level is still restored
    # (mean 2.586 vs actual 2.987 on played rows, versus 2.196 uncalibrated).
    cal = LinearRegression(fit_intercept=False).fit(
        np.column_stack([p_va * base[va], p_va]), y[va].values)
    a_cal, b_cal = float(cal.coef_[0]), float(cal.coef_[1])

    rounds = meta.loc[te, "round"].values
    yt = y[te].values
    rows = [
        H.score(yt, base[te], rounds, "production"),
        H.score(yt, base[te] * p_te, rounds, "prod * p30"),
        H.score(yt, p_te * (a_cal * base[te] + b_cal), rounds,
                "p30 * (a*prod + b)"),
    ]
    df = H.report(rows)

    clf.booster_.save_model(OUT_MODEL)
    meta_out = {
        "target": "P(minutes > 30)",
        "features": list(X1.columns),
        "calibration": {"slope": a_cal, "intercept": b_cal,
                        "form": "p30 * (slope * prod + intercept)"},
        "best_iteration": int(clf.best_iteration_),
        "train_seasons": H.TRAIN_SEASONS,
        "val_seasons": H.VAL_SEASONS,
        "test_seasons": H.TEST_SEASONS,
        "test_metrics": rows,
        "note": ("Multiplies the 43-column ensemble prediction. Stage-2 keeps "
                 "its 43-column contract; stage 1 adds 5 minutes-history "
                 "columns built from element-summary, which already contains "
                 "bench rows. The calibration is applied INSIDE the "
                 "multiplier so it vanishes for a player who does not play."),
    }
    with open(OUT_META, "w") as f:
        json.dump(meta_out, f, indent=2)
    print(f"\nSaved {OUT_MODEL}")
    print(f"Saved {OUT_META}")
    print(f"  calibration: y = p30 * ({a_cal:.6f} * prod + {b_cal:.6f})")
    df.to_csv(os.path.join(H.OUT, "exp08_adopted_results.csv"), index=False)


if __name__ == "__main__":
    main()
