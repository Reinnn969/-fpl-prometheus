"""
experiment_s3.py — S3 housekeeping: drop 6 near-zero-importance features.

Diagnosis (read-only, earlier) ranked these ~0.1-0.5% importance in the
production LightGBM:
  rolling_3/5_avg_goals_scored, rolling_3/5_avg_clean_sheets,
  rolling_3/5_avg_assists
Dropping them (39 -> 33 features) costs ~nothing and may reduce noise.

Harness: production architecture (Ridge + tuned LightGBM, ensemble average),
time-based split, SAME test 2025-26, SAME metrics as README. The 39-feature
baseline reuses the already-trained stage2a ensemble (== production) so the
paired comparison has no per-GW tie-order artifacts.

Adopt iff NO headline metric (MAE/RMSE/rhoGW/P@K x4) is clearly worse
(delta <= -0.01) AND MAE improved or flat. Otherwise keep production.

Artifacts:
  data/experimental/s3_results.csv, s3_test_predictions.csv
  models_experimental/s3_ridge.joblib, s3_lgbm.txt, s3_meta.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

PROJECT = "/root/fpl-predictor"
SYS_SRC = os.path.join(PROJECT, "src")
OUT_X = os.path.join(PROJECT, "data", "experimental")
OUT_M = os.path.join(PROJECT, "models_experimental")
PROC = os.path.join(PROJECT, "data", "processed")

sys.path.insert(0, SYS_SRC)
import model

TRAIN = ["2021-22", "2022-23", "2023-24"]
VAL = ["2024-25"]
TEST = ["2025-26"]

DROP6 = [
    "rolling_3_avg_goals_scored", "rolling_5_avg_goals_scored",
    "rolling_3_avg_clean_sheets", "rolling_5_avg_clean_sheets",
    "rolling_3_avg_assists", "rolling_5_avg_assists",
]

POSITIONS = [(1, "gk", 5), (2, "def_", 10), (3, "mid", 10), (4, "fwd", 5)]
PROD_REF = dict(mae=2.0322, rmse=2.8583, rho=0.3227,
                gk=0.3405, def_=0.1784, mid=0.2189, fwd=0.2703)


def per_gw_metrics(y_true, y_pred, rounds, k=20):
    d = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_pred),
                      "round": np.asarray(rounds)})
    rhos, precs = [], []
    for _, g in d.groupby("round"):
        if len(g) < 2:
            continue
        r, _ = spearmanr(g["y"], g["p"])
        rhos.append(r)
        kk = min(k, len(g))
        precs.append(len(set(np.argsort(np.asarray(g["y"]))[-kk:]) &
                          set(np.argsort(np.asarray(g["p"]))[-kk:])) / kk)
    return (np.mean(rhos) if rhos else float("nan")), \
        (np.mean(precs) if precs else float("nan"))


def eval_one(y_true, y_pred, rounds, position):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    rho, _ = per_gw_metrics(y_true, y_pred, rounds)
    pos = {}
    for pcode, name, k in POSITIONS:
        pm = position == pcode
        pos[name] = per_gw_metrics(y_true[pm], y_pred[pm], rounds[pm], k)[1]
    return dict(mae=mae, rmse=rmse, rho=rho, **pos)


def main():
    os.makedirs(OUT_X, exist_ok=True)
    os.makedirs(OUT_M, exist_ok=True)

    X, y, meta, w = model.load_features(PROC)
    assert any(c in X.columns for c in DROP6), "columns to drop already absent?"
    missing = [c for c in DROP6 if c not in X.columns]
    if missing:
        print(f"  [WARN] already absent: {missing}")
    X33 = X.drop(columns=[c for c in DROP6 if c in X.columns])
    print(f"X: {X.shape} -> X33: {X33.shape}")

    tm = meta["season"].isin(TRAIN).values
    vm = meta["season"].isin(VAL).values
    tsm = meta["season"].isin(TEST).values
    rounds_test = meta.loc[tsm, "round"].values
    pos_test = X["position"][tsm].values.astype(float)

    # ---- baseline 39 uses the already-trained stage2a ensemble (== production)
    ridge39 = joblib.load(os.path.join(OUT_M, "stage2a_ridge.joblib"))
    import lightgbm as lgb
    lgbm39 = lgb.Booster(model_file=os.path.join(OUT_M, "stage2a_lgbm.txt"))
    pred39 = (ridge39.predict(X[tsm]) + lgbm39.predict(X[tsm])) / 2.0
    m39 = eval_one(y[tsm].values, pred39, rounds_test, pos_test)
    print(f"\nbaseline 39 fitur : { {k: round(v,4) for k,v in m39.items()} }")

    # ---- S3: retrain 33-feature ridge + lgbm (production architecture)
    print("\n" + "=" * 70)
    print("TRAIN S3 (33 fitur): Ridge + LightGBM")
    print("=" * 70)
    # pad feature matrix against NaN risk in target
    ridge33 = model.train_ridge(X33[tm], y[tm], w[tm], X33[vm], y[vm],
                                meta.loc[vm, "round"])
    lgbm33 = model.train_lightgbm(X33[tm], y[tm], w[tm], X33[vm], y[vm],
                                  meta.loc[vm, "round"])
    pred33 = (ridge33.predict(X33[tsm]) + lgbm33.predict(X33[tsm])) / 2.0
    m33 = eval_one(y[tsm].values, pred33, rounds_test, pos_test)
    print(f"\nS3 (33 fitur)      : { {k: round(v,4) for k,v in m33.items()} }")

    print("\n" + "=" * 70)
    print("COMPARISON (test 2025-26, SAME harness both sides)")
    print("=" * 70)
    keys = ["mae", "rmse", "rho", "gk", "def_", "mid", "fwd"]
    print(f"  {'metric':<8}{'PROD(39)':>12}{'S3(33)':>12}{'delta':>10}")
    deltas = {}
    for k in keys:
        d = m33[k] - m39[k]
        deltas[k] = d
        print(f"  {k:<8}{m39[k]:>12.4f}{m33[k]:>12.4f}{d:>+10.4f}")

    losses = [k for k in keys if deltas[k] <= -0.01]
    wins = [k for k in keys if deltas[k] >= 0.01]
    mae_ok = m33["mae"] <= m39["mae"]
    adopted = (not losses) and mae_ok
    print(f"\n  clear wins (d>=+0.01): {wins}")
    print(f"  clear losses (d<=-0.01): {losses}")
    print(f"  MAE improved/flat: {mae_ok} ({m33['mae']:.4f} vs {m39['mae']:.4f})")
    print(f"  verdict: {'ADOPT (33 features)' if adopted else 'NOT ADOPTED'}")
    if not adopted:
        print("  reason: " + (f"clear losses on {losses}" if losses else
                              "MAE not improved/flat"))

    # feature importance of S3 lgbm (sanity: dropped cols really gone)
    imp = dict(zip(X33.columns, lgbm33.feature_importances_))
    top = sorted(imp.items(), key=lambda x: x[1], reverse=True)[:15]
    print("\n  S3 top-15 importance:")
    for f, v in top:
        print(f"    {f:<38s} {v}")

    pd.DataFrame({"element": meta.loc[tsm, "element"].values,
                  "season": meta.loc[tsm, "season"].values,
                  "round": rounds_test, "position": pos_test,
                  "y": y[tsm].values, "pred_39": pred39, "pred_33": pred33}).to_csv(
        os.path.join(OUT_X, "s3_test_predictions.csv"), index=False)
    pd.DataFrame([dict(metric=k, prod39=m39[k], s3=m33[k], delta=deltas[k])
                  for k in keys]).to_csv(
        os.path.join(OUT_X, "s3_results.csv"), index=False)

    joblib.dump(ridge33, os.path.join(OUT_M, "s3_ridge.joblib"))
    lgbm33.booster_.save_model(os.path.join(OUT_M, "s3_lgbm.txt"))
    meta_save = dict(
        note="S3: drop 6 near-zero-fitting features (goals/CS/assists rolling 3&5) "
             "from the final feature set. 39 -> 33",
        dropped=DROP6, test=TEST, n_test=int(tsm.sum()),
        lgbm_trees=int(getattr(lgbm33, "best_iteration_", -1)),
        results=dict(prod39=m39, s3=m33, delta=deltas),
        verdict="ADOPT" if adopted else "NOT ADOPTED",
    )
    with open(os.path.join(OUT_M, "s3_meta.json"), "w") as f:
        json.dump(meta_save, f, indent=2, default=str)
    print(f"\nSaved: {OUT_X}/s3_results.csv, s3_test_predictions.csv ; "
          f"{OUT_M}/s3_ridge.joblib, s3_lgbm.txt, s3_meta.json")


if __name__ == "__main__":
    main()