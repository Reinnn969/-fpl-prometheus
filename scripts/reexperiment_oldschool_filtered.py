"""
reexperiment_oldschool_filtered.py — LANGKAH 2-5: re-run the 2019-20+2020-21
training experiment WITH the production-equivalent played-only row filter
(minutes > 0) applied during old-feature building.

Diagnosis (LANGKAH 1) showed the underfit came from a ROW-POPULATION mismatch:
old seasons kept ~2x rows incl. 41-44% never-played (all w=1.0), while modern
training_data.csv drops those (data_loader.clean_merged_gw: minutes > 0, applied
BEFORE feature computation). This re-run applies that same filter at the same
position, then retrains through the FULL tuning grid (val 2024-25), prints the
validation curve of the chosen combo, and evaluates strictly on test 2025-26.
"""
import os
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model
import experiment_oldschool as ex


def val_curve(Xtr, ytr, wtr, Xv, yv, params, n_rounds=200):
    params = dict(params)
    params.pop("early_stopping_rounds", None)
    params.pop("n_estimators", None)
    dtr = lgb.Dataset(Xtr, label=ytr, weight=wtr)
    dv = lgb.Dataset(Xv, label=yv, reference=dtr)
    evals = {}
    lgb.train(params, dtr, num_boost_round=n_rounds, valid_sets=[dv],
              valid_names=["val"], callbacks=[lgb.record_evaluation(evals)])
    return evals["val"]["l1"]


def print_curve(curve, label):
    print(f"\n  {label} (first 60 rounds, val MAE):")
    for i in range(0, 60, 5):
        seg = curve[i:min(i + 5, 60)]
        print("    r%3d-%3d: " % (min(i + 1, 60), min(i + 5, 60)) +
              "  ".join(f"{v:.4f}" for v in seg))
    c = np.array(curve)
    imin = int(np.argmin(c[:60]))
    print(f"  -> min val MAE = {c[imin]:.4f} at round {imin+1} | round-120 value = {curve[119]:.4f}")


def main():
    X, y, meta, weights = model.load_features(ex.PROCESSED)
    X_all, y_all, meta_all, w_all = ex.build_combined()
    print(f"\nProduction X: {X.shape} | Combined X_all (filtered old + modern): {X_all.shape}")

    print("\n############ A: PRODUCTION SPLIT (5-season) ############")
    (mae_a, rmse_a, rho_a, pos_a, _, _, _, _, _, _) = ex.train_and_eval(
        X, y, meta, weights, "A: 5-season train 2021-24/val 2024-25",
        ["2021-22", "2022-23", "2023-24"])

    print("\n############ B: FILTERED 7-SEASON TRAIN ############")
    (mae_b, rmse_b, rho_b, pos_b, lgbm_b, Xtr, ytr, wtr, Xv, yv) = ex.train_and_eval(
        X_all, y_all, meta_all, w_all, "B: train 2019-20..2023-24 (played-only)",
        ["2019-20", "2020-21", "2021-22", "2022-23", "2023-24"])

    print("\n" + "=" * 90)
    print("[4] VALIDATION CURVE of chosen 7-season combo")
    print("=" * 90)
    bp = {"objective": "regression", "metric": "l1", "max_depth": -1,
          "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
          "random_state": 42, "verbose": -1, "n_jobs": -1}
    for k in ["num_leaves", "min_data_in_leaf", "learning_rate"]:
        bp[k] = lgbm_b.get_params()[k]
    print(f"  chosen params: num_leaves={bp['num_leaves']} min_data={bp['min_data_in_leaf']} "
          f"lr={bp['learning_rate']}  | trees selected = {lgbm_b.best_iteration_}")
    curve = val_curve(Xtr, ytr, wtr, Xv, yv, bp, n_rounds=200)
    print_curve(curve, "7-season filtered best combo")

    print("\n" + "=" * 90)
    print("TEST SET 2025-26 — A (production 5-season) vs B (filtered 7-season)")
    print("=" * 90)
    print(f"  MAE:              {mae_a:.4f} (A)   {mae_b:.4f} (B)   delta {mae_b - mae_a:+.4f}")
    print(f"  RMSE:             {rmse_a:.4f} (A)   {rmse_b:.4f} (B)   delta {rmse_b - rmse_a:+.4f}")
    print(f"  Spearman/GW mean: {rho_a:.4f} (A)   {rho_b:.4f} (B)   delta {rho_b - rho_a:+.4f}")
    rows = []
    for name in [p[1] for p in ex.POSITIONS]:
        rows.append({"name": name, "pa": pos_a[name], "pb": pos_b[name],
                     "delta": pos_b[name] - pos_a[name]})
        print(f"  P@K/{name:<4}: {pos_a[name]:.4f} (A)   {pos_b[name]:.4f} (B)   "
              f"delta {pos_b[name] - pos_a[name]:+.4f}")
    wins = sum(1 for r in rows if r["delta"] >= 0.02)
    regression = (mae_b - mae_a) > 0.10 or (rmse_b - rmse_a) > 0.15
    print("\nDECISION")
    for r in rows:
        print(f"  {r['name'].upper():<4} delta={r['delta']:+.4f} -> "
              f"{'CLEAR WIN' if r['delta'] >= 0.02 else ('marginal' if r['delta'] > 0 else 'lose')}")
    print(f"  clear wins {wins}/4 | regression {regression}")
    print("  VERDICT: " + ("ADOPT old-season training data."
                           if (wins >= 2 and not regression) else
                           "DO NOT ADOPT. Final documentation."))


if __name__ == "__main__":
    main()