"""
experiments.py — Compare model strategies on the 2025-26 test set.

Strategies tested (same time-based split as model.py):
  A. Ridge-only            (existing baseline)
  B. LightGBM-only         (existing main model)
  C. Ensemble              (mean of Ridge + LightGBM predictions)
  D. Per-position          (Ridge for GK/FWD, LightGBM for MID, for DEF we
                            report both a Ridge-for-DEF and LightGBM-for-DEF
                            variant so the tie is fully explored)

Metrics compared across all strategies:
  - MAE, RMSE
  - Spearman per-GW mean
  - Precision@20 per-GW mean
  - Precision@K per position (squad-shape constraints)
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from model import (load_features, time_based_split, train_ridge,
                   train_lightgbm, TEST_SEASONS)
from utils import precision_at_k

POSITION_NAMES = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
POSITION_K = {1: 2, 2: 5, 3: 5, 4: 3}


def build_predictions():
    """Load features, train both models, return test dataframe w/ predictions."""
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    processed_dir = os.path.join(project_root, "data", "processed")

    X, y, meta, weights = load_features(processed_dir)
    (X_train, y_train, w_train), (X_val, y_val, rounds_val), \
        (X_test, y_test, rounds_test) = time_based_split(X, y, meta, weights)

    ridge = train_ridge(X_train, y_train, w_train, X_val, y_val, rounds_val)
    lgbm = train_lightgbm(X_train, y_train, w_train, X_val, y_val, rounds_val)

    test_df = pd.DataFrame({
        "element": meta.loc[meta["season"].isin(TEST_SEASONS), "element"].values,
        "round": rounds_test.values.astype(int),
        "position": X_test["position"].values.astype(int),
        "y_true": y_test.values,
    })
    test_df["y_ridge"] = ridge.predict(X_test)
    test_df["y_lgbm"] = lgbm.predict(X_test)
    test_df["y_ensemble"] = 0.5 * test_df["y_ridge"] + 0.5 * test_df["y_lgbm"]

    return test_df


def strategy_predictions(df, strategy):
    """
    Return the prediction column for a given strategy.
    strategy in: 'ridge','lgbm','ensemble','pos_ridge_def','pos_lgbm_def'
    """
    if strategy == "ridge":
        return df["y_ridge"]
    if strategy == "lgbm":
        return df["y_lgbm"]
    if strategy == "ensemble":
        return df["y_ensemble"]
    if strategy in ("pos_ridge_def", "pos_lgbm_def"):
        # Per-position: Ridge for GK/FWD, LightGBM for MID, DEF per variant.
        def_col = "y_ridge" if strategy == "pos_ridge_def" else "y_lgbm"
        return np.where(
            df["position"] == 1, df["y_ridge"],          # GK  -> Ridge
            np.where(
                df["position"] == 4, df["y_ridge"],      # FWD -> Ridge
                np.where(
                    df["position"] == 3, df["y_lgbm"],   # MID -> LightGBM
                    df[def_col],                          # DEF -> per variant
                ),
            ),
        )
    raise ValueError(f"Unknown strategy: {strategy}")


def evaluate_strategy(df, pred, name):
    """Compute all metrics for one strategy."""
    y = df["y_true"].values
    p = np.asarray(pred)

    mae = mean_absolute_error(y, p)
    rmse = np.sqrt(mean_squared_error(y, p))

    # Per-GW Spearman & P@20
    rho_list, p20_list = [], []
    for _, gw in df.groupby("round"):
        rho, _ = spearmanr(gw["y_true"], gw["p"])
        rho_list.append(rho)
        p20_list.append(precision_at_k(gw["y_true"].values, gw["p"].values, k=20))
    rho_gw = np.mean(rho_list)
    p20_gw = np.mean(p20_list)

    # Per-position P@K
    pos_metrics = {}
    for pos, k in POSITION_K.items():
        vals = []
        sub = df[df["position"] == pos].copy()
        sub["p"] = p[df["position"].values == pos]
        for _, gw in sub.groupby("round"):
            if len(gw) <= k:
                continue
            vals.append(precision_at_k(gw["y_true"].values, gw["p"].values, k=k))
        pos_metrics[f"P@K_{POSITION_NAMES[pos]}"] = np.mean(vals) if vals else float("nan")

    return {
        "strategy": name,
        "mae": mae,
        "rmse": rmse,
        "spearman_per_gw": rho_gw,
        "P@20_per_gw": p20_gw,
        **pos_metrics,
    }


def main():
    print("Building model predictions on test set (2025-26)...")
    df = build_predictions()
    df_l = df.copy()  # will add 'p' per strategy

    strategies = [
        ("Ridge-only", "ridge"),
        ("LightGBM-only", "lgbm"),
        ("Ensemble (avg)", "ensemble"),
        ("Per-pos DEF=Ridge", "pos_ridge_def"),
        ("Per-pos DEF=LightGBM", "pos_lgbm_def"),
    ]

    results = []
    for name, strat in strategies:
        df_l["p"] = strategy_predictions(df, strat)
        results.append(evaluate_strategy(df_l, df_l["p"], name))

    res_df = pd.DataFrame(results)
    res_df = res_df.set_index("strategy")

    print("\n" + "=" * 86)
    print("STRATEGY COMPARISON ON TEST SET 2025-26")
    print("=" * 86)
    print(res_df.round(4).to_string())

    # Determine best per metric
    print("\n" + "-" * 86)
    print("BEST PER METRIC:")
    for metric in ["mae", "rmse", "spearman_per_gw", "P@20_per_gw"]:
        best = res_df[metric].idxmin() if metric in ("mae", "rmse") else res_df[metric].idxmax()
        print(f"  {metric:<15}: {best}  ({res_df.loc[best, metric]:.4f})")
    for pos in POSITION_NAMES.values():
        col = f"P@K_{pos}"
        best = res_df[col].idxmax()
        print(f"  {col:<15}: {best}  ({res_df.loc[best, col]:.4f})")

    # Per-GW win counts between ensemble/per-pos vs lgbm-only
    print("\n" + "-" * 86)
    print("PER-GW HEAD-TO-HEAD vs LightGBM-only (rounds 2-38):")
    for name, strat in strategies[2:]:  # ensemble + pos variants
        df_l["p"] = strategy_predictions(df, strat)
        p_lgbm = df["y_lgbm"].values
        # Spearman wins
        sw_l = sw_o = 0
        p20w_l = p20w_o = 0
        for rnd, gw in df_l.groupby("round"):
            rho_l, _ = spearmanr(gw["y_true"], gw["y_lgbm"])
            rho_o, _ = spearmanr(gw["y_true"], gw["p"])
            if rho_l > rho_o:
                sw_l += 1
            elif rho_o > rho_l:
                sw_o += 1
            pl = precision_at_k(gw["y_true"].values, gw["y_lgbm"].values, k=20)
            po = precision_at_k(gw["y_true"].values, gw["p"].values, k=20)
            if pl > po:
                p20w_l += 1
            elif po > pl:
                p20w_o += 1
        print(f"  {name:<18} vs LGBM: Spearman {sw_o}-{sw_l}, P@20 {p20w_o}-{p20w_l} (this-LGBM)")


if __name__ == "__main__":
    main()
