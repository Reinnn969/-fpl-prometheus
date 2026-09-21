"""
analyze_models.py — Deep model comparison on the test set.

Adds the analysis requested before finalizing the model choice:
1. Per-position precision@N (constraint-aware squad selection):
   - top-5 GK, top-5 DEF, top-5 MID, top-3 FWD (matches typical FPL squad shape)
2. Per-gameweek breakdown of Spearman and precision@20 across all 38 GWs
   of the 2025-26 test set, counting how often each model wins each metric.

Both models are re-trained (Ridge + tuned LightGBM) using the same
time-based split as model.py, then compared on the held-out test season.
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from model import (load_features, time_based_split, train_ridge,
                   train_lightgbm, TRAIN_SEASONS, VAL_SEASONS, TEST_SEASONS)
from utils import precision_at_k

POSITION_NAMES = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
# Typical FPL squad constraints per position (squad of 15)
POSITION_K = {1: 2, 2: 5, 3: 5, 4: 3}


def get_model_predictions():
    """Load features, retrain both models, return test predictions + context."""
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    processed_dir = os.path.join(project_root, "data", "processed")

    X, y, meta, weights = load_features(processed_dir)
    (X_train, y_train, w_train), (X_val, y_val, rounds_val), \
        (X_test, y_test, rounds_test) = time_based_split(X, y, meta, weights)

    # Retrain both models (silent-ish)
    ridge = train_ridge(X_train, y_train, w_train, X_val, y_val, rounds_val)
    lgbm = train_lightgbm(X_train, y_train, w_train, X_val, y_val, rounds_val)

    y_ridge = ridge.predict(X_test)
    y_lgbm = lgbm.predict(X_test)

    test_df = pd.DataFrame({
        "element": meta.loc[meta["season"].isin(TEST_SEASONS), "element"].values,
        "round": rounds_test.values.astype(int),
        "position": X_test["position"].values.astype(int),
        "y_true": y_test.values,
    })
    test_df["y_ridge"] = y_ridge
    test_df["y_lgbm"] = y_lgbm

    # Free memory? models not needed after.
    return test_df


def per_position_precision_at_k(df):
    """
    For each position and gameweek, take the top-K players (by predicted)
    and measure overlap with actual top-K. Averaged across gameweeks.
    """
    print("\n" + "=" * 72)
    print("PER-POSITION PRECISION@K  (squad-shape constraints, test 2025-26)")
    print("=" * 72)
    print(f"{'Position':<8} {'K':<4} {'Ridge P@K':<12} {'LightGBM P@K':<14} {'Winner':<10}")
    print("-" * 72)

    summary = []
    for pos in sorted(POSITION_K.keys()):
        k = POSITION_K[pos]
        rho_r, rho_l = [], []
        p_r, p_l = [], []
        for _, gw in df[df["position"] == pos].groupby("round"):
            if len(gw) <= k:
                continue
            p_r.append(precision_at_k(gw["y_true"].values, gw["y_ridge"].values, k=k))
            p_l.append(precision_at_k(gw["y_true"].values, gw["y_lgbm"].values, k=k))
        mean_r = np.mean(p_r) if p_r else float("nan")
        mean_l = np.mean(p_l) if p_l else float("nan")
        winner = "Ridge" if mean_r > mean_l else ("LightGBM" if mean_l > mean_r else "Tie")
        summary.append((pos, k, mean_r, mean_l, winner))
        print(f"{POSITION_NAMES[pos]:<8} {k:<4} {mean_r:<12.4f} {mean_l:<14.4f} {winner:<10}")

    return summary


def per_gw_breakdown(df):
    """
    Per-gameweek Spearman and precision@20 for both models across all 38 GWs.
    Counts how often each model wins, and also aggregates weekly means.
    """
    print("\n" + "=" * 72)
    print("PER-GAMEWEEK BREAKDOWN (test 2025-26, 38 GWs)")
    print("=" * 72)

    rows = []
    for rnd, gw in df.groupby("round"):
        rho_r, _ = spearmanr(gw["y_true"], gw["y_ridge"])
        rho_l, _ = spearmanr(gw["y_true"], gw["y_lgbm"])
        p_r = precision_at_k(gw["y_true"].values, gw["y_ridge"].values, k=20)
        p_l = precision_at_k(gw["y_true"].values, gw["y_lgbm"].values, k=20)
        rows.append({
            "round": int(rnd),
            "n": len(gw),
            "rho_ridge": rho_r,
            "rho_lgbm": rho_l,
            "p20_ridge": p_r,
            "p20_lgbm": p_l,
        })
    table = pd.DataFrame(rows).sort_values("round")

    # Win counts
    n = len(table)
    rho_ridge_wins = (table["rho_ridge"] > table["rho_lgbm"]).sum()
    rho_lgbm_wins = (table["rho_lgbm"] > table["rho_ridge"]).sum()
    rho_ties = n - rho_ridge_wins - rho_lgbm_wins

    p_ridge_wins = (table["p20_ridge"] > table["p20_lgbm"]).sum()
    p_lgbm_wins = (table["p20_lgbm"] > table["p20_ridge"]).sum()
    p_ties = n - p_ridge_wins - p_lgbm_wins

    print(f"\nSPEARMAN (per-GW): Ridge wins {rho_ridge_wins}/{n}, "
          f"LightGBM wins {rho_lgbm_wins}/{n}, ties {rho_ties}")
    print(f"  mean per-GW rho:   Ridge={table['rho_ridge'].mean():.4f}, "
          f"LightGBM={table['rho_lgbm'].mean():.4f}")
    print(f"\nPRECISION@20 (per-GW): Ridge wins {p_ridge_wins}/{n}, "
          f"LightGBM wins {p_lgbm_wins}/{n}, ties {p_ties}")
    print(f"  mean per-GW P@20:  Ridge={table['p20_ridge'].mean():.4f}, "
          f"LightGBM={table['p20_lgbm'].mean():.4f}")

    # Also aggregate MAE/RMSE per-GW and count wins
    def _mae(a, b):
        return np.mean(np.abs(a - b))
    def _rmse(a, b):
        return np.sqrt(np.mean((a - b) ** 2))
    mae_ridge_wins = 0
    mae_lgbm_wins = 0
    rmse_ridge_wins = 0
    rmse_lgbm_wins = 0
    for _, gw in df.groupby("round"):
        mr = _mae(gw["y_true"].values, gw["y_ridge"].values)
        ml = _mae(gw["y_true"].values, gw["y_lgbm"].values)
        if mr < ml:
            mae_ridge_wins += 1
        elif ml < mr:
            mae_lgbm_wins += 1
        rr = _rmse(gw["y_true"].values, gw["y_ridge"].values)
        rl = _rmse(gw["y_true"].values, gw["y_lgbm"].values)
        if rr < rl:
            rmse_ridge_wins += 1
        elif rl < rr:
            rmse_lgbm_wins += 1
    print(f"\nMAE (per-GW):   Ridge wins {mae_ridge_wins}/{n}, LightGBM wins {mae_lgbm_wins}/{n}")
    print(f"RMSE (per-GW):  Ridge wins {rmse_ridge_wins}/{n}, LightGBM wins {rmse_lgbm_wins}/{n}")

    # Show the full per-GW table (condensed)
    print("\nPer-GW detail table (first 10 & last 5 rows):")
    disp = table.copy()
    disp["p20_ridge"] = disp["p20_ridge"].round(3)
    disp["p20_lgbm"] = disp["p20_lgbm"].round(3)
    disp["rho_ridge"] = disp["rho_ridge"].round(3)
    disp["rho_lgbm"] = disp["rho_lgbm"].round(3)
    with pd.option_context("display.max_rows", 100, "display.width", 120):
        print(pd.concat([disp.head(10), disp.tail(5)]))

    print("\nFull per-GW table saved to data/processed/per_gw_comparison.csv")
    table.to_csv(os.path.join(
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "processed")),
        "per_gw_comparison.csv"), index=False)
    return table


if __name__ == "__main__":
    print("Building model predictions on test set...")
    test_df = get_model_predictions()
    print(f"Test set rows: {len(test_df)}")

    summary = per_position_precision_at_k(test_df)
    breakdown = per_gw_breakdown(test_df)

    print("\n" + "=" * 72)
    print("FINAL MODEL RECOMMENDATION PENDING USER REVIEW")
    print("=" * 72)
