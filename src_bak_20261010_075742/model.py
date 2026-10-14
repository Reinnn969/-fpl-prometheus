"""
model.py — Train and evaluate FPL point prediction models.

Pipeline:
1. Load features from data/processed/ (from feature_engine.py)
2. Time-based split:
   - Train: 2021-22, 2022-23, 2023-24
   - Validation: 2024-25
   - Test: 2025-26
3. Train baseline (Ridge) + LightGBM
4. Evaluate MAE, RMSE, feature importance

NOTES:
- Uses time-based split ONLY — no random shuffle (avoids data leakage).
- sample_weight from feature_engine is applied to down-weight partial seasons.
- Prints feature matrix columns for review before training.
"""

import os
import sys
import numpy as np
import pandas as pd

# Ensure src is in path when run as script
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import mean_absolute_error
import lightgbm as lgb

from utils import evaluate_model, print_feature_importance, precision_at_k

# ---------------------------------------------------------------------------
# Raw same-GW performance columns that MUST NOT appear in the feature matrix.
# Guard against data leakage — any of these in X triggers an error.
# ---------------------------------------------------------------------------
LEAKY_COLS = [
    "minutes", "starts", "goals_scored", "assists", "bonus", "bps",
    "ict_index", "clean_sheets", "goals_conceded", "saves",
    "penalties_saved", "yellow_cards", "red_cards", "own_goals",
    "penalties_missed", "expected_goals", "expected_assists",
    "expected_goal_involvements", "expected_goals_conceded",
    "influence", "creativity", "threat",
]

# Season split boundaries
TRAIN_SEASONS = ["2021-22", "2022-23", "2023-24"]
VAL_SEASONS = ["2024-25"]
TEST_SEASONS = ["2025-26"]


def _get_project_root():
    """Return absolute path to project root (parent of src/)."""
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def load_features(processed_dir):
    """Load processed feature matrices from disk."""
    X = pd.read_csv(os.path.join(processed_dir, "X_features.csv"))
    y = pd.read_csv(os.path.join(processed_dir, "y_target.csv")).squeeze()
    meta = pd.read_csv(os.path.join(processed_dir, "metadata.csv"))
    weights = pd.read_csv(os.path.join(processed_dir, "sample_weights.csv")).squeeze()
    return X, y, meta, weights


def assert_no_leakage(X):
    """Raise error if any raw same-GW column is found in the feature matrix."""
    leaky_found = [c for c in LEAKY_COLS if c in X.columns]
    if leaky_found:
        raise ValueError(
            f"\nDATA LEAKAGE DETECTED!\n"
            f"Raw same-GW columns found in feature matrix:\n  {leaky_found}\n"
            f"These are known only AFTER the match — must be removed."
        )


def print_feature_columns(X):
    """Print the full feature column list for manual review."""
    print("\n" + "=" * 70)
    print("FEATURE MATRIX COLUMNS (X) — REVIEW REQUIRED")
    print("=" * 70)
    for i, col in enumerate(X.columns, 1):
        print(f"  {i:3d}. {col}")
    print(f"\n  Total features: {len(X.columns)}")
    print(f"  Feature matrix shape: {X.shape}")
    print(f"  Target: total_points")
    print("=" * 70)


def time_based_split(X, y, meta, weights):
    """Split data using seasons (time-based, no shuffling)."""
    train_mask = meta["season"].isin(TRAIN_SEASONS)
    val_mask = meta["season"].isin(VAL_SEASONS)
    test_mask = meta["season"].isin(TEST_SEASONS)

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    w_train = weights[train_mask]
    rounds_val = meta.loc[val_mask, "round"]
    rounds_test = meta.loc[test_mask, "round"]

    return ((X_train, y_train, w_train),
            (X_val, y_val, rounds_val),
            (X_test, y_test, rounds_test))


def train_ridge(X_train, y_train, w_train, X_val, y_val, rounds_val):
    """Train Ridge regression baseline."""
    print("\n" + "=" * 70)
    print("TRAINING BASELINE: Ridge Regression")
    print("=" * 70)

    # Pipeline: impute NaN, scale, then Ridge
    ridge_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=1.0)),
    ])

    ridge_pipe.fit(X_train, y_train, ridge__sample_weight=w_train)

    y_val_pred = ridge_pipe.predict(X_val)
    evaluate_model(y_val.values, y_val_pred, "Ridge (validation 2024-25)",
                   rounds=rounds_val)

    return ridge_pipe


def naive_baseline(X_val, y_val, rounds_val, X_test, y_test, rounds_test):
    """
    Sanity-check baseline: predict total_points using rolling_3_avg_total_points
    directly, with NO model. If our models can't beat this, they add no value.
    """
    print("\n" + "=" * 70)
    print("NAIVE BASELINE: predict using rolling_3_avg_total_points (no model)")
    print("=" * 70)

    # Handle NaN in rolling_3_avg_total_points (players with no 3-GW history)
    # Use rolling_5 if 3 is unavailable, else fall back to season-most-recent
    for split_name, Xs, ys, rnds in [("validation 2024-25", X_val, y_val, rounds_val),
                                     ("test 2025-26", X_test, y_test, rounds_test)]:
        y_pred = Xs["rolling_3_avg_total_points"].fillna(
            Xs["rolling_5_avg_total_points"]
        )
        # Fallback to mean of y if both NaN (rare)
        y_pred = y_pred.fillna(ys.mean())
        evaluate_model(ys.values, y_pred.values, f"Naive (rolling_3) {split_name}",
                       rounds=rnds)

    return


def train_lightgbm(X_train, y_train, w_train, X_val, y_val, rounds_val):
    """
    Train (and lightly tune) LightGBM regression model.

    Runs a small grid over num_leaves, min_data_in_leaf, learning_rate, and
    n_estimators, selecting the combination with the lowest validation MAE.
    Early stopping (via eval_set) controls overfitting while searching.
    """
    print("\n" + "=" * 70)
    print("TRAINING MAIN MODEL: LightGBM (with light tuning)")
    print("=" * 70)

    base_params = {
        "objective": "regression",
        "metric": "mae",
        "max_depth": -1,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "verbose": -1,
        "early_stopping_rounds": 30,
        "n_jobs": -1,
    }

    # Light weight tuning grid
    param_grid = {
        "num_leaves": [15, 31],
        "min_data_in_leaf": [30, 60],
        "learning_rate": [0.05, 0.08],
    }
    # n_estimators is effectively capped by early stopping; we still set a
    # ceiling so the search is not cut off prematurely.
    N_ESTIMATORS_CAP = 800

    # Handle NaN for LightGBM (it supports NaN natively, so no imputer needed).

    best_model, best_mae, best_params = None, float("inf"), None
    n_combos = len(list(ParameterGrid(param_grid)))
    print(f"  Searching {n_combos} parameter combos (validated on 2024-25)...")

    for i, combo in enumerate(ParameterGrid(param_grid), 1):
        params = dict(base_params)
        params.update(combo)
        params["n_estimators"] = N_ESTIMATORS_CAP

        model = lgb.LGBMRegressor(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            sample_weight=w_train,
        )
        y_val_pred = model.predict(X_val)
        mae = mean_absolute_error(y_val.values, y_val_pred)
        n_trees = model.best_iteration_ if hasattr(model, "best_iteration_") else None
        print(f"    [{i}/{n_combos}] {combo}  -> val_mae={mae:.4f}  (trees={n_trees})")

        if mae < best_mae:
            best_mae, best_model, best_params = mae, model, combo

    print(f"\n  Best params: {best_params}")
    print(f"  Best validation MAE: {best_mae:.4f}")

    y_val_pred = best_model.predict(X_val)
    evaluate_model(y_val.values, y_val_pred, "LightGBM (tuned, validation 2024-25)",
                   rounds=rounds_val)

    return best_model


def train_and_evaluate():
    """Main training + evaluation pipeline."""
    project_root = _get_project_root()
    processed_dir = os.path.join(project_root, "data", "processed")
    models_dir = os.path.join(project_root, "models")
    os.makedirs(models_dir, exist_ok=True)

    # 1. Load
    X, y, meta, weights = load_features(processed_dir)
    print(f"Loaded features: {X.shape}, target: {y.shape}")

    # 2. Guard: no data leakage
    assert_no_leakage(X)
    print("  ✓ Data leakage check passed.")

    # 3. Print full column list for review
    print_feature_columns(X)

    # 4. Time-based split
    (X_train, y_train, w_train), (X_val, y_val, rounds_val), (X_test, y_test, rounds_test) = \
        time_based_split(X, y, meta, weights)

    print(f"\nTime-based split:")
    print(f"  Train ({TRAIN_SEASONS}):    {X_train.shape[0]:,} rows")
    print(f"  Valid ({VAL_SEASONS}):  {X_val.shape[0]:,} rows")
    print(f"  Test  ({TEST_SEASONS}): {X_test.shape[0]:,} rows")

    # 5. Naive baseline (sanity check) — before models
    naive_baseline(X_val, y_val, rounds_val, X_test, y_test, rounds_test)

    # 6. Train Ridge
    ridge_pipe = train_ridge(X_train, y_train, w_train, X_val, y_val, rounds_val)
    ridge_path = os.path.join(models_dir, "ridge_model.joblib")
    import joblib
    joblib.dump(ridge_pipe, ridge_path)
    print(f"  Saved Ridge model to {ridge_path}")

    # 7. Train LightGBM
    lgb_model = train_lightgbm(X_train, y_train, w_train, X_val, y_val, rounds_val)
    lgb_path = os.path.join(models_dir, "lgbm_model.txt")
    lgb_model.booster_.save_model(lgb_path)
    print(f"  Saved LightGBM model to {lgb_path}")

    # 8. Test on 2025-26
    print("\n" + "=" * 70)
    print("FINAL EVALUATION ON TEST SET (2025-26)")
    print("=" * 70)
    y_test_pred_ridge = ridge_pipe.predict(X_test)
    y_test_pred_lgb = lgb_model.predict(X_test)
    evaluate_model(y_test.values, y_test_pred_ridge, "Ridge (test 2025-26)",
                   rounds=rounds_test)
    evaluate_model(y_test.values, y_test_pred_lgb, "LightGBM (test 2025-26)",
                   rounds=rounds_test)

    # 9. Feature importance (LightGBM)
    print("\n" + "=" * 70)
    print("FEATURE IMPORTANCE (LightGBM)")
    print("=" * 70)
    importance = dict(zip(X.columns, lgb_model.feature_importances_))
    print_feature_importance(importance)

    return ridge_pipe, lgb_model


if __name__ == "__main__":
    ridge_model, lgb_model = train_and_evaluate()
