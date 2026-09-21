"""
train_position_models.py — Train separate Ridge + LightGBM models per position.

TIER 2 (LANGKAH 1): trains 8 model files under models/:
  ridge_gk.joblib  lgbm_gk.txt
  ridge_def.joblib lgbm_def.txt
  ridge_mid.joblib lgbm_mid.txt
  ridge_fwd.joblib lgbm_fwd.txt

Same pipeline as the global model (model.py):
  - imputer median + StandardScaler + Ridge(alpha=1.0) for Ridge
  - same LightGBM tuning grid, validatied per position on 2024-25
  - time-based split: train 2021-22..2023-24, val 2024-25, test 2025-26

The per-position models drop the 'position' feature (constant within a
position). The existing global models (ridge_model.joblib / lgbm_model.txt)
are left untouched — this script writes only the *_gk/*_def/*_mid/*_fwd files.
"""

import os
import sys

# Ensure src is in path when run as script
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import joblib

import model
from utils import evaluate_model, print_feature_importance

POSITIONS = [
    (1, "gk"),
    (2, "def"),
    (3, "mid"),
    (4, "fwd"),
]

MODEL_SUFFIX = {
    "ridge": "ridge_{name}.joblib",
    "lgbm": "lgbm_{name}.txt",
}


def main():
    project_root = model._get_project_root()
    processed_dir = os.path.join(project_root, "data", "processed")
    models_dir = os.path.join(project_root, "models")
    os.makedirs(models_dir, exist_ok=True)

    # 1. Load
    X, y, meta, weights = model.load_features(processed_dir)
    print(f"Loaded features: {X.shape}, target: {y.shape}")

    # 2. Guard: no data leakage
    model.assert_no_leakage(X)
    print("  \u2713 Data leakage check passed.")

    if "position" not in X.columns:
        raise ValueError("X is missing the 'position' column; cannot split by position.")
    print(f"  Position distribution:\n{X['position'].value_counts().sort_index().to_string()}")

    # 3. Train per position (drop constant 'position' feature)
    for pos, name in POSITIONS:
        print("\n" + "#" * 70)
        print(f"# POSITION {pos} ({name.upper()})")
        print("#" * 70)

        mask = X["position"] == pos
        X_p = X[mask].drop(columns=["position"])
        y_p = y[mask]
        meta_p = meta[mask]
        weights_p = weights[mask]
        print(f"  Rows for {name.upper()}: {len(X_p):,}")

        (X_train, y_train, w_train), (X_val, y_val, rounds_val), \
            (X_test, y_test, rounds_test) = model.time_based_split(
                X_p, y_p, meta_p, weights_p)
        print(f"  Train: {X_train.shape[0]:,}  Val: {X_val.shape[0]:,}  "
              f"Test: {X_test.shape[0]:,}")

        # Ridge
        ridge_pipe = model.train_ridge(X_train, y_train, w_train,
                                       X_val, y_val, rounds_val)
        ridge_path = os.path.join(models_dir, MODEL_SUFFIX["ridge"].format(name=name))
        joblib.dump(ridge_pipe, ridge_path)
        print(f"  Saved Ridge model to {ridge_path}")

        # LightGBM
        lgb_model = model.train_lightgbm(X_train, y_train, w_train,
                                         X_val, y_val, rounds_val)
        lgb_path = os.path.join(models_dir, MODEL_SUFFIX["lgbm"].format(name=name))
        lgb_model.booster_.save_model(lgb_path)
        print(f"  Saved LightGBM model to {lgb_path}")

        # 4. Quick per-position test evaluation (rigorous comparison happens in
        #    eval_position_models.py, LANGKAH 2)
        print("\n  PER-POSITION TEST SET (2025-26):")
        y_test_pred_ridge = ridge_pipe.predict(X_test)
        y_test_pred_lgb = lgb_model.predict(X_test)
        evaluate_model(y_test.values, y_test_pred_ridge,
                       f"Ridge-{name} (test 2025-26)", rounds=rounds_test)
        evaluate_model(y_test.values, y_test_pred_lgb,
                       f"LightGBM-{name} (test 2025-26)", rounds=rounds_test)
        print("\n  Feature importance for %s (LightGBM):" % name.upper())
        importance = dict(zip(X_p.columns, lgb_model.feature_importances_))
        print_feature_importance(importance)

    print("\n" + "=" * 70)
    print("DONE. Per-position models written to", models_dir)
    print("=" * 70)


if __name__ == "__main__":
    main()