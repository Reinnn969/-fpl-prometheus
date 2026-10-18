#!/usr/bin/env python3
"""
compare_feature_drift.py — quantify the 2026-10-16 train/serve feature drift.

Context: src/feature_engine.py changed after data/processed/X_features.csv and
models/ were last written (per-column rolling ceilings + season-boundary
isolation of the rolling window + DGW/congestion fix). inference.py imports the
rolling helpers from feature_engine, so LIVE SERVING now feeds NEW features to
an OLD-trained model. This script measures what that costs.

Three configurations are scored on the same rows:

  A. OLD model + OLD features   — what the model was actually trained on.
                                  The ceiling for any comparison.
  B. OLD model + NEW features   — what PRODUCTION ACTUALLY DOES RIGHT NOW.
                                  A - B is the pure cost of the drift.
  C. NEW model + NEW features   — aligned retrain on the current pipeline.
                                  C vs A says whether the new pipeline is
                                  better or worse once retrained.

Nothing under data/processed/ or models/ is written. New features are cached
under data/experimental/rebuild/, new models under data/experimental/new_models/.

Usage:
    python3 scripts/compare_feature_drift.py
"""

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from feature_engine import build_features                      # noqa: E402
from inference import get_feature_columns, load_models         # noqa: E402
import model as model_mod                                      # noqa: E402

PROCESSED = os.path.join(ROOT, "data", "processed")
MODELS_DIR = os.path.join(ROOT, "models")
EXP = os.path.join(ROOT, "data", "experimental")
REBUILD_DIR = os.path.join(EXP, "rebuild")
NEW_MODELS_DIR = os.path.join(EXP, "new_models")


def _load_or_build_new_features(rebuild=False):
    """
    The feature matrix the CURRENT feature_engine produces from the SAME
    training_data.csv. Cached — build_features costs ~2 min.
    """
    os.makedirs(REBUILD_DIR, exist_ok=True)
    xp = os.path.join(REBUILD_DIR, "X_features_new.csv")
    yp = os.path.join(REBUILD_DIR, "y_target_new.csv")
    mp = os.path.join(REBUILD_DIR, "metadata_new.csv")
    wp = os.path.join(REBUILD_DIR, "sample_weights_new.csv")
    if all(os.path.exists(p) for p in (xp, yp, mp, wp)) and not rebuild:
        return (pd.read_csv(xp),
                pd.read_csv(yp).squeeze(),
                pd.read_csv(mp),
                pd.read_csv(wp).squeeze())

    X, y, meta, weights = build_features(PROCESSED, verbose=False)
    X.to_csv(xp, index=False)
    y.to_csv(yp, index=False)
    meta.to_csv(mp, index=False)
    weights.to_csv(wp, index=False)
    return X, y, meta, weights


def metrics(y_true, y_pred, tag, rounds=None):
    """Overall + per-GW MAE/RMSE/Spearman/BIAS."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    sp = pd.Series(y_pred).corr(pd.Series(y_true), method="spearman")
    row = {
        "config": tag, "n": len(y_true),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "spearman": float(sp) if pd.notna(sp) else np.nan,
        "bias": float(err.mean()),
        "std_pred": float(np.std(y_pred)),
        "std_actual": float(np.std(y_true)),
    }
    if rounds is not None:
        per = []
        for gw, idx in pd.Series(np.arange(len(y_true))).groupby(
                np.asarray(rounds)).groups.items():
            idx = np.asarray(idx)
            if len(idx) < 20:
                continue
            sp_gw = pd.Series(y_pred[idx]).corr(
                pd.Series(y_true[idx]), method="spearman")
            per.append({"gw": int(gw), "n": len(idx),
                        "mae": float(np.abs(err[idx]).mean()),
                        "spearman": float(sp_gw) if pd.notna(sp_gw) else np.nan})
        row["_per_gw"] = pd.DataFrame(per)
    return row


def _ens(ridge, lgb_predict, X):
    return 0.5 * ridge.predict(X) + 0.5 * lgb_predict(X)


def _lgb_predict_from_booster(path):
    """load_models' contract: a callable taking X. Mirrors inference.load_models
    (raw Booster at best_iteration) so C is scored the same way as A and B."""
    import lightgbm as lgb
    booster = lgb.Booster(model_file=path)
    best_it = booster.best_iteration or booster.num_trees()

    def _predict(X):
        return booster.predict(np.asarray(X, dtype=float), num_iteration=best_it)

    return _predict


def main():
    cols = get_feature_columns()
    os.makedirs(NEW_MODELS_DIR, exist_ok=True)

    print("Loading two feature matrices...")
    X_old = pd.read_csv(os.path.join(PROCESSED, "X_features.csv"))[cols]
    y_old = pd.read_csv(os.path.join(PROCESSED, "y_target.csv")).squeeze()
    meta_old = pd.read_csv(os.path.join(PROCESSED, "metadata.csv"))
    w_old = pd.read_csv(os.path.join(PROCESSED, "sample_weights.csv")).squeeze()
    meta_old["season"] = meta_old["season"].astype(str)

    X_new, y_new, meta_new, w_new = _load_or_build_new_features()
    X_new = X_new[cols]
    meta_new["season"] = meta_new["season"].astype(str)

    print(f"  old features {X_old.shape} | new features {X_new.shape}")
    same_y = bool(np.allclose(y_old.to_numpy(float), y_new.to_numpy(float),
                              equal_nan=True))
    print(f"  targets identical across both matrices: {same_y}")

    # ---- A/B: the committed models -----------------------------------------
    print("\nLoading committed models from models/ ...")
    ridge_old, lgb_old = load_models(MODELS_DIR)

    # ---- C: retrain the same architectures on the current pipeline ---------
    print("\nTraining NEW models on the rebuilt matrix (same code path as "
          "src/model.py, same split) ...")
    (Xtr, ytr, wtr), (Xva, yva, rva), (Xte, yte, rte) = model_mod.time_based_split(
        X_new, y_new, meta_new, w_new)
    ridge_new = model_mod.train_ridge(Xtr, ytr, wtr, Xva, yva, rva)
    lgb_new = model_mod.train_lightgbm(Xtr, ytr, wtr, Xva, yva, rva)

    import joblib
    joblib.dump(ridge_new, os.path.join(NEW_MODELS_DIR, "ridge_model.joblib"))
    lgb_new.booster_.save_model(os.path.join(NEW_MODELS_DIR, "lgbm_model.txt"))
    lgb_new_path = os.path.join(NEW_MODELS_DIR, "lgbm_model.txt")
    lgb_new = _lgb_predict_from_booster(lgb_new_path)
    print(f"  new models -> {NEW_MODELS_DIR}")

    # ---- Score every configuration on each season --------------------------
    rows = []
    per_gw_frames = []
    for season in ["2024-25", "2025-26"]:
        m_old = (meta_old["season"] == season).to_numpy()
        m_new = (meta_new["season"] == season).to_numpy()
        Xo = X_old[m_old].astype(float)
        Xn = X_new[m_new].astype(float)
        yo = y_old[m_old].to_numpy(float)
        yn = y_new[m_new].to_numpy(float)
        ro = meta_old.loc[m_old, "round"].to_numpy()
        rn = meta_new.loc[m_new, "round"].to_numpy()

        configs = [
            ("A: OLD model + OLD features",
             _ens(ridge_old, lgb_old, Xo), yo, ro),
            ("B: OLD model + NEW features (LIVE today)",
             _ens(ridge_old, lgb_old, Xn), yn, rn),
            ("C: NEW model + NEW features (aligned)",
             _ens(ridge_new, lgb_new, Xn), yn, rn),
        ]
        for tag, pred, yy, rr in configs:
            r = metrics(yy, pred, tag, rounds=rr)
            r["season"] = season
            per = r.pop("_per_gw")
            per["season"] = season
            per["config"] = tag
            per_gw_frames.append(per)
            rows.append(r)

    tbl = pd.DataFrame(rows)[["season", "config", "n", "mae", "rmse",
                              "spearman", "bias", "std_pred", "std_actual"]]

    print("\n" + "=" * 100)
    print("FEATURE-DRIFT IMPACT — same rows, three configurations")
    print("=" * 100)
    for season in ["2024-25", "2025-26"]:
        sub = tbl[tbl["season"] == season].drop(columns=["season"])
        print(f"\n--- {season} "
              f"({'in-sample / tuning' if season == '2024-25' else 'HOLDOUT'}) ---")
        print(sub.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n" + "=" * 100)
    print("DELTA (B - A): the pure cost of serving NEW features to the OLD model")
    print("DELTA (C - A): retrain effect — new pipeline vs what was shipped")
    print("=" * 100)
    delta_rows = []
    for season in ["2024-25", "2025-26"]:
        s = tbl[tbl["season"] == season].set_index("config")
        a = s.iloc[0]
        for label, idx in [("B - A", 1), ("C - A", 2)]:
            r = s.iloc[idx]
            delta_rows.append({
                "season": season, "delta": label,
                "d_mae": r["mae"] - a["mae"],
                "d_rmse": r["rmse"] - a["rmse"],
                "d_spearman": r["spearman"] - a["spearman"],
                "d_bias": r["bias"] - a["bias"],
            })
    print(pd.DataFrame(delta_rows).to_string(
        index=False, float_format=lambda v: f"{v:+.4f}"))

    os.makedirs(EXP, exist_ok=True)
    tbl.to_csv(os.path.join(EXP, "feature_drift_comparison.csv"), index=False)
    pg = pd.concat(per_gw_frames, ignore_index=True)
    pg.to_csv(os.path.join(EXP, "feature_drift_per_gw.csv"), index=False)
    print(f"\nSaved -> {os.path.join(EXP, 'feature_drift_comparison.csv')}")
    print(f"Saved -> {os.path.join(EXP, 'feature_drift_per_gw.csv')}")

    spread = pg.groupby(["season", "config"])["spearman"].agg(["min", "max", "mean"])
    print("\nPer-GW Spearman spread (is the signal stable gameweek to gameweek?):")
    print(spread.to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
