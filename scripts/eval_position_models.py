"""
eval_position_models.py — TIER 2 (LANGKAH 2): strict TEST-SET comparison.

Compares, on the UNSEEN test season 2025-26:
  A) GLOBAL ensemble (production): 0.5*ridge_model.joblib + 0.5*lgbm_model.txt
     (uses the full 39-column feature matrix incl. 'position')
  B) PER-POSITION ensemble: ridge_{pos}.joblib + lgbm_{pos}.txt routed per row
     by 'position' (per-position models use the 38 features minus 'position')

Metrics are computed PER POSITION (same pool of players), over the same rows:
  - MAE / RMSE (regression error)
  - Spearman rho per-GW mean (ranking)
  - Precision@K per-GW mean (K per position; the actual selection use case)

Decision rule (per the project spec): adopt per-position models ONLY if they
win clearly (>= 0.02 higher mean per-GW precision@K) on a MAJORITY of positions
(>= 3 of 4) AND do not regress badly on MAE/RMSE anywhere. If ambiguous or
mixed, keep the global ensemble and document the result.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from sklearn.metrics import mean_absolute_error, mean_squared_error

import model
import inference

POSITIONS = [
    (1, "gk", 5),   # K for precision@K (pool ~20 GKs per GW)
    (2, "def", 10), # pool ~60 per GW
    (3, "mid", 10), # pool ~100 per GW
    (4, "fwd", 5),  # pool ~20 per GW
]


def lgb_loader(path):
    """Mirror inference.load_models' LightGBM predict (best_iteration-consistent)."""
    booster = lgb.Booster(model_file=path)
    try:
        best_iter = booster.best_iteration
    except Exception:
        best_iter = None

    def lgb_predict(X):
        if best_iter is not None:
            return booster.predict(X, num_iteration=best_iter)
        return booster.predict(X)

    return lgb_predict


def precision_at_k(y_true, y_pred, k):
    n = len(y_true)
    if n == 0:
        return float("nan")
    k = min(k, n)
    true_topk = set(np.argsort(np.asarray(y_true))[-k:])
    pred_topk = set(np.argsort(np.asarray(y_pred))[-k:])
    return len(true_topk & pred_topk) / k


def per_gw_metrics(y_true, y_pred, rounds, k):
    """Per-GW mean Spearman rho and mean precision@k (mirrors evaluate_model)."""
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_pred),
                       "round": np.asarray(rounds)})
    rhos, precs = [], []
    for _, grp in df.groupby("round"):
        if len(grp) < 2:
            continue
        rho, _ = spearmanr(grp["y"], grp["p"])
        rhos.append(rho)
        precs.append(precision_at_k(grp["y"].values, grp["p"].values, k))
    return ((np.mean(rhos) if rhos else float("nan")),
            (np.mean(precs) if precs else float("nan")))


def main():
    project_root = model._get_project_root()
    processed_dir = os.path.join(project_root, "data", "processed")
    models_dir = os.path.join(project_root, "models")

    X, y, meta, weights = model.load_features(processed_dir)
    test_mask = meta["season"].isin(model.TEST_SEASONS)
    X_test = X[test_mask]
    y_test = y[test_mask]
    rounds_test = meta.loc[test_mask, "round"]
    print(f"Test set (2025-26): {X_test.shape[0]:,} rows")

    # A) Global production ensemble
    ridge_g, lgb_g = inference.load_models(models_dir)

    # B) Per-position models
    pos_models = {}
    for pos, name, _ in POSITIONS:
        ridge_p = joblib.load(os.path.join(models_dir, f"ridge_{name}.joblib"))
        lgb_p = lgb_loader(os.path.join(models_dir, f"lgbm_{name}.txt"))
        pos_models[pos] = (ridge_p, lgb_p)

    print("\n" + "=" * 96)
    print("TEST-SET (2025-26) — GLOBAL ENSEMBLE vs PER-POSITION ENSEMBLE")
    print("=" * 96)
    rows = []
    combos = []  # for overall

    for pos, name, k in POSITIONS:
        pos_mask = X_test["position"] == float(pos)
        Xp = X_test[pos_mask]
        yp = y_test[pos_mask]
        rp = rounds_test[pos_mask]
        print(f"\n### POSITION {pos} ({name.upper()})  k={k}  rows={len(Xp)}")

        ridge_p, lgb_p = pos_models[pos]

        Xp_full = Xp                        # 39 cols incl. position (global)
        Xp_nopos = Xp.drop(columns=["position"])  # 38 cols (per-position)

        pred_g = 0.5 * ridge_g.predict(Xp_full) + 0.5 * lgb_g(Xp_full)
        pred_p = 0.5 * ridge_p.predict(Xp_nopos) + 0.5 * lgb_p(Xp_nopos)

        g_mae = mean_absolute_error(yp.values, pred_g)
        p_mae = mean_absolute_error(yp.values, pred_p)
        g_rmse = np.sqrt(mean_squared_error(yp.values, pred_g))
        p_rmse = np.sqrt(mean_squared_error(yp.values, pred_p))
        g_rho, g_pk = per_gw_metrics(yp.values, pred_g, rp, k)
        p_rho, p_pk = per_gw_metrics(yp.values, pred_p, rp, k)

        print(f"  {'metric':<26}{'GLOBAL':>12}{'PER-POS':>12}{'delta':>10}")
        print(f"  {'MAE':<26}{g_mae:>12.4f}{p_mae:>12.4f}{p_mae-g_mae:>+10.4f}")
        print(f"  {'RMSE':<26}{g_rmse:>12.4f}{p_rmse:>12.4f}{p_rmse-g_rmse:>+10.4f}")
        print(f"  {'Spearman per-GW mean':<26}{g_rho:>12.4f}{p_rho:>12.4f}{p_rho-g_rho:>+10.4f}")
        print(f"  {'Precision@K per-GW mean':<26}{g_pk:>12.4f}{p_pk:>12.4f}{p_pk-g_pk:>+10.4f}")

        rows.append({
            "position": name.upper(), "k": k, "rows": len(Xp),
            "g_mae": g_mae, "p_mae": p_mae,
            "g_rmse": g_rmse, "p_rmse": p_rmse,
            "g_rho": g_rho, "p_rho": p_rho,
            "g_pk": g_pk, "p_pk": p_pk,
            "delta_pk": p_pk - g_pk,
        })
        combos.append((pred_g, pred_p))

    # Overall (all rows, all positions) — reference only
    pred_all_g = np.concatenate([c[0] for c in combos])
    pred_all_p = np.concatenate([c[1] for c in combos])
    y_all = y_test.values
    r_all = rounds_test.values
    g_mae = mean_absolute_error(y_all, pred_all_g)
    p_mae = mean_absolute_error(y_all, pred_all_p)
    g_rho, g_pk = per_gw_metrics(y_all, pred_all_g, r_all, 20)
    p_rho, p_pk = per_gw_metrics(y_all, pred_all_p, r_all, 20)
    print("\n### ALL POSITIONS (reference, k=20)")
    print(f"  MAE:                    GLOBAL {g_mae:.4f}  | PER-POS {p_mae:.4f}  | delta {p_mae-g_mae:+.4f}")
    print(f"  Spearman per-GW mean:   GLOBAL {g_rho:.4f}  | PER-POS {p_rho:.4f}  | delta {p_rho-g_rho:+.4f}")
    print(f"  Precision@20 per-GW:    GLOBAL {g_pk:.4f}  | PER-POS {p_pk:.4f}  | delta {p_pk-g_pk:+.4f}")

    # ---- Decision ----
    print("\n" + "=" * 96)
    print("ADOPTION DECISION (per-position models vs global ensemble)")
    print("=" * 96)
    wins = 0
    for r in rows:
        clear = r["delta_pk"] >= 0.02
        regression = (r["p_mae"] - r["g_mae"]) > 0.10 or (r["p_rmse"] - r["g_rmse"]) > 0.15
        tag = "WIN (clear)" if clear else ("WIN (marginal)" if 0 < r["delta_pk"] < 0.02 else "LOSE")
        if regression:
            tag += "  [MAE/RMSE regression!]"
        print(f"  {r['position']:<5} delta_precision@k={r['delta_pk']:+.4f}  -> {tag}")
        if clear and not regression:
            wins += 1
    print(f"  Clear wins without regression: {wins}/4")
    if wins >= 3:
        print("  VERDICT: ADOPT per-position models (majority clear win in precision@K).")
        print("  -> Proceed to LANGKAH 3 (refactor load_models/predict + consumers).")
    else:
        print("  VERDICT: DO NOT ADOPT. Mixed/ambiguous/regressing results.")
        print("  -> Keep the global ensemble; document numbers in README.")


if __name__ == "__main__":
    main()