"""
tune_ensemble_weight.py — Tune the ensemble weight w on the validation season,
then check a held-out test season.

Production ensemble in inference.py is a plain mean:
    y_ens = 0.5 * ridge + 0.5 * lgbm
This script sweeps w in [0, 1] (step 0.05):
    pred(w) = w * ridge + (1 - w) * lgbm
and picks the w that maximizes the metric that matters most for squad/ranking
decisions: per-gameweek Spearman (see README "Evaluation").
It then compares that w against w=0.5 on the NEVER-SEEN test season
(2025-26) with win/loss counts and a paired sign test.

It uses the SAVED production models (models/ridge_model.joblib +
lgbm_model.txt), not re-trained copies, so the result directly applies to the
deployed ensemble.

Usage:
    python scripts/tune_ensemble_weight.py
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon, binomtest
from sklearn.metrics import mean_absolute_error, mean_squared_error

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from model import load_features, time_based_split, VAL_SEASONS, TEST_SEASONS
from utils import precision_at_k
from inference import load_models

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROCESSED = os.path.join(PROJECT_ROOT, "data", "processed")
MODELS = os.path.join(PROJECT_ROOT, "models")

W_GRID = np.linspace(0.0, 1.0, 21)  # step 0.05
PROD_W = 0.5


def build_predictions():
    """Load features/split, use the SAVED production models on val + test."""
    X, y, meta, weights = load_features(PROCESSED)
    (X_train, y_train, w_train), (X_val, y_val, rounds_val), \
        (X_test, y_test, rounds_test) = time_based_split(X, y, meta, weights)

    ridge, lgb_predict = load_models(MODELS)

    def _vp(X, yt, rnds, season):
        df = pd.DataFrame({
            "element": meta.loc[meta["season"].isin(season), "element"].values,
            "round": rnds.values.astype(int),
            "position": X["position"].values.astype(int),
            "y_true": yt.values,
        })
        df["y_ridge"] = ridge.predict(X)
        df["y_lgbm"] = lgb_predict(X)
        return df

    return {
        "val": _vp(X_val, y_val, rounds_val, VAL_SEASONS),
        "test": _vp(X_test, y_test, rounds_test, TEST_SEASONS),
    }


def metrics(df):
    """MAE/RMSE overall + per-GW Spearman & precision@20 (same as evaluate_model)."""
    y = df["y_true"].values
    p = df["p"].values

    mae = mean_absolute_error(y, p)
    rmse = np.sqrt(mean_squared_error(y, p))

    rho_list, p20_list, rounds = [], [], []
    for rnd, gw in df.groupby("round"):
        rho, _ = spearmanr(gw["y_true"], gw["p"])
        rho_list.append(rho)
        p20_list.append(precision_at_k(gw["y_true"].values,
                                       gw["p"].values, k=20))
        rounds.append(int(rnd))

    return {
        "mae": mae,
        "rmse": rmse,
        "rho_per_gw": np.mean(rho_list) if rho_list else float("nan"),
        "p20_per_gw": np.mean(p20_list) if p20_list else float("nan"),
        "rho_gw": np.array(rho_list),
        "p20_gw": np.array(p20_list),
        "rounds": np.array(rounds),
    }


def sweep(df):
    """Prediction per w on one split, return metrics per w."""
    rows = []
    for w in W_GRID:
        df["p"] = w * df["y_ridge"].values + (1 - w) * df["y_lgbm"].values
        m = metrics(df)
        rows.append({
            "w": w,
            "MAE": m["mae"],
            "RMSE": m["rmse"],
            "Spearman/GW": m["rho_per_gw"],
            "P@20/GW": m["p20_per_gw"],
        })
    return pd.DataFrame(rows)


def head_to_head(df, w_a, w_b):
    """Paired per-GW comparison between two weights on a split."""
    pa = w_a * df["y_ridge"].values + (1 - w_a) * df["y_lgbm"].values
    pb = w_b * df["y_ridge"].values + (1 - w_b) * df["y_lgbm"].values

    yt = df["y_true"].values
    out = {"w_a": w_a, "w_b": w_b}
    for key in ("MAE", "RMSE"):
        fn = mean_absolute_error if key == "MAE" else lambda a, b: \
            np.sqrt(mean_squared_error(a, b))
        ma, mb = fn(yt, pa), fn(yt, pb)
        out[key] = (ma, mb, mb - ma)

    rho_a, rho_b, p20_a, p20_b = [], [], [], []
    for rnd, gw in df.groupby("round"):
        i = gw.index
        rho_a.append(spearmanr(gw["y_true"], pa[i])[0])
        rho_b.append(spearmanr(gw["y_true"], pb[i])[0])
        p20_a.append(precision_at_k(gw["y_true"].values, pa[i], k=20))
        p20_b.append(precision_at_k(gw["y_true"].values, pb[i], k=20))
    rho_a, rho_b = np.array(rho_a), np.array(rho_b)
    p20_a, p20_b = np.array(p20_a), np.array(p20_b)

    out["rho_win"] = (rho_a > rho_b).sum()
    out["rho_loss"] = (rho_a < rho_b).sum()
    out["rho_tie"] = (rho_a == rho_b).sum()
    out["rho_mean_diff"] = rho_a.mean() - rho_b.mean()
    out["p20_win"] = (p20_a > p20_b).sum()
    out["p20_loss"] = (p20_a < p20_b).sum()
    out["p20_tie"] = (p20_a == p20_b).sum()
    out["p20_mean_diff"] = p20_a.mean() - p20_b.mean()

    # Paired sign test on per-GW Spearman (ties excluded → conservative)
    n = int((rho_a != rho_b).sum())
    if n >= 1:
        k = int((rho_a > rho_b).sum())
        out["rho_p"] = binomtest(k, n, 0.5, alternative="greater").pvalue
    else:
        out["rho_p"] = float("nan")
    # Wilcoxon signed-rank on the raw differences (all GWs)
    d = rho_a - rho_b
    nonzero = d[d != 0]
    if len(nonzero) >= 10:
        out["wilcoxon_p"] = wilcoxon(nonzero).pvalue
    else:
        out["wilcoxon_p"] = float("nan")

    # number of gameweeks available
    out["n_gw"] = len(rho_a)
    return out


def main():
    print("=" * 76)
    print("ENSEMBLE WEIGHT TUNING — validation 2024-25, test 2025-26")
    print("=" * 76)
    print("Using SAVED production models (models/ ridge + lgbm).")
    data = build_predictions()

    # ---- 1. Validation sweep ----
    print("\n\n### STEP 1 — VALIDATION SWEEP (2024-25) ###")
    print("pred(w) = w*ridge + (1-w)*lgbm")
    val = data["val"]
    res = sweep(val)
    with pd.option_context("display.float_format", lambda v: f"{v:6.4f}"):
        print(res.round(4).to_string(index=False))

    best_ix = res["Spearman/GW"].idxmax()
    best_val = res["Spearman/GW"].max()
    # ties: drain the most-recently-seen w in the plateau, prefer 0.5 anyway
    plateau = res[res["Spearman/GW"] >= best_val - 1e-9]
    candidates = plateau["w"].tolist()
    w_opt = min(candidates, key=lambda w: abs(w - PROD_W))  # closest to 0.5
    print(f"\nOptimal w by per-GW Spearman on validation: {w_opt:.2f} "
          f"(Spearman/GW = {best_val:.4f})")
    print(f"Plateau (= best within 1e-9): {[f'{x:.2f}' for x in candidates]}")
    if w_opt == PROD_W:
        print(f"NOTE: w_opt == production w = {PROD_W} (no change needed)")

    # ---- 2. Test-set comparison: w_opt vs production 0.5 ----
    print("\n\n### STEP 2 — TEST-SET COMPARISON (2025-26, held out) ###")
    print(f"w_opt={w_opt:.2f}  vs  production w={PROD_W}")
    test = data["test"]

    h = head_to_head(test, w_opt, PROD_W)
    print(f"\n  n gameweeks: {h['n_gw']}")
    print(f"  MAE    w_opt={h['MAE'][0]:.4f} | prod={h['MAE'][1]:.4f} "
          f"| diff={h['MAE'][2]:+.4f}")
    print(f"  RMSE   w_opt={h['RMSE'][0]:.4f} | prod={h['RMSE'][1]:.4f} "
          f"| diff={h['RMSE'][2]:+.4f}")
    # Recompute means with the arrays we already have (reuse metrics)
    df = test.copy()
    df["p"] = w_opt * test["y_ridge"].values + (1 - w_opt) * test["y_lgbm"].values
    m_opt = metrics(df)
    df["p"] = PROD_W * test["y_ridge"].values + (1 - PROD_W) * test["y_lgbm"].values
    m_prod = metrics(df)

    print(f"  Spearman/GW  w_opt={m_opt['rho_per_gw']:.4f} | "
          f"prod={m_prod['rho_per_gw']:.4f} "
          f"| diff={m_opt['rho_per_gw'] - m_prod['rho_per_gw']:+.4f}")
    print(f"  P@20/GW      w_opt={m_opt['p20_per_gw']:.4f} | "
          f"prod={m_prod['p20_per_gw']:.4f} "
          f"| diff={m_opt['p20_per_gw'] - m_prod['p20_per_gw']:+.4f}")
    print(f"\n  Per-GW Spearman head-to-head (w_opt vs prod): "
          f"wins {h['rho_win']} / losses {h['rho_loss']} / ties {h['rho_tie']}")
    print(f"  mean per-GW rho difference (w_opt - prod): {h['rho_mean_diff']:+.4f}")
    print(f"  Per-GW P@20 head-to-head: wins {h['p20_win']} / "
          f"losses {h['p20_loss']} / ties {h['p20_tie']}")
    print(f"  Sign test (w_opt > prod on rho): p = {h['rho_p']:.4f}")
    print(f"  Wilcoxon (per-GW rho diff, w_opt-prod): p = {h['wilcoxon_p']:.4f}")

    # convention: significance threshold on the ranking metric
    sig = (h["rho_p"] < 0.05 and h["rho_mean_diff"] > 0) or \
          (h["wilcoxon_p"] < 0.05 and h["rho_mean_diff"] > 0)

    print("\n" + "-" * 76)
    print("CONCLUSION")
    print("-" * 76)
    if w_opt == PROD_W:
        print(f"  w_opt == production {PROD_W} — no code change required.")
    elif not sig:
        print(f"  w_opt={w_opt:.2f} does NOT beat w={PROD_W} significantly "
              f"(mean rho diff {h['rho_mean_diff']:+.4f}, p>=0.05).")
        print("  Difference is noise — keep production w=0.5.")
    else:
        print(f"  KEEP w_opt={w_opt:.2f}: significant improvement in per-GW "
              f"Spearman (diff {h['rho_mean_diff']:+.4f}, p={h['rho_p']:.4f}).")
    print()


if __name__ == "__main__":
    main()