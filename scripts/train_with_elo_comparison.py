"""
train_with_elo_comparison.py — TIER 3 strict TEST-SET comparison of:
  A) current feature set (39 cols, no Elo)  — the production baseline
  B) additive opp_elo_rating feature (40 cols, self-computed Elo)

BOTH models are retrained from scratch on the SAME train/val split
(train 2021-22..2023-24, val 2024-25, test 2025-26) with the same pipeline,
so the only difference is the added column. test (2025-26) is strictly
unseen — the Elo hyperparameters were calibrated on the END of 2024-25 only.

Adoption rule (same as TIER 2): adopt iff per-position per-GW precision@K
improves clearly (>= +0.02) on a MAJORITY of positions (>=3/4) with no large
MAE/RMSE regression anywhere.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error

import model
import elos

POSITIONS = [(1, "gk", 5), (2, "def", 10), (3, "mid", 10), (4, "fwd", 5)]


def precision_at_k(y_true, y_pred, k):
    n = len(y_true)
    if n == 0:
        return float("nan")
    k = min(k, n)
    return len(set(np.argsort(np.asarray(y_true))[-k:]) &
               set(np.argsort(np.asarray(y_pred))[-k:])) / k


def per_gw_metrics(y_true, y_pred, rounds, k=20):
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_pred),
                       "round": np.asarray(rounds)})
    rhos, precs = [], []
    for _, g in df.groupby("round"):
        if len(g) < 2:
            continue
        r, _ = spearmanr(g["y"], g["p"])
        rhos.append(r)
        precs.append(precision_at_k(g["y"].values, g["p"].values, k))
    return ((np.mean(rhos) if rhos else float("nan")),
            (np.mean(precs) if precs else float("nan")))


def train(X, y, meta, weights):
    (Xtr, ytr, wtr), (Xv, yv, rv), (Xte, yte, rte) = model.time_based_split(
        X, y, meta, weights)
    ridge = model.train_ridge(Xtr, ytr, wtr, Xv, yv, rv)
    lgbm = model.train_lightgbm(Xtr, ytr, wtr, Xv, yv, rv)
    return (ridge, lgbm), (yte, rte)


def predict(model_obj, X_test):
    ridge, lgbm = model_obj
    return (ridge.predict(X_test) + lgbm.predict(X_test)) / 2.0


def main():
    project_root = model._get_project_root()
    processed_dir = os.path.join(project_root, "data", "processed")
    X, y, meta, weights = model.load_features(processed_dir)
    model.assert_no_leakage(X)
    print(f"Base feature matrix: {X.shape}")

    # ---- Add opp_elo_rating (identical derivation for all rows) ----
    tables, state, total = elos.compute_historical_elos()
    print(f"Elo computed over {total} matches.")
    elo_long = pd.concat(
        [t.assign(season=s) for s, t in tables.items()], ignore_index=True)
    key = meta[["season", "round"]].rename(columns={"round": "elo_round"})
    joined = X.join(key)
    m = joined.merge(
        elo_long, left_on=["season", "elo_round", "opponent_team"],
        right_on=["season", "round", "team_id"], how="left")
    missing = m["elo_pre"].isna().sum()
    X40 = X.copy()
    X40["opp_elo_rating"] = m["elo_pre"].values
    print(f"opp_elo_rating join: {len(X40)} rows, missing={missing}  "
          f"(NaN-filled; expected 0)")

    # ---- Train both ----
    print("\n================ WITHOUT ELO (39 cols) ================")
    (m_wo, split_wo) = train(X, y, meta, weights)
    yte_wo, rte_wo = split_wo

    print("\n================ WITH ELO (40 cols) ================")
    (m_with, split_with) = train(X40, y, meta, weights)
    yte_with, rte_with = split_with

    # ---- Test-set metrics ----
    y_pred_wo = predict(m_wo, X[meta["season"].isin(model.TEST_SEASONS)])
    y_pred_with = predict(m_with, X40[meta["season"].isin(model.TEST_SEASONS)])
    y_test = y[meta["season"].isin(model.TEST_SEASONS)]
    r_test = meta.loc[meta["season"].isin(model.TEST_SEASONS), "round"]
    X_test_full = X[meta["season"].isin(model.TEST_SEASONS)]

    mae_wo = mean_absolute_error(y_test.values, y_pred_wo)
    rmse_wo = np.sqrt(mean_squared_error(y_test.values, y_pred_wo))
    rho_wo = per_gw_metrics(y_test.values, y_pred_wo, r_test)[0]
    mae_with = mean_absolute_error(y_test.values, y_pred_with)
    rmse_with = np.sqrt(mean_squared_error(y_test.values, y_pred_with))
    rho_with = per_gw_metrics(y_test.values, y_pred_with, r_test)[0]

    print("\n" + "=" * 96)
    print("TEST SET 2025-26 — WITHOUT vs WITH opp_elo_rating")
    print("=" * 96)
    print(f"  MAE:                 {mae_wo:.4f} (wo)   {mae_with:.4f} (with)   delta {mae_with-mae_wo:+.4f}")
    print(f"  RMSE:                {rmse_wo:.4f} (wo)   {rmse_with:.4f} (with)   delta {rmse_with-rmse_wo:+.4f}")
    print(f"  Spearman/GW mean:    {rho_wo:.4f} (wo)   {rho_with:.4f} (with)   delta {rho_with-rho_wo:+.4f}")

    rows = []
    for pos, name, k in POSITIONS:
        pm = X_test_full["position"] == float(pos)
        yp = y_test[pm].values
        rp = r_test[pm]
        gwo = per_gw_metrics(yp, y_pred_wo[pm.values], rp, k)[1]
        gwi = per_gw_metrics(yp, y_pred_with[pm.values], rp, k)[1]
        rows.append({"position": name.upper(), "k": k,
                     "pwo": gwo, "pwi": gwi, "delta": gwi - gwo})
        print(f"  P@K/{name} ({k}):        {gwo:.4f} (wo)   {gwi:.4f} (with)   delta {gwi-gwo:+.4f}")

    print("\n" + "=" * 96)
    print("DECISION")
    print("=" * 96)
    wins = 0
    for r in rows:
        clear = r["delta"] >= 0.02
        print(f"  {r['position']:<5} delta={r['delta']:+.4f} -> "
              f"{'CLEAR WIN' if clear else ('marginal' if r['delta']>0 else 'lose')}")
        if clear:
            wins += 1
    overall_regression = (mae_with - mae_wo) > 0.10 or (rmse_with - rmse_wo) > 0.15
    print(f"  Clear precision@K wins: {wins}/4 | MAE/RMSE regression: {overall_regression}")
    if wins >= 3 and not overall_regression:
        print("  VERDICT: ADOPT opp_elo_rating (additive feature).")
    else:
        print("  VERDICT: DO NOT ADOPT. Mixed/ambiguous. Keep current features.")


if __name__ == "__main__":
    main()