"""
experiment_oldschool.py — Add 2019-20 & 2020-21 to TRAINING ONLY.

Design (user-approved):
  - Old rows (2019-20, 2020-21) get features built by the EXACT same
    feature_engine helpers used in production, computed over the old era's own
    sequence (rolling/std/form carry only within {2019-20, 2020-21}; element
    grouping identical to production semantics).
  - Modern rows (2021-22..2025-26) are loaded from production X_features.csv
    BIT-IDENTICAL — adding seasons only ADDS rows, never edits existing ones.
  - Split: train = 2019-20..2023-24 | val = 2024-25 | test = 2025-26 (untouched).
  - expected_goals / expected_assists do not exist pre-2021-22 -> FILL_ZERO like
    production for missing-era columns; ict_index & strength features exist.
  - Adoption rule: strict test-set eval, clear >= +0.02 precision@K win on a
    majority of positions (>=2/4), no large MAE/RMSE regression.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
import model
import feature_engine as fe

PROCESSED = os.path.join(model._get_project_root(), "data", "processed")
RAW_OLD = os.path.join(model._get_project_root(), "data", "raw_old")
OLD_SEASONS = ["2019-20", "2020-21"]
POSITIONS = [(1, "gk", 5), (2, "def", 10), (3, "mid", 10), (4, "fwd", 5)]


def read_old(s, fname):
    for enc in ["utf-8", "latin-1"]:
        try:
            return pd.read_csv(os.path.join(RAW_OLD, s, fname), encoding=enc)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"cannot read {s}/{fname}")


def build_old_features():
    """Replicate feature_engine.build_features for the old era only."""
    frames = []
    for s in OLD_SEASONS:
        df = read_old(s, "merged_gw.csv")
        df["season"] = s
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    # position for 2019-20 (& safety) from players_raw element_type
    pr = read_old("2019-20", "players_raw.csv")[["id", "element_type"]]
    pos_map = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
    pr["position"] = pr["element_type"].map(pos_map)
    pr = pr.drop(columns=["element_type"]).rename(columns={"id": "element"})
    if "position" not in df.columns:
        df = df.merge(pr, on="element", how="left")

    # patched season order for the old era only (module state is fine — the
    # production X we reuse was already built)
    fe.SEASON_ORDER = {"2019-20": 0, "2020-21": 1}

    df = fe._clean_raw(df)

    # Mirror production data_loader.clean_merged_gw (minutes > 0) EXACTLY:
    # production filters played-only rows BEFORE feature computation, so the
    # old-era population must match (2021-22+ training_data.csv has 0% inactive).
    # Without this, old seasons carried ~2x rows (41-44% never-played) which
    # dominated training and made LightGBM stop at round 1.
    before = df.groupby("season", sort=False).size().to_dict()
    df = df[df["minutes"] > 0].copy()
    after = df.groupby("season", sort=False).size().to_dict()
    print(f"  [filter minutes>0] before={before} after={after}")
    for s in df["season"].unique():
        share = float((df.loc[df["season"] == s, "minutes"] == 0).mean())
        print(f"  [filter] {s}: minutes==0 share after filter = {100*share:.2f}%")

    df = fe._compute_rolling_features(df)
    df = fe._compute_std_features(df)
    df = fe._compute_form_feature(df)

    teams_frames = []
    for s in OLD_SEASONS:
        t = read_old(s, "teams.csv")
        t["season"] = s
        teams_frames.append(t)
    teams = pd.concat(teams_frames, ignore_index=True)
    df = fe._compute_opponent_features(df, teams)
    df = fe._compute_player_season_weight(df)

    first_gw = df["round"] == 1
    df = df[~first_gw].copy()
    df = fe._drop_raw_columns(df)
    df = fe._encode_position(df)
    df = df.drop(columns=["season_order"], errors="ignore")

    y = df["total_points"].copy()
    meta = df[["element", "season", "round"]].copy()
    weights = df["sample_weight"].copy()
    feature_cols = [c for c in df.columns
                    if c not in ["total_points", "element", "season",
                                 "season_order", "sample_weight"]]
    X = df[feature_cols].copy()
    return X, y, meta, weights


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
    return (np.mean(rhos) if rhos else float("nan")), (np.mean(precs) if precs else float("nan"))


def train_and_eval(X, y, meta, weights, label, train_seasons):
    test_mask = meta["season"].isin(model.TEST_SEASONS)
    val_mask = meta["season"].isin(model.VAL_SEASONS)
    tr_mask = meta["season"].isin(train_seasons)
    Xtr, ytr, wtr = X[tr_mask], y[tr_mask], weights[tr_mask]
    Xv, yv, rv = X[val_mask], y[val_mask], meta.loc[val_mask, "round"]
    Xte, yte, rte = X[test_mask], y[test_mask], meta.loc[test_mask, "round"]
    print(f"\n[{label}] train={len(Xtr):,} val={len(Xv):,} test={len(Xte):,}")

    ridge = model.train_ridge(Xtr, ytr, wtr, Xv, yv, rv)
    lgbm = model.train_lightgbm(Xtr, ytr, wtr, Xv, yv, rv)
    y_pred = (ridge.predict(Xte) + lgbm.predict(Xte)) / 2.0

    mae = mean_absolute_error(yte.values, y_pred)
    rmse = np.sqrt(mean_squared_error(yte.values, y_pred))
    rho = per_gw_metrics(yte.values, y_pred, rte)[0]
    pos_results = {}
    for pos, name, k in POSITIONS:
        pm = Xte["position"] == float(pos)
        pos_results[name] = per_gw_metrics(yte[pm].values, y_pred[pm.values], rte[pm], k)[1]
    return mae, rmse, rho, pos_results, lgbm, Xtr, ytr, wtr, Xv, yv


def build_combined():
    X, y, meta, weights = model.load_features(PROCESSED)
    Xo, yo, metao, wto = build_old_features()
    for c in X.columns:
        if c not in Xo.columns:
            Xo[c] = np.nan
    Xo = Xo[X.columns]
    X_all = pd.concat([Xo, X], ignore_index=True)
    y_all = pd.concat([yo, y], ignore_index=True)
    meta_all = pd.concat([metao, meta], ignore_index=True)
    w_all = pd.concat([wto, weights], ignore_index=True)
    return X_all, y_all, meta_all, w_all


def main():
    X, y, meta, weights = model.load_features(PROCESSED)
    print(f"Production X: {X.shape}")

    Xo, yo, metao, wto = build_old_features()
    missing_feats = [c for c in X.columns if c not in Xo.columns]
    print(f"Old rows: {Xo.shape} | missing cols vs production: {missing_feats}")
    Xo = Xo[[c for c in X.columns if c in Xo.columns]]  # align order
    for c in X.columns:
        if c not in Xo.columns:
            Xo[c] = np.nan
    Xo = Xo[X.columns]
    print(f"Old missing cols filled NaN: {[c for c in X.columns if Xo[c].isna().all()]}")

    # combine: old first, then modern (bit-identical modern rows)
    X_all = pd.concat([Xo, X], ignore_index=True)
    y_all = pd.concat([yo, y], ignore_index=True)
    meta_all = pd.concat([metao, meta], ignore_index=True)
    w_all = pd.concat([wto, weights], ignore_index=True)
    print(f"Combined X_all: {X_all.shape}")
    print(meta_all["season"].value_counts().to_dict())

    print("\n############ A: PRODUCTION SPLIT (5-season, unchanged) ############")
    (mae_a, rmse_a, rho_a, pos_a, _, _, _, _, _, _) = train_and_eval(
        X, y, meta, weights, "A: 5-season train 2021-24/val 2024-25",
        ["2021-22", "2022-23", "2023-24"])

    print("\n############ B: ADD 2019-20 + 2020-21 (7-season train) ############")
    (mae_b, rmse_b, rho_b, pos_b, _, _, _, _, _, _) = train_and_eval(
        X_all, y_all, meta_all, w_all, "B: train 2019-20..2023-24",
        ["2019-20", "2020-21", "2021-22", "2022-23", "2023-24"])

    print("\n" + "=" * 100)
    print("TEST SET 2025-26 — A (production) vs B (added 2019-20, 2020-21)")
    print("=" * 100)
    print(f"  MAE:              {mae_a:.4f} (A)   {mae_b:.4f} (B)   delta {mae_b - mae_a:+.4f}")
    print(f"  RMSE:             {rmse_a:.4f} (A)   {rmse_b:.4f} (B)   delta {rmse_b - rmse_a:+.4f}")
    print(f"  Spearman/GW mean: {rho_a:.4f} (A)   {rho_b:.4f} (B)   delta {rho_b - rho_a:+.4f}")
    rows = []
    for name in [p[1] for p in POSITIONS]:
        rows.append({"name": name, "pa": pos_a[name], "pb": pos_b[name],
                     "delta": pos_b[name] - pos_a[name]})
        print(f"  P@K/{name:<4}: {pos_a[name]:.4f} (A)   {pos_b[name]:.4f} (B)   delta {pos_b[name]-pos_a[name]:+.4f}")

    wins = sum(1 for r in rows if r["delta"] >= 0.02)
    regression = (mae_b - mae_a) > 0.10 or (rmse_b - rmse_a) > 0.15
    print("\nDECISION")
    for r in rows:
        print(f"  {r['name'].upper():<4} delta={r['delta']:+.4f} -> "
              f"{'CLEAR WIN' if r['delta'] >= 0.02 else ('marginal' if r['delta'] > 0 else 'lose')}")
    print(f"  clear wins {wins}/4 | regression {regression}")
    print("  VERDICT: " + ("ADOPT old-season training data."
                           if (wins >= 2 and not regression) else
                           "DO NOT ADOPT. Document as fourth experiment."))


if __name__ == "__main__":
    main()