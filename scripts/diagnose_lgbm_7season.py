"""
diagnose_lgbm_7season.py — LANGKAH 1: diagnose the LightGBM underfit seen in
the 7-season training experiment (val stopped at 1-2 trees).

Diagnoses (numbers only, NO fixes):
  1. Full validation MAE curve per tree for the best grid combo (+60 rounds):
     is the minimum genuinely at round 1-2, or is early stopping misfiring?
  2. Are hyperparameters freshly tuned for the 7-season data, or stale from
     the 5-season run? (show grid + best combo per dataset)
  3. sample_weight scaling: what fraction of training rows are down-weighted
     (partial season, w=0.3) per season, old vs modern?
  4. Feature-scale outliers for non-NaN columns across old vs modern seasons,
     incl. double-gameweek artifacts (minutes > 100).
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
import lightgbm as lgb

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
import model
import experiment_oldschool as ex  # noqa: E402  (reuses the exact build)


def val_curve(Xtr, ytr, wtr, Xv, yv, params, n_rounds=120):
    params = dict(params)
    params.pop("early_stopping_rounds", None)
    params.pop("n_estimators", None)
    dtr = lgb.Dataset(Xtr, label=ytr, weight=wtr)
    dv = lgb.Dataset(Xv, label=yv, reference=dtr)
    evals = {}
    booster = lgb.train(
        params, dtr, num_boost_round=n_rounds, valid_sets=[dv],
        valid_names=["val"], callbacks=[lgb.record_evaluation(evals)],
    )
    return evals["val"][params.get("metric", "l1")]


def main():
    X, y, meta, weights = model.load_features(model._get_project_root() + "/data/processed")
    X_all, y_all, meta_all, w_all = ex.build_combined()

    t7 = meta_all["season"].isin(["2019-20", "2020-21", "2021-22", "2022-23", "2023-24"])
    v_mask = meta_all["season"].isin(model.VAL_SEASONS)
    te_mask = meta_all["season"].isin(model.TEST_SEASONS)

    Xtr, ytr, wtr = X_all[t7], y_all[t7], w_all[t7]
    Xv, yv = X_all[v_mask], y_all[v_mask]
    Xte, yte = X_all[te_mask], y_all[te_mask]
    print(f"7-season: train={len(Xtr):,} val={len(Xv):,} test={len(Xte):,}")

    # ---------- 2. Hyperparams: fresh tuning for 7-season? ----------
    print("\n" + "=" * 80)
    print("[2] HYPERPARAMETER TUNING — re-run per dataset?")
    print("=" * 80)
    grid = {"num_leaves": [15, 31], "min_data_in_leaf": [30, 60], "learning_rate": [0.05, 0.08]}
    print("  param_grid:", grid, "| N_ESTIMATORS_CAP=800 | early_stopping_rounds=30")
    print("  (train_lightgbm re-runs the full grid on every call — with the 2024-25")
    print("   val. The 7-season run selected lr=0.05 min_data=60 leaves=31 => FRESH, not stale.)")

    # ---------- 1. Validation curve for best grid combo (7-season) ----------
    print("\n" + "=" * 80)
    print("[1] VALIDATION MAE CURVE — best combo, first 60 rounds (7-season train)")
    print("=" * 80)
    best = {"objective": "regression", "metric": "l1", "max_depth": -1,
            "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
            "random_state": 42, "verbose": -1, "n_jobs": -1,
            "num_leaves": 31, "min_data_in_leaf": 60, "learning_rate": 0.05}
    curve = val_curve(Xtr, ytr, wtr, Xv, yv, best, n_rounds=120)
    for i in range(0, 60, 5):
        seg = curve[i:min(i + 5, 60)]
        print(f"    r{min(i+1,60):>3}-{min(i+5,60):>3}: " +
              "  ".join(f"{v:.4f}" for v in seg))
    c = np.array(curve)
    imin = int(np.argmin(c[:60]))
    print(f"  min val MAE = {c[imin]:.4f} at round {imin+1} (of first 60)")
    print(f"  first 5 rounds: {[f'{v:.4f}' for v in curve[:5]]}")
    print(f"  last 5  (r116-120): {[f'{v:.4f}' for v in curve[115:120]]}")
    # same for the prod 5-season split, for comparison of curve shapes
    print("\n  -- comparison: PRODUCTION 5-season split, same combo --")
    p5 = meta["season"].isin(model.TRAIN_SEASONS)
    pv = meta["season"].isin(model.VAL_SEASONS)
    curve5 = val_curve(X[p5], y[p5], weights[p5], X[pv], y[pv], best, n_rounds=120)
    c5 = np.array(curve5)
    i5 = int(np.argmin(c5[:60]))
    print(f"  min val MAE = {c5[i5]:.4f} at round {i5+1} (of first 60)")
    print(f"  first 5 rounds: {[f'{v:.4f}' for v in curve5[:5]]}")

    # ---------- 3. sample_weight scaling ----------
    print("\n" + "=" * 80)
    print("[3] SAMPLE WEIGHTS — fraction of partial-season (w=0.3) per season")
    print("=" * 80)
    wdf = pd.DataFrame({"season": meta_all.loc[t7, "season"], "w": w_all[t7]})
    for s, g in wdf.groupby("season"):
        print(f"  {s}: rows={len(g):>6,}  w=0.3 share={100*(g['w']<1).mean():5.1f}%  mean_w={g['w'].mean():.3f}")

    # ---------- 4. Feature-scale/outlier check ----------
    print("\n" + "=" * 80)
    print("[4] FEATURE & TARGET SCALE — non-NaN cols, old vs modern")
    print("=" * 80)
    feats = ["rolling_3_avg_total_points", "rolling_3_avg_minutes",
             "rolling_3_avg_ict_index", "rolling_3_avg_bps",
             "std_avg_total_points", "std_avg_ict_index", "value"]
    stat = pd.DataFrame({"season": meta_all["season"],
                         **{f: X_all[f].values for f in feats if f in X_all.columns},
                         "y": y_all.values})
    old = stat[stat["season"].isin(["2019-20", "2020-21"])]
    mod = stat[stat["season"].isin(["2021-22", "2022-23", "2023-24"])]
    for f in ["y"] + [f for f in feats if f in X_all.columns]:
        o, m = old[f].dropna(), mod[f].dropna()
        print(f"  {f:<30} old: mean={o.mean():6.2f} std={o.std():6.2f} p99={o.quantile(.99):6.1f} max={o.max():6.1f}"
              f" | mod: mean={m.mean():6.2f} std={m.std():6.2f} p99={m.quantile(.99):6.1f} max={m.max():6.1f}")
    # DGW artifacts: minutes > 100 rows
    m = pd.DataFrame({"season": meta_all["season"],
                      "rolling_3_avg_minutes": X_all["rolling_3_avg_minutes"].values})
    for s in ["2019-20", "2020-21", "2021-22", "2022-23", "2023-24"]:
        g = m[m["season"] == s]["rolling_3_avg_minutes"].dropna()
        print(f"  DGW-marker rolling_3_avg_minutes>{100:>3}: {s}: {int((g > 100).sum()):>5,} rows "
              f"({100*(g>100).mean():.2f}%)  max={g.max():.0f}")
    # extreme targets (y outliers) by season
    for s in ["2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]:
        ys = stat[stat["season"] == s]["y"]
        print(f"  y>15 share: {s}: {100*(ys > 15).mean():.2f}%  max={ys.max()}")


if __name__ == "__main__":
    main()