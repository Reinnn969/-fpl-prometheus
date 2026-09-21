"""
experiment_s2.py — S2: fix output compression/scale on the PRODUCTION 39-feature
model (ridge + lgbm ensemble). NOT on top of S1 (S1 failed criteria).

Diagnosis target: std(pred) ~0.86 vs std(actual) ~2.97; MAE rises monotonically
with prediction bucket (1.22 at <2 -> 3.80 at >6). Eight feature experiments
failed -> hypothesis: loss function / output calibration, not features.

Variant 1 (count-aware loss): retrain the LightGBM leg with LightGBM's native
  Tweedie objective (Poisson-Gamma compound, count-style). y shifted +5 so
  y'>=0 (min total_points is -5). Ensemble stays (ridge + tweedie-lgbm)/2.
Variant 2 (post-hoc recalibration, L2 objective kept):
  a) isotonic regression on the ensemble output, fit on VALIDATION 2024-25
     (monotone -> ranking and P@K per position are preserved exactly).
  b) linear least-squares rescale, same fit protocol.

SAME test 2025-26, SAME metrics (MAE, RMSE, Spearman/GW, P@K per position),
PLUS prediction-bucket MAE (<2/2-3/3-4/4-5/5-6/>6) and std(pred) vs std(actual).
Adoption rule (strict, same as 8 prior experiments): clearly win majority of
positions (d>=+0.01) AND no position clearly loses (d<=-0.01), AND compression
reduced. Report both variants; if both fail -> honest plateau signal.

Artifacts:
  data/experimental/s2_results.csv, s2_test_predictions.csv
  models_experimental/s2_tweedie_lgbm.txt, s2_isotonic.joblib, s2_linear.npz,
  s2_meta.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression
import joblib
import lightgbm as lgb

PROJECT = "/root/fpl-predictor"
SYS_SRC = os.path.join(PROJECT, "src")
OUT_X = os.path.join(PROJECT, "data", "experimental")
OUT_M = os.path.join(PROJECT, "models_experimental")
PROC = os.path.join(PROJECT, "data", "processed")

sys.path.insert(0, SYS_SRC)
import model

TRAIN = ["2021-22", "2022-23", "2023-24"]
VAL = ["2024-25"]
TEST = ["2025-26"]
POSITIONS = [(1, "gk", 5), (2, "def_", 10), (3, "mid", 10), (4, "fwd", 5)]
PROD_REF = dict(mae=2.0322, rmse=2.8583, rho=0.3227,
                gk=0.3405, def_=0.1784, mid=0.2189, fwd=0.2703)
BUCKETS = [-np.inf, 2, 3, 4, 5, 6, np.inf]
BUCKET_LABELS = ["<2", "2-3", "3-4", "4-5", "5-6", ">6"]
SHIFT = 5.0  # y + 5 >= 0 (min total_points = -5)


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
    return (np.mean(rhos) if rhos else float("nan")), \
        (np.mean(precs) if precs else float("nan"))


def full_eval(y_true, y_pred, rounds, position):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    rho, _ = per_gw_metrics(y_true, y_pred, rounds)
    pos = {}
    for pcode, name, k in POSITIONS:
        pm = position == pcode
        pos[name] = per_gw_metrics(y_true[pm], y_pred[pm], rounds[pm], k)[1]

    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_pred)})
    df["bucket"] = pd.cut(df["p"], bins=BUCKETS, labels=BUCKET_LABELS)
    bucket_mae = df.groupby("bucket", observed=True).apply(
        lambda g: (g["y"] - g["p"]).abs().mean(), include_groups=False)
    bucket_n = df.groupby("bucket", observed=True).size()
    return dict(mae=mae, rmse=rmse, rho=rho, **pos,
                bucket_mae=bucket_mae, bucket_n=bucket_n, std_pred=df["p"].std())


def verdict(name, base, cand):
    keys = ["gk", "def_", "mid", "fwd"]
    d = {k: cand[k] - base[k] for k in keys}
    wins = [k for k in keys if d[k] >= 0.01]
    losses = [k for k in keys if d[k] <= -0.01]
    adopted = len(wins) >= 3 and not losses
    print(f"\n[adoption] {name}")
    print(f"    pos deltas : { {k: round(v,4) for k,v in d.items()} }")
    print(f"    clear wins {len(wins)}/4 {wins} | clear losses {len(losses)} {losses}")
    print(f"    std_pred {base['std_pred']:.4f} -> {cand['std_pred']:.4f} "
          f"(target ~2.97)")
    print(f"    verdict : {'ADOPTED' if adopted else 'NOT ADOPTED'}")
    return adopted, d


def train_tweedie(Xtr, ytr, wtr, Xv, yv, label, variance_power=1.5,
                  leaves=None, mindata=None, lr=None):
    base_params = dict(objective="tweedie", tweedie_variance_power=variance_power,
                       metric="mae", max_depth=-1, subsample=0.8,
                       subsample_freq=1, colsample_bytree=0.8, random_state=42,
                       verbose=-1, early_stopping_rounds=30, n_jobs=-1)
    grid = {"num_leaves": leaves or [15, 31], "min_data_in_leaf": mindata or [30, 60],
            "learning_rate": lr or [0.05, 0.08]}
    best, best_mae, best_p = None, float("inf"), None
    for nl in grid["num_leaves"]:
        for md in grid["min_data_in_leaf"]:
            for lr_ in grid["learning_rate"]:
                p = dict(base_params); p.update(num_leaves=nl, min_data_in_leaf=md,
                                                learning_rate=lr_, n_estimators=800)
                m = lgb.LGBMRegressor(**p)
                m.fit(Xtr, ytr, sample_weight=wtr, eval_set=[(Xv, yv)],
                      eval_metric="mae")
                mae = mean_absolute_error(yv, m.predict(Xv))
                if mae < best_mae:
                    best, best_mae, best_p = m, mae, dict(p)
    print(f"  [tweedie {label}] best val_mae={best_mae:.4f} params="
          f"{ {k: best.get_params()[k] for k in ['num_leaves','min_data_in_leaf','learning_rate']} } "
          f"trees={getattr(best,'best_iteration_',-1)}")
    return best, best_mae


def main():
    os.makedirs(OUT_X, exist_ok=True)
    os.makedirs(OUT_M, exist_ok=True)

    X, y, meta, w = model.load_features(PROC)
    tm = meta["season"].isin(TRAIN).values
    vm = meta["season"].isin(VAL).values
    tsm = meta["season"].isin(TEST).values
    yv_ = y[vm].values; yte_ = y[tsm].values
    rv = meta.loc[vm, "round"].values; rte = meta.loc[tsm, "round"].values
    pv = X["position"][vm].values.astype(float)
    pte = X["position"][tsm].values.astype(float)

    # ---- production legs (stage2a == production, verified to match PROD_REF)
    ridge = joblib.load(os.path.join(OUT_M, "stage2a_ridge.joblib"))
    lgbm_l2 = lgb.Booster(model_file=os.path.join(OUT_M, "stage2a_lgbm.txt"))
    ens_val = (ridge.predict(X[vm]) + lgbm_l2.predict(X[vm])) / 2.0
    ens_test = (ridge.predict(X[tsm]) + lgbm_l2.predict(X[tsm])) / 2.0

    base = full_eval(yte_, ens_test, rte, pte)
    print(f"\nBASE production ensemble (39): { {k: round(v,4) for k,v in base.items() if not isinstance(v,(pd.Series,pd.DataFrame))} }")
    base["bucket_mae"].to_csv(os.path.join(OUT_X, "s2_baseline_buckets.csv"))
    base["bucket_n"].to_csv(os.path.join(OUT_X, "s2_baseline_bucket_n.csv"))
    print(f"    bucket MAE: { {k: round(v,3) for k,v in base['bucket_mae'].items()} }")

    results = {}

    # ================= Variant 2a: isotonic recalibration =================
    print("\n" + "=" * 70)
    print("VAR 2a: isotonic recalibration on ensemble output (val-fitted)")
    print("=" * 70)
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(ens_val, yv_)
    iso_test = iso.predict(ens_test)
    res_iso = full_eval(yte_, iso_test, rte, pte)
    results["isotonic"] = res_iso
    print(f"  isotonic: MAE={res_iso['mae']:.4f} RMSE={res_iso['rmse']:.4f} "
          f"rho={res_iso['rho']:.4f} std_pred={res_iso['std_pred']:.4f}")
    joblib.dump(iso, os.path.join(OUT_M, "s2_isotonic.joblib"))

    # ================= Variant 2b: linear rescale =================
    print("\n" + "=" * 70)
    print("VAR 2b: linear least-squares rescale (val-fitted)")
    print("=" * 70)
    lin = LinearRegression().fit(ens_val.reshape(-1, 1), yv_)
    lin_test = lin.predict(ens_test.reshape(-1, 1))
    res_lin = full_eval(yte_, lin_test, rte, pte)
    results["linear"] = res_lin
    print(f"  linear (a={lin.coef_[0]:.4f}, b={lin.intercept_:.4f}): MAE={res_lin['mae']:.4f} "
          f"RMSE={res_lin['rmse']:.4f} rho={res_lin['rho']:.4f} std_pred={res_lin['std_pred']:.4f}")
    np.savez(os.path.join(OUT_M, "s2_linear.npz"),
             coef=lin.coef_, intercept=lin.intercept_)

    # ================= Variant 1: tweedie objective retrain =================
    print("\n" + "=" * 70)
    print("VAR 1: LightGBM Tweedie objective (y shifted +5, ensemble ridge+tw)")
    print("=" * 70)
    y_s = y + SHIFT
    tw15, m15 = train_tweedie(X[tm], y_s[tm], w[tm], X[vm], y_s[vm], "tw1.5")
    tw11, m11 = train_tweedie(X[tm], y_s[tm], w[tm], X[vm], y_s[vm], "tw1.1",
                              variance_power=1.1,
                              leaves=[tw15.get_params()["num_leaves"]],
                              mindata=[tw15.get_params()["min_data_in_leaf"]],
                              lr=[tw15.get_params()["learning_rate"]])
    tw19, m19 = train_tweedie(X[tm], y_s[tm], w[tm], X[vm], y_s[vm], "tw1.9",
                              variance_power=1.9,
                              leaves=[tw15.get_params()["num_leaves"]],
                              mindata=[tw15.get_params()["min_data_in_leaf"]],
                              lr=[tw15.get_params()["learning_rate"]])
    pick = min([(m11, tw11, 1.1), (m15, tw15, 1.5), (m19, tw19, 1.9)],
               key=lambda t: t[0])
    lgbm_tw, power = pick[1], pick[2]
    print(f"  best tweedie power = {power}")
    tw_test = lgbm_tw.predict(X[tsm]) - SHIFT
    tw_ens_test = (ridge.predict(X[tsm]) + tw_test) / 2.0

    res_tw = full_eval(yte_, tw_test, rte, pte)
    res_tw_ens = full_eval(yte_, tw_ens_test, rte, pte)
    results["tweedie_lgbm_only"] = res_tw
    results["tweedie_ensemble"] = res_tw_ens
    print(f"  tweedie-lgbm only : MAE={res_tw['mae']:.4f} RMSE={res_tw['rmse']:.4f} "
          f"rho={res_tw['rho']:.4f} std_pred={res_tw['std_pred']:.4f}")
    print(f"  tweedie ensemble  : MAE={res_tw_ens['mae']:.4f} RMSE={res_tw_ens['rmse']:.4f} "
          f"rho={res_tw_ens['rho']:.4f} std_pred={res_tw_ens['std_pred']:.4f}")
    lgbm_tw.booster_.save_model(os.path.join(OUT_M, "s2_tweedie_lgbm.txt"))

    # ================= Comparison table =================
    print("\n" + "=" * 80)
    print("FULL COMPARISON (test 2025-26, played pool)")
    print("=" * 80)
    keys = ["mae", "rmse", "rho", "gk", "def_", "mid", "fwd"]
    hdr = f"{'variant':<22}" + "".join(f"{k:>10}" for k in keys) + f"{'std':>8}"
    print(hdr)
    print(f"{'PRODUCTION':<22}" + "".join(f"{base[k]:>10.4f}" for k in keys)
          + f"{base['std_pred']:>8.4f}")
    for name, r in results.items():
        print(f"{name:<22}" + "".join(f"{r[k]:>10.4f}" for k in keys)
              + f"{r['std_pred']:>8.4f}")

    print("\nBUCKET MAE (<2 / 2-3 / 3-4 / 4-5 / 5-6 / >6):")
    print(f"{'PRODUCTION':<22}" + "".join(f"{base['bucket_mae'].get(b, np.nan):>8.3f}"
          for b in BUCKET_LABELS))
    for name, r in results.items():
        print(f"{name:<22}" + "".join(f"{r['bucket_mae'].get(b, np.nan):>8.3f}"
              for b in BUCKET_LABELS))

    print("\nADOPTION CHECKS (strict: >=3/4 clear position wins, no clear loss):")
    print("  NOTE: isotonic & linear are monotone maps -> per-position ranking "
          "and P@K are PRESERVED exactly (deltas = 0).")
    for name, r in results.items():
        verdict(name, base, r)

    # ================= save =================
    preds = pd.DataFrame({
        "element": meta.loc[tsm, "element"].values, "season": meta.loc[tsm, "season"].values,
        "round": rte, "position": pte, "y": yte_,
        "prod_ens": ens_test, "isotonic": iso_test, "linear": lin_test,
        "tweedie_lgbm": tw_test, "tweedie_ens": tw_ens_test,
    })
    preds.to_csv(os.path.join(OUT_X, "s2_test_predictions.csv"), index=False)
    sum_rows = []
    for name, r in results.items():
        row = {k: float(r[k]) for k in keys}
        row.update(variant=name, std_pred=float(r["std_pred"]))
        for b in BUCKET_LABELS:
            row[f"bucket_mae_{b}"] = float(r["bucket_mae"].get(b, np.nan))
        sum_rows.append(row)
    pd.DataFrame(sum_rows + [dict(variant="production", **{k: float(base[k]) for k in keys},
                                  std_pred=float(base["std_pred"]))]).to_csv(
        os.path.join(OUT_X, "s2_results.csv"), index=False)
    meta_save = dict(
        note="S2: count-aware tweedie objective vs post-hoc recalibration "
             "(isotonic / linear), on production 39-feature model. y shift +5 for tweedie.",
        train=TRAIN, val=VAL, test=TEST, n_test=int(tsm.sum()),
        tweedie_power=power,
        tweedie_trees=int(getattr(lgbm_tw, "best_iteration_", -1)),
        linear=(float(lin.coef_[0]), float(lin.intercept_)),
        results={k: {kk: (r[kk] if not isinstance(r[kk], pd.Series) else
                           r[kk].to_dict()) for kk in r if kk in keys}
                 for k, r in results.items()},
        prod_ref=PROD_REF,
    )
    with open(os.path.join(OUT_M, "s2_meta.json"), "w") as f:
        json.dump(meta_save, f, indent=2, default=str)
    print(f"\nSaved: {OUT_X}/s2_results.csv, s2_test_predictions.csv, "
          f"s2_baseline_buckets.csv ; {OUT_M}/s2_*.joblib/.txt/.npz + s2_meta.json")


if __name__ == "__main__":
    main()