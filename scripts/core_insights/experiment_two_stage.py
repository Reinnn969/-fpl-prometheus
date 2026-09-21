"""
experiment_two_stage.py — S1: two-stage model (P(plays) then E(points|plays)).

PARALLEL, REPORT-ONLY experiment. Never touches production models/ or src/.
Builds on the error diagnosis (29.3% of test rows are cameo 1-45'; the only
systematic error axis is the prediction scale, std(pred)=0.86 vs std(y)=2.97).

Architecture:
  Stage 1 (NEW model):  P(main) classifiers on the FULL pool (0-min rows
      included). Features = the same 39 production features computed with
      DNP-diluted rolling semantics + pre-deadline starts-based features
      (rolling_3/5_avg_starts, prev_starts, prev_played). Two targets:
      plays>0 and plays>30. Baselines: prev_played, rolling minutes > 0.
  Stage 2 (retrains):   the SAME 39 production features, trained ONLY on
      played rows — variant A on minutes>0 (== production), variant B on
      minutes>30. Ridge + LightGBM ensemble, production architecture.
  Stage 3 (combine):    t0 = p0 * E[pts | plays>0] ;  t30 = p30 * E[pts | plays>30].
      Full pool prediction; 0-min rows pull the prediction to ~0.

Evaluation (SAME test 2025-26, SAME README metrics):
  MAE, RMSE, Spearman/GW, P@K per position (GK k=5, DEF k=10, MID k=10, FWD k=5)
  + cameo (1-45') vs starter (>45') breakdown.
  Production baseline == the ensemble (ridge + lgbm)/2 on the SAME rows,
  including a synthetic full-pool extension for 0-min rows (production-semantic
  features forward-filled from each player's prior played GW).

Adoption criteria: clearly win the majority of position breakdowns AND improve
the cameo subset. Otherwise NOT adopted.

Artifacts:
  data/experimental/two_stage_*.csv
  models_experimental/stage1_*.txt, stage2*_ridge.joblib, stage2*_lgbm.txt, two_stage_meta.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score
import joblib
import lightgbm as lgb

PROJECT = "/root/fpl-predictor"
SYS_SRC = os.path.join(PROJECT, "src")
OUT_X = os.path.join(PROJECT, "data", "experimental")
OUT_M = os.path.join(PROJECT, "models_experimental")
RAW = os.path.join(PROJECT, "data", "raw")
PROC = os.path.join(PROJECT, "data", "processed")

sys.path.insert(0, SYS_SRC)
import model
import feature_engine as fe
import data_loader as dl

TRAIN = ["2021-22", "2022-23", "2023-24"]
VAL = ["2024-25"]
TEST = ["2025-26"]
ALL_SEASONS = TRAIN + VAL + TEST

POSITIONS = [(1, "gk", 5), (2, "def_", 10), (3, "mid", 10), (4, "fwd", 5)]

# Production reference on the SAME test 2025-26 (ensemble ridge+lgbm, played pool).
PROD_REF = dict(mae=2.0322, rmse=2.8583, rho=0.3227,
                gk=0.3405, def_=0.1784, mid=0.2189, fwd=0.2703)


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


# ---------------------------------------------------------------------------
# STEP 0: full-pool raw data (incl. 0-minute rows) + stage-1 labels
# ---------------------------------------------------------------------------
def load_teams():
    return pd.read_csv(os.path.join(PROC, "teams_strength.csv"))


def load_full_pool():
    frames = []
    for s in ALL_SEASONS:
        df = pd.read_csv(os.path.join(RAW, s, "merged_gw.csv"))
        df["season"] = s
        frames.append(df)
    fp = pd.concat(frames, ignore_index=True)
    drop = [c for c in (dl.DROP_COLS + fe.DROP_COLS) if c in fp.columns]
    fp = fp.drop(columns=drop)
    for col in fe.FILL_ZERO_COLS:
        if col in fp.columns:
            fp[col] = fp[col].fillna(0)
    for col in dl.STRING_TO_FLOAT_COLS:
        if col in fp.columns and fp[col].dtype == object:
            fp[col] = pd.to_numeric(fp[col], errors="coerce")
    return fp


def build_stage1_matrix(fp, teams):
    """DNP-diluted rolling semantics over the full pool + starts features."""
    df = fp.copy()
    df = fe._encode_position(df)
    df = fe._compute_rolling_features(df)
    df = fe._compute_std_features(df)
    df = fe._compute_form_feature(df)
    df = fe._compute_opponent_features(df, teams)
    df = fe._compute_player_season_weight(df)

    df = df.sort_values(["element", "season_order", "round"]).reset_index(drop=True)
    if "starts" not in df.columns:
        df["starts"] = 0.0  # pre-2022 seasons: column absent -> treat as 0 (matches production)
    g = df.groupby("element")
    df["rolling_3_avg_starts"] = g["starts"].transform(
        lambda x: x.rolling(3, min_periods=1).mean().shift(1))
    df["rolling_5_avg_starts"] = g["starts"].transform(
        lambda x: x.rolling(5, min_periods=1).mean().shift(1))
    df["prev_starts"] = g["starts"].shift(1)
    df["prev_played"] = (g["minutes"].shift(1) > 0).astype(float)

    df["plays0"] = (df["minutes"] > 0).astype(int)
    df["plays30"] = (df["minutes"] > 30).astype(int)

    # GW1 rows dropped (no prior history) — matches production.
    df = df[df["round"] > 1].reset_index(drop=True)

    labels = df[["element", "season", "round", "position", "was_home",
                 "opponent_team", "value", "minutes", "total_points",
                 "starts", "plays0", "plays30"]].copy()

    exclude = set(fe.RAW_PERF_COLS) | {"total_points", "element", "season",
                                       "season_order", "sample_weight",
                                       "plays0", "plays30"}
    cols1 = [c for c in df.columns if c not in exclude]
    X1 = df[cols1].reset_index(drop=True)
    return labels.reset_index(drop=True), X1


# ---------------------------------------------------------------------------
# STEP 1: stage-1 classifiers
# ---------------------------------------------------------------------------
def train_classifier(Xtr, ytr, wtr, Xv, yv, label):
    params = dict(objective="binary", metric="auc", learning_rate=0.08,
                  num_leaves=31, min_data_in_leaf=62, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  n_estimators=800, random_state=42, verbose=-1, n_jobs=-1)
    neg = int((ytr == 0).sum()); pos = int((ytr == 1).sum())
    params["scale_pos_weight"] = neg / max(pos, 1)
    m = lgb.LGBMClassifier(**params)
    m.fit(Xtr, ytr, sample_weight=wtr, eval_set=[(Xv, yv)],
          eval_metric="auc", callbacks=[lgb.early_stopping(30, verbose=False)])
    p = m.predict_proba(Xv, num_iteration=m.best_iteration_)[:, 1]
    auc = roc_auc_score(yv, p)
    print(f"  [stage-1 {label}] train n={len(ytr):,} (P={pos:,}) | "
          f"val AUC={auc:.4f} trees={m.best_iteration_}")
    return m, auc


def naive_auc(X, y, method):
    if method == "prev_played":
        s = X["prev_played"]
    elif method == "roll3":
        s = (X["rolling_3_avg_minutes"] > 0).astype(float)
    elif method == "roll5":
        s = (X["rolling_5_avg_minutes"] > 0).astype(float)
    elif method == "roll3_rate":
        s = X["rolling_3_avg_minutes"] / 90.0
    else:
        return np.nan
    if s.nunique() <= 1 or (s == 1).all() or (s == 0).all():
        return np.nan
    return roc_auc_score(y, s)


# ---------------------------------------------------------------------------
# STEP 2: stage-2 ensembles (played rows only)
# ---------------------------------------------------------------------------
def minutes_lookup():
    tr = pd.read_csv(os.path.join(PROC, "training_data.csv"),
                     usecols=["element", "season", "round", "minutes"])
    return tr


# ---------------------------------------------------------------------------
# STEP 3: production-semantic full-pool features (ffill from played history)
# ---------------------------------------------------------------------------
def build_production_features_fullpool(labels, X, meta):
    """For every full-pool row, the same 39 features production would use:
    played rows take their own row; 0-min rows forward-fill rolling/opp/form
    from prior played GWs (std ffill within season), context cols override
    with the row's own pre-deadline facts."""
    played = X.reset_index(drop=True).copy()
    played["element"] = meta["element"].values
    played["season"] = meta["season"].values
    played["round"] = meta["round"].values
    played = played.drop_duplicates(["element", "season", "round"]).reset_index(drop=True)

    fp = labels[["element", "season", "round"]].merge(played, on=["element", "season", "round"], how="left")
    fp["season_order"] = fp["season"].map(fe.SEASON_ORDER)
    fp = fp.sort_values(["element", "season_order", "round"]).reset_index(drop=True)

    roll_cols = [c for c in X.columns
                 if not c.startswith("std_") and c not in
                 ("round", "opponent_team", "was_home", "value", "position")]
    std_cols = [c for c in X.columns if c.startswith("std_")]
    for col in roll_cols:
        fp[col] = fp.groupby("element")[col].ffill()
    for col in std_cols:
        fp[col] = fp.groupby(["element", "season"])[col].ffill()

    for col in ("round", "opponent_team", "was_home", "value", "position"):
        fp[col] = labels[col].values

    teams = load_teams()
    fp = fe._compute_opponent_features(fp, teams)
    return fp[X.columns].copy()


# ---------------------------------------------------------------------------
def main():
    os.makedirs(OUT_X, exist_ok=True)
    os.makedirs(OUT_M, exist_ok=True)

    print("=" * 80)
    print("STEP 0: full-pool feature matrices (stage-1 diluted + production-semantic)")
    print("=" * 80)
    fp_raw = load_full_pool()
    print(f"  Full pool (all rows, 0-min kept): {fp_raw.shape}")
    teams = load_teams()
    labels, X1 = build_stage1_matrix(fp_raw, teams)
    print(f"  Stage-1 matrix after GW1 drop: labels={labels.shape}, X1={X1.shape}")
    print(f"  Stage-1 features ({len(X1.columns)}):")
    for i, c in enumerate(X1.columns, 1):
        print(f"    {i:2d}. {c}")
    X1.to_csv(os.path.join(OUT_X, "two_stage_full_pool_stage1_features.csv"),
              index=False)
    labels.to_csv(os.path.join(OUT_X, "two_stage_full_pool_labels.csv"), index=False)

    # both matrices already sorted & aligned inside build_stage1_matrix
    assert len(labels) == len(X1)

    m0 = labels["season"].isin(TRAIN).values
    mv = labels["season"].isin(VAL).values
    mt = labels["season"].isin(TEST).values
    print(f"\n  Split: train={m0.sum():,} | val={mv.sum():,} | test={mt.sum():,}")
    print(f"  plays>0 rate   test: {labels['plays0'][mt].mean():.3f}")
    print(f"  plays>30 rate  test: {labels['plays30'][mt].mean():.3f}")

    # ---- production X_frame for stage-2 vs.
    X, y, meta, w = model.load_features(PROC)
    mins = minutes_lookup().groupby(["element", "season", "round"])["minutes"].first()
    meta["minutes"] = meta.apply(lambda r: mins.get((r["element"], r["season"], r["round"]), np.nan), axis=1)
    assert meta["minutes"].notna().all(), "minutes lookup failed"

    print("=" * 80)
    print("STEP 1: stage-1 classifiers (P(plays>0), P(plays>30)) — full pool")
    print("=" * 80)
    w1 = np.where(
        labels.groupby(["element", "season"])["round"].transform("count") < 7, 0.3, 1.0)
    stage1 = {}
    for tgt, nm in [("plays0", "plays0"), ("plays30", "plays30")]:
        m_clf, auc = train_classifier(X1[m0], labels[tgt][m0], w1[m0],
                                      X1[mv], labels[tgt][mv], nm)
        stage1[nm] = m_clf
        m_clf.booster_.save_model(os.path.join(OUT_M, f"stage1_{nm}.txt"))
        for method in ["prev_played", "roll3", "roll5", "roll3_rate"]:
            print(f"    baseline {method:>12s} AUC(val)={naive_auc(X1[mv], labels[tgt][mv], method):.4f}")
    # test AUC + calibration (brier)
    from sklearn.metrics import brier_score_loss
    for nm in ("plays0", "plays30"):
        m_clf = stage1[nm]
        p_test = m_clf.predict_proba(X1[mt], num_iteration=m_clf.best_iteration_)[:, 1]
        print(f"  [stage-1 {nm}] test AUC={roc_auc_score(labels[nm][mt], p_test):.4f} "
              f"Brier={brier_score_loss(labels[nm][mt], p_test):.4f}")
        for method in ["prev_played", "roll3", "roll5", "roll3_rate"]:
            b = naive_auc(X1[mt], labels[nm][mt], method)
            print(f"    baseline {method:>12s} AUC(test)={b:.4f}")

    print("=" * 80)
    print("STEP 2: stage-2 ensembles (points | played)")
    print("=" * 80)
    # variant A: all played rows (production-identical)
    tm = meta["season"].isin(TRAIN).values
    vm = meta["season"].isin(VAL).values
    tsm = meta["season"].isin(TEST).values
    ridge_A = model.train_ridge(X[tm], y[tm], w[tm], X[vm], y[vm], meta.loc[vm, "round"])
    lgbm_A = model.train_lightgbm(X[tm], y[tm], w[tm], X[vm], y[vm], meta.loc[vm, "round"])
    joblib.dump(ridge_A, os.path.join(OUT_M, "stage2a_ridge.joblib"))
    lgbm_A.booster_.save_model(os.path.join(OUT_M, "stage2a_lgbm.txt"))

    # variant B: played > 30 min
    m30 = meta["minutes"] > 30
    ridge_B = model.train_ridge(X[tm & m30], y[tm & m30], w[tm & m30],
                                X[vm & m30], y[vm & m30], meta.loc[vm & m30, "round"])
    lgbm_B = model.train_lightgbm(X[tm & m30], y[tm & m30], w[tm & m30],
                                  X[vm & m30], y[vm & m30], meta.loc[vm & m30, "round"])
    joblib.dump(ridge_B, os.path.join(OUT_M, "stage2b_ridge.joblib"))
    lgbm_B.booster_.save_model(os.path.join(OUT_M, "stage2b_lgbm.txt"))

    # sanity: variant A on the played test set == production numbers?
    pred_A2 = (ridge_A.predict(X[tsm]) + lgbm_A.predict(X[tsm])) / 2.0
    mae_A2 = mean_absolute_error(y[tsm].values, pred_A2)
    print(f"\n  [sanity] ensemble A on played test: MAE={mae_A2:.4f} "
          f"(PROD_REF {PROD_REF['mae']})")

    print("=" * 80)
    print("STEP 3: full-pool scores (production-semantic features)")
    print("=" * 80)
    F_prod = build_production_features_fullpool(labels, X, meta)
    F_prod.to_csv(os.path.join(OUT_X, "two_stage_full_pool_prod_features.csv"), index=False)
    print(f"  Production-semantic full-pool features: {F_prod.shape}")

    p0 = stage1["plays0"].predict_proba(X1[mt], num_iteration=stage1["plays0"].best_iteration_)[:, 1]
    p30 = stage1["plays30"].predict_proba(X1[mt], num_iteration=stage1["plays30"].best_iteration_)[:, 1]
    eA = (ridge_A.predict(F_prod[mt]) + lgbm_A.predict(F_prod[mt])) / 2.0
    eB = (ridge_B.predict(F_prod[mt]) + lgbm_B.predict(F_prod[mt])) / 2.0
    prod_full = eA.copy()
    t0 = p0 * eA
    t30 = p30 * eB

    yf = labels["total_points"][mt].values
    rf = labels["round"][mt].values
    posf = labels["position"][mt].values.astype(float)
    minf = labels["minutes"][mt].values

    print("\n  FULL POOL 2025-26 (played + 0-min rows, GW1 dropped)")
    print(f"  n = {len(yf):,} | 0-min rows = {(minf == 0).sum():,} | "
          f"cameo 1-45' = {((minf > 0) & (minf <= 45)).sum():,} | starter >45' = {(minf > 45).sum():,}")
    for name, pred in [("production (ensA) ", prod_full), ("two-stage T0      ", t0),
                       ("two-stage T30     ", t30)]:
        mae = mean_absolute_error(yf, pred)
        rmse = np.sqrt(mean_squared_error(yf, pred))
        rho = per_gw_metrics(yf, pred, rf)[0]
        zero_mae = mean_absolute_error(yf[minf == 0], pred[minf == 0])
        cameo_mae = mean_absolute_error(yf[(minf > 0) & (minf <= 45)], pred[(minf > 0) & (minf <= 45)])
        starter_mae = mean_absolute_error(yf[minf > 45], pred[minf > 45])
        print(f"    {name} MAE={mae:.4f} RMSE={rmse:.4f} rhoGW={rho:.4f} | "
              f"0-min MAE={zero_mae:.4f} cameo MAE={cameo_mae:.4f} starter MAE={starter_mae:.4f}")

    # ---- decisive: played pool (README-comparable) + cameo/starter breakdown ----
    print("\n  PLAYED POOL 2025-26 (README-comparable)")
    pm = minf > 0
    print(f"  n = {pm.sum():,} | cameo 1-45' = {(minf[pm] <= 45).sum():,} | "
          f"starter >45' = {(minf[pm] > 45).sum():,}")
    rows = []
    for name, pred in [("production (ensA) ", prod_full), ("two-stage T0      ", t0),
                       ("two-stage T30     ", t30)]:
        mae = mean_absolute_error(yf[pm], pred[pm])
        rmse = np.sqrt(mean_squared_error(yf[pm], pred[pm]))
        rho = per_gw_metrics(yf[pm], pred[pm], rf[pm])[0]
        pos = {}
        for pcode, pname, k in POSITIONS:
            mask = (posf[pm] == pcode)
            pos[pname] = per_gw_metrics(yf[pm][mask], pred[pm][mask], rf[pm][mask], k)[1]
        cameo = mean_absolute_error(yf[pm][minf[pm] <= 45], pred[pm][minf[pm] <= 45])
        starter = mean_absolute_error(yf[pm][minf[pm] > 45], pred[pm][minf[pm] > 45])
        rows.append(dict(name=name, mae=mae, rmse=rmse, rho=rho, **pos,
                         cameo_mae=cameo, starter_mae=starter))
    print(f"\n  {'Model':<22}{'MAE':>8}{'RMSE':>8}{'rhoGW':>8}{'P@GK':>8}{'P@DEF':>8}"
          f"{'P@MID':>8}{'P@FWD':>8}{'cameo':>8}{'start':>8}")
    for r in rows:
        print(f"  {r['name']:<22}{r['mae']:>8.4f}{r['rmse']:>8.4f}{r['rho']:>8.4f}"
              f"{r['gk']:>8.4f}{r['def_']:>8.4f}{r['mid']:>8.4f}{r['fwd']:>8.4f}"
              f"{r['cameo_mae']:>8.4f}{r['starter_mae']:>8.4f}")
    print("\n  PROD_REF (played pool): MAE 2.0322  RMSE 2.8583  rhoGW 0.3227  "
          "P@K 0.3405/0.1784/0.2189/0.2703")

    res = pd.DataFrame(rows)

    # ---- adoption verdict ----
    prod_row = res[res["name"].str.contains("production")].iloc[0]
    t0_row = res[res["name"].str.contains("T0")].iloc[0]
    t30_row = res[res["name"].str.contains("T30")].iloc[0]
    best = t0_row if t0_row["mae"] <= t30_row["mae"] else t30_row
    best_arr = t0 if best.name == t0_row.name else t30
    d = {k: best[k] - prod_row[k] for k in ("gk", "def_", "mid", "fwd")}
    wins = sum(1 for k in ("gk", "def_", "mid", "fwd") if d[k] >= 0.01)
    losses = sum(1 for k in ("gk", "def_", "mid", "fwd") if d[k] <= -0.01)
    cameo_ok = best["cameo_mae"] < prod_row["cameo_mae"]
    fp_mae_prod = mean_absolute_error(yf, prod_full)
    fp_mae_best = mean_absolute_error(yf, best_arr)
    fp_ok = fp_mae_best < fp_mae_prod
    adopted = (wins >= 3 and losses == 0 and cameo_ok)
    print("\n" + "=" * 80)
    print("ADOPTION CHECK (best variant T0 vs T30)")
    print("=" * 80)
    print(f"  best variant         : {best['name']}")
    print(f"  position deltas      : { {k: round(v, 4) for k, v in d.items()} }")
    print(f"  clear wins (d>=0.01) : {wins}/4 | clear losses (d<=-0.01): {losses}/4")
    print(f"  cameo MAE       {prod_row['cameo_mae']:.4f} -> {best['cameo_mae']:.4f} "
          f"({'improved' if cameo_ok else 'NOT improved'})")
    print(f"  full-pool MAE   {fp_mae_prod:.4f} -> {fp_mae_best:.4f} "
          f"({'improved' if fp_ok else 'NOT improved'})")
    print(f"  verdict: {'ADOPTED' if adopted else 'NOT ADOPTED (report-only)'}")

    out = pd.DataFrame({
        "element": labels["element"][mt].values, "season": labels["season"][mt].values,
        "round": rf, "minutes": minf, "position": posf,
        "y": yf, "prod_full": prod_full, "p0": p0, "p30": p30,
        "eA": eA, "eB": eB, "t0": t0, "t30": t30,
        "cameo": ((minf > 0) & (minf <= 45)).astype(int),
        "starter": (minf > 45).astype(int),
    })
    out.to_csv(os.path.join(OUT_X, "two_stage_test_predictions.csv"), index=False)
    res.to_csv(os.path.join(OUT_X, "two_stage_results.csv"), index=False)
    meta_save = {
        "note": "S1 two-stage: stage1 P(plays) on full pool (diluted features + "
                "starts), stage2 E(points|played) on played subsets (A: min>0 = "
                "production; B: min>30), combine p*E. Report-only experiment.",
        "train": TRAIN, "val": VAL, "test": TEST,
        "n_full_pool_test": int(mt.sum()), "n_played_test": int(pm.sum()),
        "n_cameo_test": int((minf[pm] <= 45).sum()),
        "stage1_features": list(X1.columns),
        "stage2_features": list(X.columns),
        "lgbm_A_trees": int(getattr(lgbm_A, "best_iteration_", -1)),
        "lgbm_B_trees": int(getattr(lgbm_B, "best_iteration_", -1)),
        "results_played": rows,
        "prod_ref": PROD_REF,
    }
    with open(os.path.join(OUT_M, "two_stage_meta.json"), "w") as f:
        json.dump(meta_save, f, indent=2, default=str)
    print(f"\nSaved: {OUT_X}/two_stage_*.csv ; {OUT_M}/stage* models + two_stage_meta.json")


if __name__ == "__main__":
    main()