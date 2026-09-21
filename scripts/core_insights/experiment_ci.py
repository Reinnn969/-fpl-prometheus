"""
experiment_ci.py — ISOLATED experimental model from the olbauday/FPL-Core-Insights
repo (data/{2024-2025,2025-2026}). Report-only experiment; production files
(src/, models/, data/processed/) are NEVER touched.

Row sources (user-approved option A = hybrid):
  - 2024-25 (TRAIN): repo playermatchstats (per-match) supplies rolling
    minutes/goals/assists/xG/xA; FPL scoring fields (total_points, bps,
    ict_index, clean_sheets, goals_conceded, value, position, context) come
    from vaastav 2024-25 merged_gw READ-ONLY (repo has no per-GW FPL points
    for 2024-25).
  - 2025-26 (TEST): repo By Gameweek player_gameweek_stats.csv (per-GW,
    verified identical to vaastav 2025-26). Context/position/value from
    vaastav 2025-26 (identical semantics).
  - Fixture-strength feature: `opp_elo` (opponent team Elo that GW) built from
    repo matches/fixtures — REPLACES production opp_attack/defence_strength.

Anti-leakage = production methodology (feature_engine helpers): raw same-GW
performance cols dropped, rolling/std computed with shift(1), played-only
(minutes > 0) rows, GW1 dropped, GW-local rolling (per-season processing
avoids cross-era element-id collisions).

Split: train 2024-25 GW2-30 | grid-val 2024-25 GW31-38 | test 2025-26 (whole,
untouched). Ridge + LightGBM via production model.train_ridge/train_lightgbm.

Outputs (WRITE-ONLY here, never production):
  data/experimental/                 -> ci_features.csv, ci_results.csv, ci_test_predictions.csv
  models_experimental/               -> ci_ridge_model.joblib, ci_lgbm.txt, ci_meta.json
"""
import os
import sys
import json
import glob

import numpy as np
import pandas as pd
import joblib
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error

PROJECT = "/root/fpl-predictor"
SYS_SRC = os.path.join(PROJECT, "src")
CI_REPO = "/tmp/opencode/FPL-Core-Insights/data"
OUT_X = os.path.join(PROJECT, "data", "experimental")
OUT_M = os.path.join(PROJECT, "models_experimental")
RAW = os.path.join(PROJECT, "data", "raw")

sys.path.insert(0, SYS_SRC)
import model
import feature_engine as fe  # noqa: E402

POSITIONS = [(1, "gk", 5), (2, "def", 10), (3, "mid", 10), (4, "fwd", 5)]

# Production reference numbers on the SAME test 2025-26 (from reexperiment A run).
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
    return (np.mean(rhos) if rhos else float("nan")), (np.mean(precs) if precs else float("nan"))


# ---------------------------------------------------------------------------
# 2024-25 repo playermatchstats -> per (player, GW) aggregates
# ---------------------------------------------------------------------------
def load_playermatchstats_2425():
    frames = []
    for f in sorted(glob.glob(os.path.join(CI_REPO, "2024-2025", "playermatchstats", "GW*", "playermatchstats.csv"))):
        gw = int(os.path.basename(os.path.dirname(f))[2:])
        d = pd.read_csv(f, usecols=["player_id", "minutes_played", "goals",
                                    "assists", "xg", "xa"])
        d["gameweek"] = gw
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    agg = d.groupby(["player_id", "gameweek"], as_index=False).agg(
        m_rep=("minutes_played", "sum"), g_rep=("goals", "sum"),
        a_rep=("assists", "sum"), xg_rep=("xg", "sum"), xa_rep=("xa", "sum"))
    return agg


# ---------------------------------------------------------------------------
# Opponent Elo (repo fixture strength), per (round, opponent_team_id)
# ---------------------------------------------------------------------------
def build_elo_lookup_2425():
    matches = pd.read_csv(os.path.join(CI_REPO, "2024-2025", "matches", "matches.csv"),
                          usecols=["gameweek", "home_team", "away_team",
                                   "home_team_elo", "away_team_elo"])
    matches = matches.dropna(subset=["gameweek", "home_team", "away_team",
                                     "home_team_elo", "away_team_elo"])
    rows = []
    for _, m in matches.iterrows():
        r = int(m["gameweek"])
        rows.append((r, int(m["home_team"]), m["home_team_elo"]))
        rows.append((r, int(m["away_team"]), m["away_team_elo"]))
    lut = pd.DataFrame(rows, columns=["round", "team_code", "elo"])
    lut = lut.dropna().drop_duplicates(["round", "team_code"])
    return {(int(r), int(c)): float(e) for r, c, e in lut.itertuples(index=False)}


def build_elo_lookup_2526():
    rows = []
    for f in sorted(glob.glob(os.path.join(CI_REPO, "2025-2026", "By Gameweek", "GW*", "fixtures.csv"))):
        gw = int(os.path.basename(os.path.dirname(f))[2:])
        d = pd.read_csv(f, usecols=["home_team", "away_team", "home_team_elo", "away_team_elo"])
        for _, m in d.iterrows():
            if pd.isna(m["home_team"]) or pd.isna(m["away_team"]) or \
               pd.isna(m["home_team_elo"]) or pd.isna(m["away_team_elo"]):
                continue
            rows.append((gw, int(m["home_team"]), m["home_team_elo"]))
            rows.append((gw, int(m["away_team"]), m["away_team_elo"]))
    lut = pd.DataFrame(rows, columns=["round", "team_id", "elo"])
    lut = lut.dropna().drop_duplicates(["round", "team_id"])
    return {(int(r), int(t)): float(e) for r, t, e in lut.itertuples(index=False)}


def opp_id_to_code(merged_path, teams_path, label):
    teams = pd.read_csv(teams_path, usecols=["name", "code"])
    teams["name"] = teams["name"].str.strip().str.lower()
    teams["code"] = teams["code"].astype(int)
    name2code = dict(zip(teams["name"], teams["code"]))
    va = pd.read_csv(merged_path, usecols=["opponent_team", "team"])
    va = va.dropna(subset=["opponent_team", "team"])
    dom = va.groupby("opponent_team")["team"].agg(
        lambda s: s.mode().iloc[0] if len(s.mode()) else None)
    id2code, missing = {}, []
    for oid, nm in dom.items():
        c = name2code.get(str(nm).strip().lower())
        if c is None:
            missing.append((int(oid), nm))
        else:
            id2code[int(oid)] = c
    print(f"  {label}: opp_id->code = {len(id2code)} teams mapped"
          + (f"; MISSING {missing}" if missing else " (all mapped)"))
    return id2code


# ---------------------------------------------------------------------------
# Build raw per-season frames (production raw schema)
# ---------------------------------------------------------------------------
def build_season_2425():
    va = pd.read_csv(os.path.join(RAW, "2024-25", "merged_gw.csv"), usecols=[
        "element", "round", "position", "was_home", "opponent_team", "value",
        "total_points", "minutes", "bps", "ict_index", "clean_sheets",
        "goals_conceded", "goals_scored", "assists", "expected_goals", "expected_assists"])
    rep = load_playermatchstats_2425()
    base = va.merge(rep, how="left", left_on=["element", "round"],
                    right_on=["player_id", "gameweek"])
    played = base["minutes"] > 0
    cov = base.loc[played, "m_rep"].notna().mean()
    print(f"  2024-25 vaastav rows={len(base):,} (played={int(played.sum()):,}) "
          f"| repo matchstats coverage (played) = {100*cov:.2f}%")
    # repo-derived stats (fallback to vaastav where repo missing)
    base["goals_scored"] = base["g_rep"].fillna(base["goals_scored"])
    base["assists"] = base["a_rep"].fillna(base["assists"])
    base["expected_goals"] = base["xg_rep"].fillna(base["expected_goals"])
    base["expected_assists"] = base["xa_rep"].fillna(base["expected_assists"])
    base["minutes"] = base["minutes"].astype(float)
    elolu = build_elo_lookup_2425()
    id2code = opp_id_to_code(os.path.join(RAW, "2024-25", "merged_gw.csv"),
                             os.path.join(CI_REPO, "2024-2025", "teams", "teams.csv"),
                             "2024-25")
    base["opp_elo"] = base.apply(
        lambda r: elolu.get((int(r["round"]), id2code.get(int(r["opponent_team"]))), np.nan)
        if pd.notna(r["opponent_team"]) else np.nan, axis=1)
    cov_elo = base.loc[played, "opp_elo"].notna().mean()
    print(f"  2024-25 opp_elo coverage (played) = {100*cov_elo:.2f}%")
    keep = ["element", "round", "position", "was_home", "opponent_team", "value",
            "total_points", "minutes", "goals_scored", "assists",
            "expected_goals", "expected_assists", "bps", "ict_index",
            "clean_sheets", "goals_conceded", "opp_elo"]
    return base[keep]


def build_season_2526():
    frames = []
    for f in sorted(glob.glob(os.path.join(CI_REPO, "2025-2026", "By Gameweek", "GW*", "player_gameweek_stats.csv"))):
        gw = int(os.path.basename(os.path.dirname(f))[2:])
        d = pd.read_csv(f, usecols=["id", "gw", "total_points", "minutes",
                                    "goals_scored", "assists", "expected_goals",
                                    "expected_assists", "bps", "ict_index",
                                    "clean_sheets", "goals_conceded"])
        d = d[d["minutes"] > 0].copy()
        d["gameweek"] = gw
        frames.append(d)
    rep = pd.concat(frames, ignore_index=True)
    # context: position/was_home/opponent_team/value from vaastav 2025-26 (identical semantics)
    va = pd.read_csv(os.path.join(RAW, "2025-26", "merged_gw.csv"), usecols=[
        "element", "round", "position", "was_home", "opponent_team", "value"])
    m = rep.merge(va, how="left", left_on=["id", "gameweek"], right_on=["element", "round"])
    got = m["position"].notna().mean()
    print(f"  2025-26 repo rows={len(rep):,} (played) | vaastav context matched = {100*got:.2f}%")
    m = m.drop(columns=["element", "round"])  # duplicate merge-key cols; keep repo id/gameweek
    elolu = build_elo_lookup_2526()
    id2code = opp_id_to_code(os.path.join(RAW, "2025-26", "merged_gw.csv"),
                             os.path.join(CI_REPO, "2025-2026", "By Gameweek", "GW1", "teams.csv"),
                             "2025-26")
    m["opp_elo"] = m.apply(
        lambda r: elolu.get((int(r["gameweek"]), id2code.get(int(r["opponent_team"]))), np.nan)
        if pd.notna(r["opponent_team"]) else np.nan, axis=1)
    cov_elo = m["opp_elo"].notna().mean()
    print(f"  2025-26 opp_elo coverage = {100*cov_elo:.2f}%")
    m = m.rename(columns={"id": "element", "gameweek": "round"})
    keep = ["element", "round", "position", "was_home", "opponent_team", "value",
            "total_points", "minutes", "goals_scored", "assists",
            "expected_goals", "expected_assists", "bps", "ict_index",
            "clean_sheets", "goals_conceded", "opp_elo"]
    return m[keep]


# ---------------------------------------------------------------------------
# Per-season feature processing via production helpers (GW-local), then combine
# ---------------------------------------------------------------------------
def process_season(df, season):
    print(f"\n  processing season {season} ({len(df):,} raw rows)...")
    df = df.copy()
    df["season"] = season
    df = df[df["minutes"] > 0].copy()      # played-only, same policy as production
    df = fe._clean_raw(df)
    df = fe._compute_rolling_features(df)
    df = fe._compute_std_features(df)
    df = fe._compute_form_feature(df)
    df = fe._compute_player_season_weight(df)
    df = df[df["round"] != 1].copy()       # GW1 (no prior GW) dropped like production
    df = fe._drop_raw_columns(df)
    df = fe._encode_position(df)
    df = df.drop(columns=["season_order"], errors="ignore")
    y = df["total_points"].copy()
    meta = df[["element", "season", "round"]].copy()
    w = df["sample_weight"].copy()
    feat = [c for c in df.columns if c not in
            ["total_points", "element", "season", "season_order", "sample_weight"]]
    print(f"    after processing: {len(df):,} rows, {len(feat)} features")
    return df[feat], y, meta, w


def main():
    os.makedirs(OUT_X, exist_ok=True)
    os.makedirs(OUT_M, exist_ok=True)

    print("=" * 80)
    print("STEP 1: Build raw per-season frames (CI sources + read-only vaastav)")
    print("=" * 80)
    s24, s26 = build_season_2425(), build_season_2526()

    print("\n" + "=" * 80)
    print("STEP 2: Feature engineering (production helpers, GW-local)")
    print("=" * 80)
    X24, y24, meta24, w24 = process_season(s24, "2024-25")
    X26, y26, meta26, w26 = process_season(s26, "2025-26")

    # align columns
    cols24 = set(X24.columns)
    cols26 = set(X26.columns)
    assert cols24 == cols26, f"column mismatch:\n missing26={cols24-cols26}\n missing24={cols26-cols24}"
    X_all = pd.concat([X24, X26], ignore_index=True)
    y_all = pd.concat([y24, y26], ignore_index=True)
    meta_all = pd.concat([meta24, meta26], ignore_index=True)
    w_all = pd.concat([w24, w26], ignore_index=True)
    print(f"\n  Combined X_all: {X_all.shape} | features: {list(X_all.columns)}")
    print("  NaN columns in combined X:", {c: int(X_all[c].isna().sum()) for c in X_all.columns if X_all[c].isna().any()})

    # persistence for reference
    X_all.to_csv(os.path.join(OUT_X, "ci_features.csv"), index=False)
    pd.DataFrame({"element": meta_all["element"], "season": meta_all["season"],
                  "round": meta_all["round"], "y": y_all.values,
                  "w": w_all.values}).to_csv(
        os.path.join(OUT_X, "ci_meta.csv"), index=False)

    # temporal split: train 2024-25 GW<=30, val 2024-25 GW>30, test 2025-26 whole
    is24 = meta_all["season"] == "2024-25"
    r24 = meta_all["round"]
    tr = is24 & (r24 <= 30)
    v = is24 & (r24 > 30)
    te = meta_all["season"] == "2025-26"
    print(f"\n  Split: train={tr.sum():,} (2024-25 GW2-30) | val={v.sum():,} (GW31-38) | "
          f"test={te.sum():,} (2025-26 whole)")

    print("\n" + "=" * 80)
    print("STEP 3: Train Ridge + LightGBM (production architecture)")
    print("=" * 80)
    Xtr, ytr, wtr = X_all[tr], y_all[tr], w_all[tr]
    Xv, yv, rv = X_all[v], y_all[v], meta_all.loc[v, "round"]
    Xte, yte, rte = X_all[te], y_all[te], meta_all.loc[te, "round"]

    ridge = model.train_ridge(Xtr, ytr, wtr, Xv, yv, rv)
    lgbm = model.train_lightgbm(Xtr, ytr, wtr, Xv, yv, rv)
    pred = (ridge.predict(Xte) + lgbm.predict(Xte)) / 2.0

    print("\n" + "=" * 80)
    print("STEP 4: Strict test-set evaluation 2025-26 vs production")
    print("=" * 80)
    mae = mean_absolute_error(yte.values, pred)
    rmse = np.sqrt(mean_squared_error(yte.values, pred))
    rho, _ = per_gw_metrics(yte.values, pred, rte)
    pos = {}
    for pcode, name, k in POSITIONS:
        pm = Xte["position"] == float(pcode)
        pos[name] = per_gw_metrics(yte[pm].values, pred[pm.values], rte[pm], k)[1]

    print(f"\n  {'Metric':<16}{'Produksi':>12}{'CI-Eksperimental':>18}{'Selisih':>10}")
    print("  " + "-" * 56)
    rows = [
        ("MAE", PROD_REF["mae"], mae),
        ("RMSE", PROD_REF["rmse"], rmse),
        ("Spearman/GW", PROD_REF["rho"], rho),
        ("P@K/GK", PROD_REF["gk"], pos["gk"]),
        ("P@K/DEF", PROD_REF["def_"], pos["def"]),
        ("P@K/MID", PROD_REF["mid"], pos["mid"]),
        ("P@K/FWD", PROD_REF["fwd"], pos["fwd"]),
    ]
    for name, pr, ci in rows:
        print(f"  {name:<16}{pr:>12.4f}{ci:>18.4f}{ci - pr:>+10.4f}")

    best_params = None
    for k in ["num_leaves", "min_data_in_leaf", "learning_rate"]:
        best_params = lgbm.get_params()[k] if best_params is None else best_params
    meta_save = {
        "note": "CI experiment from olbauday/FPL-Core-Insights: hybrid (repo stats "
                "for train xG/xA/goals/assists + vaastav read-only FPL scoring fields; "
                "test 2025-26 identical across sources)",
        "train": "2024-25 GW2-30", "val": "2024-25 GW31-38", "test": "2025-26 whole",
        "n_train": int(tr.sum()), "n_val": int(v.sum()), "n_test": int(te.sum()),
        "lgbm_trees": int(getattr(lgbm, "best_iteration_", -1)),
        "lgbm_best_params": {k: lgbm.get_params()[k] for k in
                              ["num_leaves", "min_data_in_leaf", "learning_rate"]},
        "features": list(X_all.columns),
        "results": {"mae": mae, "rmse": rmse, "rho": rho,
                    "gk": pos["gk"], "def": pos["def"], "mid": pos["mid"], "fwd": pos["fwd"]},
    }
    with open(os.path.join(OUT_M, "ci_meta.json"), "w") as f:
        json.dump(meta_save, f, indent=2, default=str)

    joblib.dump(ridge, os.path.join(OUT_M, "ci_ridge_model.joblib"))
    lgbm.booster_.save_model(os.path.join(OUT_M, "ci_lgbm.txt"))

    pd.DataFrame({"element": Xte.index, "season": meta_all.loc[te, "season"],
                  "round": rte.values, "y": yte.values, "pred": pred}).to_csv(
        os.path.join(OUT_X, "ci_test_predictions.csv"), index=False)
    pd.DataFrame([dict(metric=n, produksi=p, ci=c, delta=c - p) for n, p, c in rows]).to_csv(
        os.path.join(OUT_X, "ci_results.csv"), index=False)

    print(f"\nSaved: {OUT_X}/ci_features.csv, ci_results.csv, ci_test_predictions.csv; "
          f"{OUT_M}/ci_ridge_model.joblib, ci_lgbm.txt, ci_meta.json")


if __name__ == "__main__":
    main()