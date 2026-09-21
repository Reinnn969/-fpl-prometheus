"""
experiment_cbit.py — CBIT experiment (user-specified variant):

NEW split (diverges from production ON PURPOSE):
    train = 2021-22, 2022-23, 2023-24, 2024-25 (rounds <= 30)
    val   = 2024-25 rounds 31..38   (INTERNAL time-based holdout, honest CV)
    test  = 2025-26                 (untouched, never used for any validation)

CBIT features (additive, source-consistent):
  For 2024-25 (now part of training) CBIT is joined from the repo's
  olbauday/FPL-Core-Insights `playermatchstats/GW*/playermatchstats.csv`
  (granular: clearances, blocks, interceptions, tackles, recoveries;
  repo player_id == vaastav element == FPL element id, verified).
  For 2025-26 (test) CBIT comes from vaastav merged_gw directly.
  For 2021-22..2023-24 CBIT is NaN and left NaN (LightGBM handles natively;
  Ridge gets equal-distance median imputation + a separate `cbit_available`
  0/1 flag so it can distinguish "true 0" from "data missing").

  Uniform defensive_contribution := cbi + tackles + recoveries for both
  seasons (all components exist in both sources; avoids the 2025-26-only
  official DC column definition).

Rolling: rolling 3/5-GW averages shifted by 1 GW, same rule as
feature_engine._compute_rolling_features (group by element, carries across
season boundaries; min_periods=1).

Adoption rule (same as ever): strict test-set eval, clear >= +0.02
precision@K win on a MAJORITY of positions (>=2/4), esp. DEF & MID.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
import model

PROJECT_ROOT = model._get_project_root()
PROCESSED = os.path.join(PROJECT_ROOT, "data", "processed")
REPO_2425 = "/tmp/opencode/FPL-Core-Insights/data/2024-2025"
CBIT_METRICS = ["cbi", "tackles", "recoveries", "defensive_contribution"]
POSITIONS = [(1, "gk", 5), (2, "def", 10), (3, "mid", 10), (4, "fwd", 5)]
SEASON_ORDER = {"2021-22": 1, "2022-23": 2, "2023-24": 3, "2024-25": 4, "2025-26": 5}


def load_repo_cbit_2425():
    """Granular CBIT for 2024-25 from repo playermatchstats (GW dir = round)."""
    import glob
    frames = []
    paths = sorted(glob.glob(os.path.join(REPO_2425, "playermatchstats", "GW*", "playermatchstats.csv")),
                   key=lambda p: int(p.split("GW")[1].split("/")[0]))
    for p in paths:
        gw = int(p.split("GW")[1].split("/")[0])
        d = pd.read_csv(p, usecols=["player_id", "clearances", "blocks",
                                    "interceptions", "tackles", "recoveries"])
        d["round"] = gw
        frames.append(d)
    r = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["player_id", "round"])
    r["cbi"] = r["clearances"] + r["blocks"] + r["interceptions"]
    r["defensive_contribution"] = r["cbi"] + r["tackles"] + r["recoveries"]
    return r[["player_id", "round", "cbi", "tackles", "recoveries", "defensive_contribution"]]


def load_vaastav_cbit_2526():
    m = pd.read_csv(os.path.join(PROJECT_ROOT, "data", "raw", "2025-26", "merged_gw.csv"),
                    usecols=["element", "GW", "clearances_blocks_interceptions",
                             "tackles", "recoveries"])
    m = m.rename(columns={"element": "player_id", "GW": "round",
                          "clearances_blocks_interceptions": "cbi"})
    m["defensive_contribution"] = m["cbi"] + m["tackles"] + m["recoveries"]
    return m[["player_id", "round", "cbi", "tackles", "recoveries", "defensive_contribution"]]


def build_cbit_features(meta):
    """Attach CBIT raw per (season, player, round) to a copy of meta."""
    raw_parts = []
    rp_2425 = load_repo_cbit_2425()
    rp_2425["season"] = "2024-25"
    raw_parts.append(rp_2425)
    rp_2526 = load_vaastav_cbit_2526()
    rp_2526["season"] = "2025-26"
    raw_parts.append(rp_2526)
    raw = pd.concat(raw_parts, ignore_index=True).drop_duplicates(
        subset=["season", "player_id", "round"])

    f = meta.copy().reset_index(drop=True)
    f["row_id"] = np.arange(len(f))
    f["season_order"] = f["season"].map(SEASON_ORDER)
    f["player_id"] = f["element"]
    f = f.merge(raw, on=["season", "player_id", "round"], how="left")
    return f


def prepare(df, meta):
    """df = meta + raw CBIT cols already merged; compute rollings aligned to meta order."""
    # sort chronologically like feature_engine
    df = df.sort_values(["element", "season_order", "round"]).reset_index(drop=True)
    grouped = df.groupby("element", sort=False)
    for m in CBIT_METRICS:
        for w in [3, 5]:
            col = f"rolling_{w}_avg_{m}"
            df[col] = grouped[m].transform(
                lambda x: x.rolling(w, min_periods=1).mean().shift(1))
    df["cbit_available"] = df["cbi"].notna().astype(float)
    df = df.sort_values("row_id").reset_index(drop=True)
    roll_cols = [f"rolling_{w}_avg_{m}" for m in CBIT_METRICS for w in [3, 5]] + ["cbit_available"]
    return df[roll_cols]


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


def train_and_eval(X, y, meta, weights, label):
    test_mask = meta["season"].isin(model.TEST_SEASONS)
    tr_mask = (meta["season"].isin(["2021-22", "2022-23", "2023-24"])) | (
        (meta["season"] == "2024-25") & (meta["round"] <= 30))
    v_mask = (meta["season"] == "2024-25") & (meta["round"] >= 31)

    Xtr, ytr, wtr = X[tr_mask], y[tr_mask], weights[tr_mask]
    Xv, yv, rv = X[v_mask], y[v_mask], meta.loc[v_mask, "round"]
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
        g = per_gw_metrics(yte[pm].values, y_pred[pm.values], rte[pm], k)[1]
        pos_results[name] = g
    return mae, rmse, rho, pos_results, ridge, lgbm


def main():
    X, y, meta, weights = model.load_features(PROCESSED)
    print(f"Base X: {X.shape} | rows align: {X.shape[0] == len(meta)}")

    merged = build_cbit_features(meta)
    cbit_df = prepare(merged, meta)  # kept in meta row order incl. flag

    Xc = X.copy()
    for c in cbit_df.columns:
        Xc[c] = cbit_df[c].values

    tr_mask = (meta["season"].isin(["2021-22", "2022-23", "2023-24"])) | (
        (meta["season"] == "2024-25") & (meta["round"] <= 30))
    cov = cbit_df.loc[tr_mask.values, "cbit_available"].mean()
    print(f"\n>>> NEW TRAINING SET CBIT coverage: {cov:.1%}  "
          f"(train rows {int(tr_mask.sum()):,})")
    print(f"    2025-26 rows with cbit_available=1: {(cbit_df.loc[(meta['season']=='2025-26').values, 'cbit_available']).mean():.0%}")

    mae_a, rmse_a, rho_a, pos_a, *_ = train_and_eval(X, y, meta, weights, "A: WITHOUT CBIT (39 cols)")
    mae_b, rmse_b, rho_b, pos_b, *_ = train_and_eval(Xc, y, meta, weights, "B: WITH CBIT (48 cols)")

    print("\n" + "=" * 100)
    print("TEST SET 2025-26 (strict, untouched) — WITHOUT vs WITH CBIT")
    print("=" * 100)
    print(f"  MAE:              {mae_a:.4f} (A)   {mae_b:.4f} (B)   delta {mae_b - mae_a:+.4f}")
    print(f"  RMSE:             {rmse_a:.4f} (A)   {rmse_b:.4f} (B)   delta {rmse_b - rmse_a:+.4f}")
    print(f"  Spearman/GW mean: {rho_a:.4f} (A)   {rho_b:.4f} (B)   delta {rho_b - rho_a:+.4f}")
    rows = []
    for name in ["gk", "def", "mid", "fwd"]:
        rows.append({"position": name, "pa": pos_a[name], "pb": pos_b[name],
                     "delta": pos_b[name] - pos_a[name]})
        print(f"  P@K/{name:<4}: {pos_a[name]:.4f} (A)   {pos_b[name]:.4f} (B)   delta {pos_b[name]-pos_a[name]:+.4f}")

    wins = sum(1 for r in rows if r["delta"] >= 0.02)
    regression = (mae_b - mae_a) > 0.10 or (rmse_b - rmse_a) > 0.15
    print("\nDECISION")
    for r in rows:
        print(f"  {r['position'].upper():<4} delta={r['delta']:+.4f} -> "
              f"{'CLEAR WIN' if r['delta'] >= 0.02 else ('marginal' if r['delta'] > 0 else 'lose')}")
    print(f"  clear wins {wins}/4 | regression {regression}")
    print("  VERDICT: " + ("ADOPT CBIT features."

                            if (wins >= 2 and not regression) else
                            "DO NOT ADOPT. Document as third experiment."))


if __name__ == "__main__":
    main()