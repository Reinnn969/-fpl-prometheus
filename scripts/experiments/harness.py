"""Shared evaluation harness for the accuracy-research experiments.

One definition of the metric, used by every experiment, so a variant cannot
"win" by being measured differently from the baseline.

Primary metric is the project's own: mean of per-gameweek Spearman rho over
the test season 2025-26, computed on PLAYED rows (minutes > 0). That is what
`utils.evaluate_model(..., rounds=...)` reports and what the 0.3227 baseline
refers to. MAE / RMSE are secondary — a model can lower MAE by shrinking
predictions toward the mean and lose ranking power, which is the wrong
trade for squad selection.

Ranking is the product: you pick 11 players and a captain each week. A model
that orders players correctly but is 0.3 points off on the level is far more
useful than one that nails the level and scrambles the order.
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(PROJECT, "src")
PROC = os.path.join(PROJECT, "data", "processed")
MODELS = os.path.join(PROJECT, "models")
OUT = os.path.join(PROJECT, "data", "experimental")
sys.path.insert(0, SRC)

TRAIN_SEASONS = ["2021-22", "2022-23", "2023-24"]
VAL_SEASONS = ["2024-25"]
TEST_SEASONS = ["2025-26"]

# What production scores on the test season, for reference in every report.
BASELINE_RHO = 0.3227
BASELINE_MAE = 2.0322
BASELINE_RMSE = 2.8583


def load_all():
    """Load the production feature matrix plus a minutes column.

    `metadata.csv` carries element/season/round only. The played/benched label
    lives in `training_data.csv`, which was built by dropping 0-minute rows —
    so every row in X_features is a played row and `minutes` there is > 0.
    That is precisely why production never sees a benched player during
    training while it must score one at serve time.
    """
    X = pd.read_csv(os.path.join(PROC, "X_features.csv"))
    y = pd.read_csv(os.path.join(PROC, "y_target.csv")).squeeze("columns")
    meta = pd.read_csv(os.path.join(PROC, "metadata.csv"))
    w = pd.read_csv(os.path.join(PROC, "sample_weights.csv")).squeeze("columns")

    tr = pd.read_csv(os.path.join(PROC, "training_data.csv"),
                     usecols=["element", "season", "round", "minutes"])
    tr = tr.drop_duplicates(["element", "season", "round"])
    key = list(zip(meta["element"], meta["season"], meta["round"]))
    lookup = {(a, b, c): m for a, b, c, m in
              zip(tr["element"], tr["season"], tr["round"], tr["minutes"])}
    meta["minutes"] = [lookup.get(k, np.nan) for k in key]
    if meta["minutes"].isna().any():
        raise RuntimeError("minutes lookup failed for "
                           f"{int(meta['minutes'].isna().sum())} rows")
    return X, y, meta, w


def split(meta):
    return (meta["season"].isin(TRAIN_SEASONS).values,
            meta["season"].isin(VAL_SEASONS).values,
            meta["season"].isin(TEST_SEASONS).values)


def per_gw_spearman(y_true, y_pred, rounds):
    """Mean per-gameweek Spearman — the project's headline ranking metric."""
    d = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_pred),
                      "r": np.asarray(rounds)})
    out = []
    for _, g in d.groupby("r"):
        if len(g) < 3:
            continue
        rho, _ = spearmanr(g["y"], g["p"])
        if not np.isnan(rho):
            out.append(rho)
    return float(np.mean(out)) if out else float("nan")


def score(y_true, y_pred, rounds, name="model"):
    """Full metric bundle. `rho` is the adoption metric."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "name": name,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "rho": per_gw_spearman(y_true, y_pred, rounds),
        "std_pred": float(np.std(y_pred)),
        "std_true": float(np.std(y_true)),
        "n": int(len(y_true)),
    }


def report(rows, baseline_rho=BASELINE_RHO, gate=0.01):
    """Print a table and say which variant clears the adoption gate."""
    df = pd.DataFrame(rows)
    df["d_rho"] = df["rho"] - baseline_rho
    print(f"\n  {'variant':<34}{'MAE':>8}{'RMSE':>8}{'rhoGW':>8}"
          f"{'d_rho':>9}{'std_p':>8}")
    for r in df.itertuples():
        print(f"  {r.name:<34}{r.mae:>8.4f}{r.rmse:>8.4f}{r.rho:>8.4f}"
              f"{r.d_rho:>+9.4f}{r.std_pred:>8.3f}")
    winners = df[df["d_rho"] >= gate]
    if len(winners):
        best = winners.sort_values("d_rho", ascending=False).iloc[0]
        print(f"\n  ADOPTION GATE (+{gate:.2f} rho): PASS -> {best['name']} "
              f"(+{best['d_rho']:.4f})")
    else:
        best = df.sort_values("d_rho", ascending=False).iloc[0]
        print(f"\n  ADOPTION GATE (+{gate:.2f} rho): FAIL -> best was "
              f"{best['name']} at {best['d_rho']:+.4f}")
    return df
