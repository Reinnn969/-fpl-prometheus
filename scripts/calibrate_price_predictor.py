#!/usr/bin/env python3
"""calibrate_price_predictor.py — re-fit the price slopes in price_predictor.py.

Reads merged_gw.csv for the seasons below and fits, through the origin, the
expected next-gameweek price change against net transfers relative to
ownership:

    r        = (transfers_in - transfers_out) / selected
    E[dprice | r > 0] = SLOPE_RISE * r
    E[dprice | r < 0] = SLOPE_FALL * r

`dprice` is in FPL's native tenths, taken as the SAME player's next-round
`value` minus this round's, so a player's last row in a season contributes
nothing. Rows with fewer than MIN_SELECTED owners are dropped: one transfer
moves the ratio too far to be informative.

Run from the repo root:
    python3 scripts/calibrate_price_predictor.py

Prints the fitted slopes, the row count, and the 2025-26 holdout so the
constants in src/price_predictor.py can be checked against this output.
"""

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from data_loader import load_merged_gw      # noqa: E402

SEASONS = ("2022-23", "2023-24", "2024-25", "2025-26")
HOLDOUT = "2025-26"
MIN_SELECTED = 1_000
NUMERIC = ("value", "selected", "transfers_in", "transfers_out",
           "round", "element")


def load_rows(seasons=SEASONS, raw_dir=None):
    """Concatenate merged_gw for `seasons`, with dprice and r attached."""
    raw_dir = raw_dir or os.path.join(ROOT, "data", "raw")
    frames = []
    for season in seasons:
        df = load_merged_gw(season, raw_dir)
        if df is None:
            print(f"  (missing {season} — skipped)", file=sys.stderr)
            continue
        df = df.copy()
        df["season"] = season
        frames.append(df)
    if not frames:
        raise SystemExit("no merged_gw data found")

    df = pd.concat(frames, ignore_index=True)
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Round 1 has no prior price to change FROM, and a player's final round has
    # no next round to change TO; the shift drops both.
    df = df[df["round"] > 1]
    df = df.dropna(subset=["value", "selected", "transfers_in",
                           "transfers_out"])
    df = df[df["selected"] > MIN_SELECTED]
    df = df.sort_values(["season", "element", "round"])
    df["dprice"] = (df.groupby(["season", "element"])["value"].shift(-1)
                    - df["value"])
    df = df.dropna(subset=["dprice"])
    df["r"] = (df["transfers_in"] - df["transfers_out"]) / df["selected"]
    return df


def fit_slopes(df):
    """Through-origin slopes for the buying and selling halves."""
    up = df[df["r"] > 0]
    down = df[df["r"] < 0]
    rise = float((up["r"] * up["dprice"]).sum() / (up["r"] ** 2).sum())
    fall = float((down["r"] * down["dprice"]).sum() / (down["r"] ** 2).sum())
    return rise, fall


def holdout_report(df, rise, fall, holdout=HOLDOUT):
    """Out-of-sample check: does the fit get the sign and ordering right?"""
    te = df[df["season"] == holdout]
    if te.empty:
        return None
    pred = np.where(te["r"] > 0, rise * te["r"], fall * te["r"])
    out = {"corr": float(np.corrcoef(pred, te["dprice"])[0, 1]), "halves": {}}
    for label, sub in (("rise", te[te["r"] > 0]), ("fall", te[te["r"] < 0])):
        if sub.empty:
            continue
        p = (rise if label == "rise" else fall) * sub["r"]
        out["halves"][label] = {"pred": float(p.mean()),
                                "actual": float(sub["dprice"].mean()),
                                "n": int(len(sub))}
    return out


def main():
    df = load_rows()
    rise, fall = fit_slopes(df)
    print(f"rows: {len(df)}")
    print(f"SLOPE_RISE = {rise:.4f}")
    print(f"SLOPE_FALL = {fall:.4f}")
    print(f"zero-change share: {(df['dprice'] == 0).mean():.4f}")
    rep = holdout_report(df, rise, fall)
    if rep:
        print(f"\nholdout {HOLDOUT}: corr {rep['corr']:.3f}")
        for label, h in rep["halves"].items():
            print(f"  {label:<5} pred {h['pred']:+.4f}  actual "
                  f"{h['actual']:+.4f}  n={h['n']}")


if __name__ == "__main__":
    main()
