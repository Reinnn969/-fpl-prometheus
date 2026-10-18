#!/usr/bin/env python3
"""
measure_sigma_signal.py — is residual dispersion (sigma) predictable?

Tahap 1 gate. The ceiling/differential strategy (area 2 of the brief) only has
signal if, at a FIXED predicted-points level, some players carry more upside
dispersion than others in a way we can see BEFORE the gameweek. If sigma is
constant across players, "chasing ceiling" is pure noise and area 2 should be
dropped rather than built.

Measured on 2024-25 (the tuning season) with the committed models, so the
sigma fitted here can be FROZEN before the 2025-26 proof.

Reports:
  1. residual std by position
  2. does residual scale with predicted points? (heteroscedasticity)
  3. can a cheap feature set predict |residual| out of sample? (rank corr)
  4. the ceiling question: at matched pred, is high-sigma worth chasing?
     -> mean actual of the top-sigma half vs bottom-sigma half, per pred decile
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from inference import get_feature_columns, load_models    # noqa: E402

EXP = os.path.join(ROOT, "data", "experimental")
cols = get_feature_columns()

X = pd.read_csv(os.path.join(EXP, "rebuild", "X_features_new.csv"))
y = pd.read_csv(os.path.join(EXP, "rebuild", "y_target_new.csv")).squeeze()
meta = pd.read_csv(os.path.join(EXP, "rebuild", "metadata_new.csv"))
meta["season"] = meta["season"].astype(str)

print("loading committed models...")
ridge, lgb = load_models(os.path.join(ROOT, "models"))
Xf = X[cols].astype(float)
pred = 0.5 * ridge.predict(Xf) + 0.5 * lgb(Xf)

df = pd.DataFrame({
    "season": meta["season"].to_numpy(),
    "element": meta["element"].to_numpy(),
    "round": meta["round"].to_numpy(),
    "position": X["position"].to_numpy(),
    "pred": pred,
    "actual": y.to_numpy(float),
    "value": X["value"].to_numpy(),
})
df["resid"] = df["actual"] - df["pred"]
print(f"rows={len(df)}  seasons={sorted(df.season.unique())}")


def report(d, label):
    print(f"\n{'='*72}\n{label}   (n={len(d)})\n{'='*72}")
    print(f"overall: pred std={d.pred.std():.3f}  actual std={d.actual.std():.3f}"
          f"  resid std={d.resid.std():.3f}  resid mean={d.resid.mean():+.3f}")

    print("\n[1] residual std by position (1=GK 2=DEF 3=MID 4=FWD)")
    g = d.groupby("position").agg(n=("resid", "size"), mean=("resid", "mean"),
                                  std=("resid", "std"),
                                  mean_pred=("pred", "mean"))
    print(g.to_string(float_format=lambda v: f"{v:.3f}"))

    print("\n[2] does residual scale with predicted points? (decile of pred)")
    d = d.copy()
    d["pdec"] = pd.qcut(d["pred"], 10, labels=False, duplicates="drop")
    g2 = d.groupby("pdec").agg(
        n=("resid", "size"), pred_lo=("pred", "min"), pred_hi=("pred", "max"),
        resid_std=("resid", "std"), resid_mean=("resid", "mean"),
        act_std=("actual", "std"))
    print(g2.to_string(float_format=lambda v: f"{v:.3f}"))

    print("\n[3] rank corr of pred / value / position with |resid|")
    ab = d["resid"].abs()
    for f in ("pred", "value", "position"):
        c = d[f].corr(ab, method="spearman")
        print(f"    spearman({f:9s}, |resid|) = {c:+.4f}")

    print("\n[4] CEILING TEST: within each pred decile, mean ACTUAL of the")
    print("    top-sigma half vs the bottom-sigma half (sigma = |resid| as a")
    print("    proxy, so this is the IN-SAMPLE upper bound on the idea)")
    rows = []
    for pdec, gg in d.groupby("pdec"):
        if len(gg) < 20:
            continue
        med = gg["resid"].abs().median()
        hi = gg.loc[gg["resid"].abs() > med, "actual"].mean()
        lo = gg.loc[gg["resid"].abs() <= med, "actual"].mean()
        rows.append({"pdec": int(pdec), "n": len(gg),
                     "pred_mean": gg["pred"].mean(),
                     "actual_hi_sigma": hi, "actual_lo_sigma": lo,
                     "edge": hi - lo})
    print(pd.DataFrame(rows).to_string(index=False,
                                       float_format=lambda v: f"{v:.3f}"))


report(df[df["season"] == "2024-25"], "2024-25 (TUNING)")
report(df[df["season"] == "2025-26"], "2025-26 (HOLDOUT)")
