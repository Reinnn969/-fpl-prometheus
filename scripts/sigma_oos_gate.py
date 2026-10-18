#!/usr/bin/env python3
"""
sigma_oos_gate.py — the REAL Tahap 1 gate: is ceiling-chasing worth anything?

measure_sigma_signal.py showed two things:
  * residual dispersion RISES with predicted points (heteroscedastic, real).
  * splitting on REALIZED |resid| shows a big "edge" -- but that is circular
    (realized |resid| is correlated with realized actual by construction).
    It is look-ahead bias and proves nothing.

This script replaces it with a genuine out-of-sample test:

  1. Fit sigma_hat (a model of |residual|) on 2024-25 ONLY.
  2. Freeze it, apply to 2025-26.
  3. Ask, WITHIN a predicted-points band so mean level is held constant:
       - is sigma_hat correlated with realized |resid|?   (is it real?)
       - do high-sigma_hat players beat low-sigma_hat players on mean actual?
       - do they haul (>=10 pts) more often? P(haul) is what a chase buys.

If sigma_hat carries no signal beyond pred, area 2 (differentials/ceiling) is
noise and should be dropped instead of built.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from inference import get_feature_columns, load_models    # noqa: E402

EXP = os.path.join(ROOT, "data", "experimental")
cols = get_feature_columns()

X = pd.read_csv(os.path.join(EXP, "rebuild", "X_features_new.csv"))
y = pd.read_csv(os.path.join(EXP, "rebuild", "y_target_new.csv")).squeeze()
meta = pd.read_csv(os.path.join(EXP, "rebuild", "metadata_new.csv"))
meta["season"] = meta["season"].astype(str)

ridge, lgb = load_models(os.path.join(ROOT, "models"))
Xf = X[cols].astype(float)
pred = 0.5 * ridge.predict(Xf) + 0.5 * lgb(Xf)

df = pd.DataFrame({
    "season": meta["season"].to_numpy(),
    "element": meta["element"].to_numpy(),
    "round": meta["round"].to_numpy(),
    "pred": pred,
    "actual": y.to_numpy(float),
})
df["resid"] = df["actual"] - df["pred"]
df["absres"] = df["resid"].abs()

TUNE, PROVE = "2024-25", "2025-26"
tr = df[df.season == TUNE]
te = df[df.season == PROVE]

# --- Fit sigma_hat on the tuning season only -------------------------------
sig_feats = ["pred"]
sig_feats += [c for c in cols if c not in ("pred",)]
SIG_X = pd.concat([X[cols], pd.Series(pred, name="pred")], axis=1)[sig_feats]
SIG_X = SIG_X.replace([np.inf, -np.inf], np.nan).fillna(SIG_X.median())

s_tr = df["season"].to_numpy() == TUNE
s_te = df["season"].to_numpy() == PROVE
sig_model = Ridge(alpha=5.0)
sig_model.fit(SIG_X[s_tr], df.loc[s_tr, "absres"])
df["sigma_hat"] = sig_model.predict(SIG_X)
df["sigma_hat"] = df["sigma_hat"].clip(lower=0.5)

print(f"sigma_hat fitted on {TUNE}, applied to {PROVE} (frozen).")
print(f"  sigma_hat range: {df.sigma_hat.min():.2f} .. {df.sigma_hat.max():.2f}"
      f"  (mean {df.sigma_hat.mean():.2f})")

# --- 1. Is sigma_hat a real predictor of |resid| out of sample? ------------


def band_test(d, n_band=5):
    d = d.copy()
    d["pband"] = pd.qcut(d["pred"], n_band, labels=False, duplicates="drop")
    rows = []
    for pb, g in d.groupby("pband"):
        if len(g) < 40:
            continue
        inner = g["sigma_hat"].corr(g["absres"], method="spearman")
        med = g["sigma_hat"].median()
        hi = g[g["sigma_hat"] > med]
        lo = g[g["sigma_hat"] <= med]
        rows.append({
            "pband": int(pb), "n": len(g),
            "pred_mean": g["pred"].mean(),
            "sigma_hat_mean": g["sigma_hat"].mean(),
            "corr(sig,|res|)": inner,
            "act_hi": hi["actual"].mean(), "act_lo": lo["actual"].mean(),
            "edge_mean": hi["actual"].mean() - lo["actual"].mean(),
            "P10_hi": (hi["actual"] >= 10).mean(),
            "P10_lo": (lo["actual"] >= 10).mean(),
        })
    return pd.DataFrame(rows)


for label, d in ((f"{TUNE} (fit, in-sample)", tr), (f"{PROVE} (HOLDOUT)", te)):
    t = band_test(d.assign(sigma_hat=df.loc[d.index, "sigma_hat"]))
    print(f"\n{'='*84}\n{label}\n{'='*84}")
    print(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if label.endswith("(HOLDOUT)"):
        print(f"\n  HOLDOUT pooled: spearman(sigma_hat, |resid|) = "
              f"{d.assign(sh=df.loc[d.index,'sigma_hat'])['sh'].corr(d['absres'], method='spearman'):+.4f}")
        hi = d[d.assign(sh=df.loc[d.index, 'sigma_hat'])["sh"] >
               df.loc[d.index, "sigma_hat"].median()]
        print(f"  overall edge (hi sigma_hat vs lo) on HOLDOUT: "
              f"{hi['actual'].mean() - d.drop(hi.index)['actual'].mean():+.4f}")

print("\nDecision rule: if 'corr(sig,|res|)' is near zero INSIDE each pred band,")
print("sigma_hat adds nothing beyond pred -> area 2 is noise. If edge_mean is")
print("near zero in the holdout, chasing ceiling does not pay -> drop area 2.")
