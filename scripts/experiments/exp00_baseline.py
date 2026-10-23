"""Reproduce the production baseline on the test season, before touching anything.

If this does not land on rho ~0.3227 / MAE ~2.0322, the harness is measuring
something other than what the project reports and every later comparison is
meaningless. Run this first.
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H

sys.path.insert(0, H.SRC)
from inference import load_models


def main():
    X, y, meta, w = H.load_all()
    tr, va, te = H.split(meta)
    print(f"train={tr.sum():,} val={va.sum():,} test={te.sum():,} "
          f"features={X.shape[1]}")

    ridge, lgb_predict = load_models(H.MODELS)
    r_test = ridge.predict(X[te])
    l_test = lgb_predict(X[te])
    ens = 0.5 * r_test + 0.5 * l_test

    rounds = meta.loc[te, "round"].values
    rows = [
        H.score(y[te], r_test, rounds, "ridge (test)"),
        H.score(y[te], l_test, rounds, "lgbm (test)"),
        H.score(y[te], ens, rounds, "ensemble 50/50 (test)"),
    ]
    df = H.report(rows, gate=0.01)
    print(f"\n  expected production: rho={H.BASELINE_RHO:.4f} "
          f"mae={H.BASELINE_MAE:.4f} rmse={H.BASELINE_RMSE:.4f}")

    # Same split, validation season, to confirm the val metric behaves too.
    r_val = ridge.predict(X[va])
    l_val = lgb_predict(X[va])
    print("\n  validation 2024-25:")
    H.report([H.score(y[va], 0.5 * r_val + 0.5 * l_val,
                      meta.loc[va, "round"].values, "ensemble (val)")],
             baseline_rho=float("nan") if False else 0.0, gate=1.0)


if __name__ == "__main__":
    main()
