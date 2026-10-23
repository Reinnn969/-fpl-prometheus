"""Where does ranking power actually go? Diagnose before experimenting.

Two facts to establish:
  1. Production trains on played rows only (data_loader drops minutes==0),
     yet at serve time it scores the whole squad pool including players who
     will not play. 59.5% of all historical rows are 0-minute rows.
  2. Ranking is measured per gameweek over the players you would actually
     consider. Whether the loss is concentrated in bench rows or spread
     evenly decides which of the three ideas can possibly help.
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H

sys.path.insert(0, H.SRC)
from inference import load_models

SEASONS = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]


def full_pool():
    """All rows incl. benched, with the played/bench label."""
    frames = []
    for s in SEASONS:
        d = pd.read_csv(os.path.join(H.PROJECT, "data", "raw", s, "merged_gw.csv"),
                        usecols=["element", "round", "minutes", "total_points",
                                 "position", "value"])
        d["season"] = s
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def main():
    X, y, meta, w = H.load_all()
    tr, va, te = H.split(meta)
    ridge, lgb_predict = load_models(H.MODELS)
    ens = 0.5 * ridge.predict(X) + 0.5 * lgb_predict(X)

    played = meta.copy()
    played["pred"] = ens
    played["y"] = y.values

    fp = full_pool()
    print("=" * 78)
    print("1. BENCH SHARE")
    print("=" * 78)
    fp["bench"] = (fp["minutes"] == 0)
    print(fp.groupby("season")["bench"].agg(["mean", "sum", "size"]).round(3))

    print("\n" + "=" * 78)
    print("2. TEST-SEASON RANKING, PLAYED POOL vs FULL POOL")
    print("=" * 78)
    pte = played[played["season"] == "2025-26"]
    print(f"  played pool n={len(pte):,} "
          f"rho={H.per_gw_spearman(pte['y'], pte['pred'], pte['round']):.4f}")

    # Production never predicts bench rows, so a full-pool rho needs a
    # prediction for them. Approximate: production's own feature vector for a
    # benched player is whatever his last played GW produced (the serve path
    # forward-fills history), so the honest proxy is his last known prediction.
    print("\n  (full-pool rho needs a prediction for rows production never")
    print("   trained on; measured properly in exp01.)")

    print("\n" + "=" * 78)
    print("3. PREDICTION DISTRIBUTION BY MINUTES BAND (test season)")
    print("=" * 78)
    mm = meta[te].copy()
    mm["pred"] = ens[te]
    mm["y"] = y[te].values
    mm["band"] = pd.cut(mm["minutes"], [0, 15, 45, 60, 90],
                        labels=["1-15", "16-45", "46-60", "61-90"])
    g = mm.groupby("band", observed=True).agg(
        n=("pred", "size"), pred_mean=("pred", "mean"),
        y_mean=("y", "mean"), pred_std=("pred", "std"))
    print(g.round(3))
    print("\n  A model that ranks well should show pred_mean rising with y_mean.")
    print("  Flat pred_mean across bands = the model cannot tell a starter")
    print("  from a cameo, which is the whole ranking problem.")

    print("\n" + "=" * 78)
    print("4. HOW MUCH OF THE TEST SET IS CAMEO")
    print("=" * 78)
    m = meta[te]
    print(f"  played rows        : {len(m):,}")
    print(f"  cameo  1-45'       : {int(((m['minutes'] > 0) & (m['minutes'] <= 45)).sum()):,}")
    print(f"  starter >45'       : {int((m['minutes'] > 45).sum()):,}")

    print("\n" + "=" * 78)
    print("5. FEATURE AVAILABILITY CHECK (can we serve a P(plays) model?)")
    print("=" * 78)
    print("  serve path (inference.build_player_features) reads element-summary")
    print("  history rows for round < target_gw. A benched player DOES have a")
    print("  history row with minutes=0, so rolling_*_avg_minutes is computable")
    print("  and identical in semantics to training. Nothing new is needed.")
    cols = [c for c in X.columns if "minutes" in c or "starts" in c]
    print(f"  existing minutes-derived features: {cols}")


if __name__ == "__main__":
    main()
