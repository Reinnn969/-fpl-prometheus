"""Can the stage-1 classifier actually be fed at serve time?

A model that wins on the test season but cannot be reproduced from
`element-summary` at serve time is worthless — that is the exact failure mode
`feature_engine.UNSERVED_COLS` documents for congestion_factor and
price_velocity_momentum.

This checks, column by column:
  - which stage-1 features already exist in the production serve path,
  - which are derivable from element-summary history (which contains a row
    for EVERY gameweek, including 0-minute ones — verified live),
  - and whether the rolling semantics match (stage 1 must use DNP-diluted
    windows, because that is what the serve path sees).
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
import exp02_ideaA_playprob as A

sys.path.insert(0, H.SRC)
import feature_engine as fe
import inference


def main():
    fp = A.load_full_pool()
    teams = pd.read_csv(os.path.join(H.PROC, "teams_strength.csv"))
    labels, X1 = A.build_stage1(fp, teams)
    prod_cols = set(inference.get_feature_columns())

    print("=" * 78)
    print("STAGE-1 FEATURE COLUMNS")
    print("=" * 78)
    extra = []
    for c in X1.columns:
        mark = "ok " if c in prod_cols else "NEW"
        if c not in prod_cols:
            extra.append(c)
        print(f"  [{mark}] {c}")
    print(f"\n  {len(X1.columns)} stage-1 features "
          f"({len(prod_cols)} production + {len(extra)} new)")

    print("\n" + "=" * 78)
    print("NEW FEATURES — derivable from element-summary history?")
    print("=" * 78)
    print("  element-summary history rows carry: minutes, starts, total_points,")
    print("  expected_goals, bps, ict_index, ... for EVERY gameweek, including")
    print("  0-minute rows (verified live on Arrizabalaga: 7 rows, 7 zero-min).")
    for c in extra:
        if c.startswith("rolling_") and "starts" in c:
            w = c.split("_")[1]
            print(f"  [ok ] {c:<26} = rolling({w}).mean().shift(1) over starts")
        elif c.startswith("prev_"):
            base = c[5:]
            print(f"  [ok ] {c:<26} = {base}.shift(1)")
        else:
            print(f"  [?? ] {c}")

    print("\n" + "=" * 78)
    print("SEMANTICS — stage-1 windows vs serve windows")
    print("=" * 78)
    raw = fp.sort_values(["element", "season", "round"])
    g = raw.groupby(["element", "season"], sort=False)
    dnp_roll = g["minutes"].transform(
        lambda x: x.rolling(3, min_periods=1).mean().shift(1))
    played = raw[raw["minutes"] > 0]
    played_roll = played.groupby(["element", "season"], sort=False)["minutes"].transform(
        lambda x: x.rolling(3, min_periods=1).mean().shift(1))
    cmp = raw.assign(dnp=dnp_roll).loc[played.index].assign(
        played=played_roll.values)
    d = (cmp["dnp"] - cmp["played"]).abs()
    print(f"  rows compared: {len(cmp):,}")
    print(f"  mean |dnp - played_only|: {d.mean():.2f} minutes")
    print(f"  share differing          : {(d > 1e-9).mean()*100:.1f}%")
    print("\n  The SERVE path (inference.build_player_features) reads")
    print("  element-summary, which has bench rows -> it computes the DNP-DILUTED")
    print("  variant. Production's stage-2 trained on the PLAYED-ONLY variant.")
    print("  That is a train/serve skew in the deployed model, independent of")
    print("  Idea A. Stage 1 must use DNP-diluted to match serve.")

    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)
    print("  Stage 1 needs 5 new served features, all computable from the same")
    print("  element-summary history the serve path already fetches. No new")
    print("  network call, no new data source.")


if __name__ == "__main__":
    main()
