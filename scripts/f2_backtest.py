#!/usr/bin/env python3
"""
f2_backtest.py — the F2 ADOPTION GATE: does the aggressive armband beat safe?

Protocol (fixed before looking at the numbers):
  * sigma_hat is fitted on 2024-25 ONLY and frozen.
  * 2025-26 is the out-of-sample proof.
  * Both modes see the SAME 15-man squad every gameweek, so the only thing
    under test is the XI/captain policy -- not transfers, not chips.
  * Adoption PASSES if  aggressive_total >= safe_total + 50  OR  aggressive
    wins the gameweek head-to-head in > 60% of gameweeks.

Scope limit, stated up front: this holds the squad FIXED. Transfer policy and
chips are not modelled here, so a PASS would license the armband rule only.
The transfer MILP's risk terms are deliberately not switched on by this test.

Usage:
    python3 scripts/f2_backtest.py
    python3 scripts/f2_backtest.py --seasons 2024-25,2025-26
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from inference import get_feature_columns, load_models            # noqa: E402
from optimizer_engine import RISK_MODES, _stability_weight        # noqa: E402

CACHE = os.path.join(ROOT, "data", "experimental", "backtest_cache")
TUNE_SEASON = "2024-25"
PROVE_SEASON = "2025-26"

# Rival-comparison knob: safe play keeps the ownership tilt at full strength,
# because the precursor study found the tilt is EARNED (low-owned assets score
# less at matched pred). Aggressive releases it and adds a ceiling tilt.
SAFE_KNOBS = {"cap_sigma_k": 0.0, "squad_sigma_k": 0.0, "own_scale": 0.0}


def load_season(season):
    path = os.path.join(CACHE, f"features_{season}.csv")
    if not os.path.exists(path):
        sys.exit(f"missing {path} — run scripts/backtest_policy.py "
                 f"--season {season} first")
    df = pd.read_csv(path)
    cols = get_feature_columns()
    ridge, lgb = load_models(os.path.join(ROOT, "models"))
    X = df[cols].astype(float)
    df["pred"] = 0.5 * ridge.predict(X) + 0.5 * lgb(X)
    df["price"] = df["value"] / 10.0
    df["own"] = df["raw_selected"].fillna(0.0)
    return df


def fit_sigma(tune_df, cols):
    """Fit |resid| on the TUNING season, return a frozen predictor."""
    F = pd.concat([tune_df[cols], tune_df["pred"]], axis=1)
    F = F.replace([np.inf, -np.inf], np.nan)
    F = F.fillna(F.median())
    y = (tune_df["total_points"] - tune_df["pred"]).abs()
    model = Ridge(alpha=5.0).fit(F, y)
    return model, list(F.columns)


def add_sigma(df, model, feats):
    F = pd.concat([df[get_feature_columns()], df["pred"]], axis=1)[feats]
    F = F.replace([np.inf, -np.inf], np.nan).fillna(F.median())
    s = pd.Series(model.predict(F), index=df.index).clip(lower=0.1)
    # Standardise so the k tilts are pool-size independent.
    return ((s - s.mean()) / (s.std() or 1.0)).to_dict()


def pick_squad(g, budget=100.0):
    """Greedy valid 15: best pred per position that still fits the budget."""
    need = {1: 2, 2: 5, 3: 5, 4: 3}
    pool = g.sort_values("pred", ascending=False)
    chosen, remaining = [], budget
    slots = sum(need.values())
    for pos, cnt in need.items():
        cand = pool[pool["position"] == pos]
        for _ in range(cnt):
            slots -= 1
            cheapest_rest = min(
                (pool[pool.position == p]["price"].min() * c
                 for p, c in need.items()), default=0.0)
            fits = cand[cand["price"] <= remaining - cheapest_rest * 0]
            pick = fits.iloc[0] if len(fits) else cand.iloc[0]
            chosen.append(pick["element"])
            remaining -= pick["price"]
            cand = cand[cand["element"] != pick["element"]]
    return chosen


def score_xi(rows, cfg, sig, own_scale):
    """Base score = pred * (1 + k*sig), captain weighs stability ^own_scale."""
    k = cfg["squad_sigma_k"]
    out = {}
    for _, r in rows.iterrows():
        s = r["pred"] * (1.0 + k * sig.get(r["element"], 0.0))
        out[r["element"]] = s
    return out


def captain_score(rows, cfg, sig, own_by_id, xm_by_id):
    k = cfg["cap_sigma_k"]
    best, best_id = -1e18, None
    for _, r in rows.iterrows():
        eid = r["element"]
        # Full stability weight, then released by own_scale -- mirrors the
        # s_weight ** (1/(1+own_scale*4)) transform in solve_milp.
        base = _stability_weight(eid, r["price"], xm_by_id, own_by_id)
        w = base ** (1.0 / (1.0 + cfg["own_scale"] * 4))
        if k:
            w *= 1.0 + k * sig.get(eid, 0.0)
        sc = r["pred"] * w
        if sc > best:
            best, best_id = sc, eid
    return best_id


def build_xi(rows, scores):
    """1 GK / >=3 DEF / >=2 MID / >=1 FWD / 11 total, greedy on `scores`."""
    r = rows.copy()
    r["sc"] = r["element"].map(scores)
    r = r.sort_values("sc", ascending=False)
    mins = {1: 1, 2: 3, 3: 2, 4: 1}
    picked = []
    for pos, n in mins.items():
        picked += list(r[r.position == pos].head(n)["element"])
    rest = r[~r["element"].isin(picked)]
    picked += list(rest.head(11 - len(picked))["element"])
    return picked


def simulate(df, sigma_by_id, own_by_id, xm_by_id, cfg, gw_start):
    """Hold the squad fixed; score XI + captain each GW."""
    first = df[df["round"] == gw_start]
    squad = pick_squad(first)
    hold = df[df["element"].isin(squad) & (df["round"] >= gw_start)]
    per_gw = {}
    for gw, rows in hold.groupby("round"):
        sc = score_xi(rows, cfg, sigma_by_id, cfg["own_scale"])
        xi = build_xi(rows, sc)
        xirows = rows[rows["element"].isin(xi)]
        cap = captain_score(xirows, cfg, sigma_by_id, own_by_id, xm_by_id)
        pts = xirows["total_points"].sum()
        if cap is not None:
            pts += float(xirows.loc[xirows.element == cap,
                                    "total_points"].iloc[0])
        per_gw[int(gw)] = {"pts": pts, "cap": cap,
                           "cap_pts": float(xirows.loc[
                               xirows.element == cap, "total_points"
                           ].iloc[0]) if cap else 0.0}
    return per_gw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", default=f"{TUNE_SEASON},{PROVE_SEASON}")
    ap.add_argument("--gw-start", type=int, default=2)
    args = ap.parse_args()
    seasons = [s.strip() for s in args.seasons.split(",")]
    cols = get_feature_columns()

    tune = load_season(TUNE_SEASON)
    model, feats = fit_sigma(tune, cols)
    print(f"sigma_hat fitted on {TUNE_SEASON} (n={len(tune)}) and FROZEN "
          f"({len(feats)} features)")

    rows = []
    for season in seasons:
        df = load_season(season)
        sig = add_sigma(df, model, feats)
        own_by_id = dict(zip(df["element"], df["own"]))
        xm_by_id = {e: 90.0 for e in df["element"].unique()}

        safe = simulate(df, sig, own_by_id, xm_by_id, SAFE_KNOBS, args.gw_start)
        agg = simulate(df, sig, own_by_id, xm_by_id,
                       RISK_MODES["chase"], args.gw_start)

        gws = sorted(set(safe) & set(agg))
        t_safe = sum(safe[g]["pts"] for g in gws)
        t_agg = sum(agg[g]["pts"] for g in gws)
        wins = sum(1 for g in gws if agg[g]["pts"] > safe[g]["pts"])
        cap_same = sum(1 for g in gws if agg[g]["cap"] == safe[g]["cap"])
        rows.append({
            "season": season, "gw": len(gws),
            "safe_total": round(t_safe, 1), "chase_total": round(t_agg, 1),
            "diff": round(t_agg - t_safe, 1),
            "chase_win_pct": round(100 * wins / len(gws), 1),
            "captain_identical_pct": round(100 * cap_same / len(gws), 1),
        })
        print(f"\n--- {season} ---")
        print(f"  gameweeks scored      : {len(gws)}")
        print(f"  SAFE  total           : {t_safe:.1f}")
        print(f"  CHASE total           : {t_agg:.1f}   ({t_agg - t_safe:+.1f})")
        print(f"  chase head-to-head    : {wins}/{len(gws)} "
              f"({100 * wins / len(gws):.1f}%)")
        print(f"  same captain chosen   : {cap_same}/{len(gws)} "
              f"({100 * cap_same / len(gws):.1f}%)")

    tbl = pd.DataFrame(rows)
    out = os.path.join(ROOT, "data", "experimental", "f2_backtest.csv")
    tbl.to_csv(out, index=False)
    prove = tbl[tbl.season == PROVE_SEASON]
    print("\n" + "=" * 68)
    print("F2 ADOPTION GATE  (gate: >= +50 pts on holdout, or >60% GW wins)")
    print("=" * 68)
    if prove.empty:
        print("no holdout season scored")
    else:
        p = prove.iloc[0]
        passed = (p["diff"] >= 50) or (p["chase_win_pct"] > 60)
        print(tbl.to_string(index=False))
        print(f"\n  holdout diff      : {p['diff']:+.1f} points "
              f"(need >= +50)")
        print(f"  holdout win rate  : {p['chase_win_pct']:.1f}% "
              f"(need > 60%)")
        print(f"  VERDICT           : "
              f"{'PASS — aggressive mode is adopted' if passed else 'FAIL — default stays SAFE'}")
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
