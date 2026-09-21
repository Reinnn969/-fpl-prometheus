"""
calibrate_elos.py — Grid-search elos.py hyperparameters against the repo's
stored ClubElo for the END of 2024-25 only (repo GW1-2025-26 match Elo = the
value carried into 2025-26). This is the ONLY season used to calibrate so that
2025-26 stays a clean test season. The repo's end-2025-26 snapshot is shown as
a reference only (never used to pick parameters).

Pick the best combo by MAE from the end-2024-25 target.
"""

import os
import sys
import itertools

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import elos

# repo target: pre-2025-26 elo (end-2024-25) per team name
REPO_PRE_2025 = {
    "Arsenal": 1993, "Aston Villa": 1873, "Bournemouth": 1808, "Brentford": 1811,
    "Brighton": 1827, "Burnley": 1730, "Chelsea": 1903, "Crystal Palace": 1835,
    "Everton": 1794, "Fulham": 1782, "Leeds": 1722, "Liverpool": 1993,
    "Man City": 1960, "Man Utd": 1799, "Newcastle": 1869, "Nott'm Forest": 1803,
    "Spurs": 1774, "Sunderland": 1547, "West Ham": 1750, "Wolves": 1736,
}
REPO_END_2025 = {
    "Arsenal": 2064, "Man City": 1971, "Aston Villa": 1921, "Man Utd": 1915,
    "Liverpool": 1911, "Bournemouth": 1872, "Brighton": 1842, "Newcastle": 1838,
    "Brentford": 1837, "Chelsea": 1831, "Nott'm Forest": 1822, "Fulham": 1813,
    "Crystal Palace": 1804, "Everton": 1803, "Leeds": 1797, "Spurs": 1777,
    "West Ham": 1769, "Sunderland": 1736, "Wolves": 1680, "Burnley": 1666,
}


def run(params, seasons):
    state = {}
    for season in seasons:
        id2name = elos._season_team_names(season)
        fixtures = elos._season_fixtures(season)
        by_gw = {}
        for rnd, ko, h, a, hg, ag in fixtures:
            by_gw.setdefault(rnd, []).append((ko, h, a, hg, ag))
        for rnd in sorted(by_gw):
            for tid, name in id2name.items():
                if name not in state:
                    state[name] = {"elo": params["baseline"], "games": 0}
            for ko, h, a, hg, ag in by_gw[rnd]:
                hid, aid = id2name.get(h), id2name.get(a)
                if hid is None or aid is None:
                    continue
                sh, sa = state[hid], state[aid]
                gd = abs(hg - ag)
                exp_h = elos.expected(sh["elo"], sa["elo"], home_bonus=params["home"])
                out_h = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
                out_a = 1.0 - out_h
                k_h = params["k_new"] if sh["games"] < elos.MIN_GAMES else params["k_est"]
                k_a = params["k_new"] if sa["games"] < elos.MIN_GAMES else params["k_est"]
                mm = 1.0 + params["bmargin"] * (min(gd, elos.MARGIN_CAP) - 1)
                sh["elo"] = sh["elo"] + k_h * mm * (out_h - exp_h)
                sa["elo"] = sa["elo"] + k_a * mm * (out_a - (1.0 - exp_h))
                sh["games"] += 1
                sa["games"] += 1
    return {name: v["elo"] for name, v in state.items()}


def score(computed):
    names = list(REPO_PRE_2025)
    c = [computed.get(n, np.nan) for n in names]
    t = [REPO_PRE_2025[n] for n in names]
    mae = np.mean([abs(a - b) for a, b in zip(c, t) if not np.isnan(a)])
    rmse = np.sqrt(np.mean([(a - b) ** 2 for a, b in zip(c, t) if not np.isnan(a)]))
    rho, _ = spearmanr(c, t, nan_policy="omit")
    return mae, rmse, rho


def main():
    grid = list(itertools.product(
        [1500.0, 1550.0, 1600.0],      # baseline
        [26.0, 32.0, 40.0, 48.0],      # k_est
        [40.0, 55.0],                  # k_new
        [50.0, 60.0, 70.0],            # home adv
        [0.15, 0.25, 0.35],            # margin slope
    ))
    results = []
    for baseline, k_est, k_new, home, bmargin in grid:
        params = dict(baseline=baseline, k_est=k_est, k_new=k_new,
                      home=home, bmargin=bmargin)
        computed = run(params, elos.SEASONS_HIST)
        mae, rmse, rho = score(computed)
        results.append((mae, rmse, rho, params))

    results.sort(key=lambda r: r[0])
    print("BEST 10 by MAE against repo end-2024-25 target:")
    for mae, rmse, rho, p in results[:10]:
        print(f"  MAE={mae:6.1f} RMSE={rmse:6.1f} rho={rho:.3f}  {p}")
    best = results[0]
    print("\nReference (end-2025-26, NOT used for selection):")
    computed = run(best[3], elos.SEASONS_HIST)
    names = list(REPO_END_2025)
    c = [computed.get(n) for n in names]
    t = [REPO_END_2025[n] for n in names]
    mae2 = np.mean([abs(a - b) for a, b in zip(c, t)])
    rho2, _ = spearmanr(c, t)
    print(f"  MAE={mae2:6.1f} rho={rho2:.3f}")


if __name__ == "__main__":
    main()