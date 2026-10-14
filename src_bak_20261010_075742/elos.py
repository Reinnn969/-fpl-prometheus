"""
elos.py — Self-computed team Elo ratings (ClubElo-style), used to build the
additive `opp_elo_rating` feature.

Why not the repo's stored Elo directly (olbauday/FPL-Core-Insights)?
That repo only carries Elo for 2024-25, 2025-26 and partial 2026-27 —
our training seasons 2021-22..2023-24 have no Elo there. So we compute an
identically-defined Elo from match results across ALL seasons we train on,
and VALIDATE it against the repo's stored ClubElo values for 2024-25 and
2025-26 (see scripts/validate_elos.py). The derivation is identical by
construction for training and inference:

  - Training rows: opp_elo_rating = opponent's rating at the START of the
    gameweek (all matches of that GW processed after snapshotting; strictly
    pre-match, no leakage).
  - Inference (live): roll the same update forward from end-2025-26 using
    live 2026-27 results; for not-yet-played weeks the documented fallback is
    the last known rating (mirrors the existing strength-fallback pattern).

Team identity is stabilised across seasons by NAME (FPL renumbers team ids
per season). Promoted/new teams enter at ELO_BASELINE with new-team K.
"""

import os
import pandas as pd

SEASONS_HIST = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]

ELO_BASELINE = 1600.0
HOME_ADV = 60.0
K_EST = 36.0        # established sides
K_NEW = 44.0        # teams with fewer than MIN_GAMES top-flight games
MIN_GAMES = 30
MARGIN_CAP = 3
MARGIN_SLOPE = 0.25  # winner margin multiplier = 1 + SLOPE*(min(gd,3)-1)


def _project_root():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def expected(rating_a, rating_b, home_bonus=0.0):
    """Expected score for A vs B, A playing at home if home_bonus != 0."""
    return 1.0 / (1.0 + 10.0 ** ((rating_b + home_bonus - rating_a) / 400.0))


def margin_multiplier(goal_diff):
    return 1.0 + MARGIN_SLOPE * (min(goal_diff, MARGIN_CAP) - 1)


def elo_update(rating, k, expected_score, actual_score, goal_diff):
    return rating + k * margin_multiplier(goal_diff) * (actual_score - expected_score)


def _season_team_names(season):
    path = os.path.join(_project_root(), "data", "raw", season, "teams.csv")
    tm = pd.read_csv(path)
    return {int(r["id"]): str(r["name"]) for _, r in tm.iterrows()}


def _season_fixtures(season):
    """Finished PL matches as (round, kickoff, home_id, away_id, home_g, away_g)."""
    path = os.path.join(_project_root(), "data", "raw", season, "fixtures.csv")
    f = pd.read_csv(path)
    f = f[f["finished"].astype(bool) & f["finished"].notna()]
    f = f[["event", "kickoff_time", "team_h", "team_a", "team_h_score",
           "team_a_score"]].dropna(subset=["event", "team_h_score", "team_a_score"])
    f["event"] = f["event"].astype(int)
    out = []
    for _, r in f.sort_values(["event", "kickoff_time"]).iterrows():
        out.append((int(r["event"]), r["kickoff_time"],
                    int(r["team_h"]), int(r["team_a"]),
                    int(r["team_h_score"]), int(r["team_a_score"])))
    return out


def compute_historical_elos():
    """
    Returns a dict {season: DataFrame} with MultiIndex (round, team_id) and a
    single column elo_pre = rating at the START of that gameweek.
    Also returns the final name->(elo, games) state and matches processed.
    """
    state = {}  # name -> {"elo": float, "games": int}
    tables = {}
    total_matches = 0

    for season in SEASONS_HIST:
        id2name = _season_team_names(season)
        fixtures = _season_fixtures(season)
        pre_rows = []
        matches = 0

        # Group matches by round
        by_gw = {}
        for rnd, kickoff, h, a, hg, ag in fixtures:
            by_gw.setdefault(rnd, []).append((kickoff, h, a, hg, ag))

        for rnd in sorted(by_gw):
            # Snapshot pre-GW elo for every team id of this season
            for tid, name in id2name.items():
                if name in state:
                    elo = state[name]["elo"]
                else:
                    state[name] = {"elo": ELO_BASELINE, "games": 0}
                    elo = ELO_BASELINE
                pre_rows.append((rnd, tid, elo))
            # Apply all matches of this GW (skipping the snapshot already taken)
            for kickoff, h, a, hg, ag in by_gw[rnd]:
                hid, aid = id2name.get(h), id2name.get(a)
                if hid is None or aid is None:
                    continue  # a non-PL side referenced in fixtures
                sh, sa = state[hid], state[aid]
                gd = abs(hg - ag)
                exp_h = expected(sh["elo"], sa["elo"], home_bonus=HOME_ADV)
                exp_a = 1.0 - exp_h
                out_h = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
                out_a = 1.0 - out_h
                k_h = K_NEW if sh["games"] < MIN_GAMES else K_EST
                k_a = K_NEW if sa["games"] < MIN_GAMES else K_EST
                sh["elo"] = elo_update(sh["elo"], k_h, exp_h, out_h, gd)
                sa["elo"] = elo_update(sa["elo"], k_a, exp_a, out_a, gd)
                sh["games"] += 1
                sa["games"] += 1
                matches += 1

        total_matches += matches
        tables[season] = pd.DataFrame(
            pre_rows, columns=["round", "team_id", "elo_pre"]
        ).sort_values(["round", "team_id"]).reset_index(drop=True)

    return tables, state, total_matches


def pre_gw_elos(season_table, gw):
    """{team_id: elo_pre} for a single gameweek of one season."""
    sub = season_table[season_table["round"] == gw]
    return dict(zip(sub["team_id"], sub["elo_pre"]))


def latest_by_name(state):
    """End-of-2025-26 elo keyed by team name (seed for live rollforward)."""
    return {name: v["elo"] for name, v in state.items()}


def fold_in_live_matches(state, live_results):
    """
    Roll the historical lag state forward over live 2026-27 results.
    live_results: list of (round, home_name, away_name, home_g, away_g).
    Same update rules as training. Returns (state, per_gw_snapshot)
    where per_gw_snapshot maps gw -> {team_name: pre-GW elo} (only for gws
    present in live_results).
    """
    snapshots = {}
    by_gw = {}
    for rnd, h, a, hg, ag in live_results:
        by_gw.setdefault(rnd, []).append((h, a, hg, ag))
    for rnd in sorted(by_gw):
        snap = {}
        for h, a, hg, ag in by_gw[rnd]:
            for name in (h, a):
                if name not in state:
                    state[name] = {"elo": ELO_BASELINE, "games": 0}
                snap.setdefault(name, state[name]["elo"])
        snapshots[rnd] = snap
        for h, a, hg, ag in by_gw[rnd]:
            sh, sa = state[h], state[a]
            gd = abs(hg - ag)
            exp_h = expected(sh["elo"], sa["elo"], home_bonus=HOME_ADV)
            exp_a = 1.0 - exp_h
            out_h = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
            out_a = 1.0 - out_h
            k_h = K_NEW if sh["games"] < MIN_GAMES else K_EST
            k_a = K_NEW if sa["games"] < MIN_GAMES else K_EST
            sh["elo"] = elo_update(sh["elo"], k_h, exp_h, out_h, gd)
            sa["elo"] = elo_update(sa["elo"], k_a, exp_a, out_a, gd)
            sh["games"] += 1
            sa["games"] += 1
    return state, snapshots


if __name__ == "__main__":
    tables, state, total = compute_historical_elos()
    print(f"Computed Elo over {total} matches across {SEASONS_HIST}.")
    for season, t in tables.items():
        print(f"  {season}: {len(t)} (round,team) rows")
    print("\nEnd-of-2025-26 Elo (top 5):")
    for name, elo in sorted(latest_by_name(state).items(),
                            key=lambda x: x[1], reverse=True)[:5]:
        print(f"  {name:<16} {elo:.1f}")