"""congestion_factor: double-gameweek teams must not corrupt other rows.

_compute_congestion_factor merges a per-(season,round,team) rest lookup onto the
training frame. That lookup key is NOT unique — 146 real (season, event, team)
pairs have two matches — so the merge fans out, and assigning the fanned Series
back onto the shorter frame silently truncates it by index label, shifting the
value onto the wrong rows. This pins the frame length and per-row values.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from feature_engine import _compute_congestion_factor  # noqa: E402

TEAMS = pd.DataFrame({
    "season": ["2025-26"] * 4,
    "id": [1, 2, 3, 4],
    "name": ["Arsenal", "Chelsea", "Spurs", "Everton"],
})

# Kickoffs are chosen so every rest gap is a DISTINCT value: a shifted row
# cannot coincidentally match.
#   Arsenal: GW9 11-01 -> GW10 11-08 (7d) then 11-11 (3d)  => DGW, tightest 3
#   Chelsea: GW9 11-01 -> GW10 11-06                       => 5d, its own value
#   Spurs:   GW10 11-06 only                               => 5d
#   Everton: GW10 11-11 only, first match ever             => default 7
FIXTURES = pd.DataFrame({
    "season": ["2025-26"] * 4,
    "event": [9, 10, 10, 10],
    "team_h": [1, 1, 2, 1],
    "team_a": [2, 3, 3, 4],
    "kickoff_time": [
        "2025-11-01 15:00:00Z",
        "2025-11-08 15:00:00Z",
        "2025-11-06 15:00:00Z",
        "2025-11-11 15:00:00Z",
    ],
})


def _df():
    """Two players per team per (season, round) it appears in, matching the
    real many-players-per-team shape."""
    rows = []
    for rnd, h, a in zip(FIXTURES["event"], FIXTURES["team_h"], FIXTURES["team_a"]):
        for tid in (h, a):
            for pid in (1, 2):
                rows.append({"season": "2025-26", "round": rnd,
                             "team": TEAMS.loc[TEAMS["id"] == tid, "name"].iloc[0],
                             "element": tid * 100 + pid})
    return pd.DataFrame(rows).drop_duplicates().reset_index(drop=True)


def test_frame_length_is_preserved():
    """A DGW must not fan the training frame out."""
    df = _df()
    out = _compute_congestion_factor(df.copy(), FIXTURES, TEAMS)
    assert len(out) == len(df)


def test_dgw_team_gets_its_tightest_turnaround():
    """Arsenal's GW10 congestion is the 3-day gap to its second match."""
    out = _compute_congestion_factor(_df(), FIXTURES, TEAMS)
    ars = out[(out["round"] == 10) & (out["team"] == "Arsenal")]["congestion_factor"]
    assert (ars == 3.0).all(), f"expected 3.0 days, got {ars.tolist()}"


def test_single_fixture_team_keeps_its_own_value():
    """Chelsea's GW10 value must be its own 5 days — not 3 (Arsenal's) and not
    the 7-day default. This is the assertion a row-shift cannot survive."""
    out = _compute_congestion_factor(_df(), FIXTURES, TEAMS)
    che = out[(out["round"] == 10) & (out["team"] == "Chelsea")]["congestion_factor"]
    assert (che == 5.0).all(), f"expected 5.0 days, got {che.tolist()}"


def test_first_ever_match_defaults_to_a_full_week():
    out = _compute_congestion_factor(_df(), FIXTURES, TEAMS)
    assert (out[out["round"] == 9]["congestion_factor"] == 7.0).all()
    everton = out[out["team"] == "Everton"]["congestion_factor"]
    assert (everton == 7.0).all()


if __name__ == "__main__":
    test_frame_length_is_preserved()
    test_dgw_team_gets_its_tightest_turnaround()
    test_single_fixture_team_keeps_its_own_value()
    test_first_ever_match_defaults_to_a_full_week()
    print("test_congestion_factor: 4/4 OK")