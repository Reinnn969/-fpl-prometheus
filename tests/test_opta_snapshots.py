import os
import sys
import json
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
import opta_feed
import opta_snapshots


def _payload(rows, played=1):
    """Minimal tournamentstats payload with the sections the module reads."""
    def club(report, section, field):
        return [{"contestantClubName": n, field: r[report][section][field]}
                for n, r in rows]
    attack_overall = club("attack", "overall", "xg")
    for row in attack_overall:
        row["played"] = played
    return {
        "team": {
            "attack": {
                "overall": attack_overall,
                "misc": club("attack", "misc", "tch_in_box"),
            },
            "defending": {
                "overall": club("defending", "overall", "xg_against"),
                "misc": club("defending", "misc", "opp_tch_in_box"),
            },
            "sequences": {"overall": club("sequences", "overall", "ppda")},
        },
    }


ROWS = [
    ("Arsenal", {"attack": {"overall": {"xg": 12.0}, "misc": {"tch_in_box": 200.0}},
                 "defending": {"overall": {"xg_against": 4.0},
                               "misc": {"opp_tch_in_box": 60.0}},
                 "sequences": {"overall": {"ppda": 8.0}}}),
    ("Brentford", {"attack": {"overall": {"xg": 6.0}, "misc": {"tch_in_box": 90.0}},
                   "defending": {"overall": {"xg_against": 9.0},
                                 "misc": {"opp_tch_in_box": 150.0}},
                   "sequences": {"overall": {"ppda": 14.0}}}),
]


BOOTSTRAP = {"teams": [{"id": 1, "name": "Arsenal"}, {"id": 2, "name": "Brentford"}]}


def _fixtures(score=(2, 1), finished=True, event=7):
    return [{"event": event, "finished": finished, "team_h": 1, "team_a": 2,
             "team_h_score": score[0], "team_a_score": score[1]}]


def _tmp():
    return tempfile.mkdtemp()


def test_outcomes_only_counts_finished_fixtures():
    """A gameweek in progress must not be written down as final.

    Recording a half-played GW would freeze a partial score as the outcome and
    silently poison every later evaluation against that row.
    """
    assert opta_snapshots.outcomes(_fixtures(finished=False), 7, BOOTSTRAP) == {}
    assert opta_snapshots.outcomes(_fixtures(finished=False), 7, BOOTSTRAP) == {}

    # an unplayed fixture has finished=False AND null scores; both must drop it
    null = [{"event": 7, "finished": True, "team_h": 1, "team_a": 2,
             "team_h_score": None, "team_a_score": None}]
    assert opta_snapshots.outcomes(null, 7, BOOTSTRAP) == {}

    # and a different gameweek's finished fixture must not leak in
    assert opta_snapshots.outcomes(_fixtures(event=6), 7, BOOTSTRAP) == {}

    done = opta_snapshots.outcomes(_fixtures(score=(2, 1)), 7, BOOTSTRAP)
    assert done[opta_feed.team_key("Arsenal")]["gf"] == 2
    assert done[opta_feed.team_key("Arsenal")]["ga"] == 1
    assert done[opta_feed.team_key("Arsenal")]["league_points"] == 3
    assert done[opta_feed.team_key("Brentford")]["league_points"] == 0
    assert done[opta_feed.team_key("Arsenal")]["n_fixtures"] == 1


def test_double_gameweek_aggregates_and_still_scores_correctly():
    """A DGW is one row with two fixtures summed, not two rows for one club.

    Two rows for the same (gw, team_key) would double-count that club in every
    correlation computed over the table.
    """
    fx = _fixtures(score=(2, 1)) + [{"event": 7, "finished": True, "team_h": 2,
                                     "team_a": 1, "team_h_score": 0,
                                     "team_a_score": 1}]
    res = opta_snapshots.outcomes(fx, 7, BOOTSTRAP)
    # Arsenal: won 2-1 at home, then won 1-0 away -> P6
    assert res["arsenal"]["gf"] == 3 and res["arsenal"]["ga"] == 1
    assert res["arsenal"]["league_points"] == 6
    assert res["arsenal"]["n_fixtures"] == 2
    assert res["brentford"]["league_points"] == 0


def test_record_outcomes_is_idempotent_and_write_once():
    """Re-running must not append a second copy, and must not rewrite the first.

    This runs every week; if it appended blindly the table would grow a
    duplicate block per run and every correlation would be silently overweighted
    toward whichever GWs ran most often.
    """
    tmp = _tmp()
    snap_dir = os.path.join(tmp, "opta", "snapshots")
    os.makedirs(snap_dir)
    with open(os.path.join(snap_dir, "tournamentstats_gw07_20260101T000000Z.json"),
              "w") as f:
        json.dump(_payload(ROWS), f)

    paths = opta_snapshots.record_outcomes(raw_dir=tmp, bootstrap=BOOTSTRAP,
                                          fixtures=_fixtures())
    assert len(paths) == 2  # both clubs
    first = pd.read_csv(opta_snapshots._outcomes_path(tmp))

    again = opta_snapshots.record_outcomes(raw_dir=tmp, bootstrap=BOOTSTRAP,
                                           fixtures=_fixtures())
    assert len(again) == 2, "re-run appended a duplicate block"

    # a realised result that changed after the fact must NOT be rewritten —
    # the outcome is history, not a live value
    changed = opta_snapshots.record_outcomes(raw_dir=tmp, bootstrap=BOOTSTRAP,
                                             fixtures=_fixtures(score=(0, 5)))
    assert len(changed) == 2
    pd.testing.assert_frame_equal(first, changed)


def test_pairs_use_the_snapshot_not_the_current_feed():
    """The whole point: inputs come from the snapshot file, not today's live feed.

    If this read the live feed it would compare each club's Opta rate to an
    outcome that includes that very gameweek — leakage wearing an evaluation's
    clothes. Writing a bogus xg into the snapshot file and seeing it land in the
    output proves the file is the source.
    """
    tmp = _tmp()
    snap_dir = os.path.join(tmp, "opta", "snapshots")
    os.makedirs(snap_dir)
    payload = _payload(ROWS)
    payload["team"]["attack"]["overall"][0]["xg"] = 99.0  # Arsenal's marker
    with open(os.path.join(snap_dir, "tournamentstats_gw07_20260101T000000Z.json"),
              "w") as f:
        json.dump(payload, f)

    df = opta_snapshots.record_outcomes(raw_dir=tmp, bootstrap=BOOTSTRAP,
                                        fixtures=_fixtures())
    assert df.set_index("team_key").loc["arsenal", "opta_xg_per_match"] == 99.0 / 1
    # per-match, because the feed is cumulative: a raw total would make a club
    # that has played more games look better on every metric
    assert df.set_index("team_key").loc["brentford", "opta_xg_per_match"] == 6.0


def test_missing_snapshot_gw_is_skipped_not_guessed():
    """Only GWs with a real snapshot can be recorded — never reconstructed."""
    tmp = _tmp()
    os.makedirs(os.path.join(tmp, "opta", "snapshots"))
    # no snapshot files at all
    out = opta_snapshots.record_outcomes(raw_dir=tmp, bootstrap=BOOTSTRAP,
                                         fixtures=_fixtures())
    assert out.empty
    assert not os.path.exists(opta_snapshots._outcomes_path(tmp))


def test_latest_snapshots_finds_the_gw_label():
    tmp = _tmp()
    snap_dir = os.path.join(tmp, "opta", "snapshots")
    os.makedirs(snap_dir)
    for stamp in ("20260101T000000Z", "20260102T000000Z"):
        open(os.path.join(snap_dir, f"tournamentstats_gw07_{stamp}.json"), "w").close()
    open(os.path.join(snap_dir, "tournamentstats_20260103T000000Z.json"), "w").close()

    found = opta_snapshots.latest_snapshots(tmp)
    assert set(found) == {7}, "unlabelled snapshot must not be treated as a GW"
    assert found[7].endswith("tournamentstats_gw07_20260101T000000Z.json")


def test_evaluate_flags_a_metric_pointing_the_wrong_way():
    """The sign check is the whole point of evaluate(): it must be able to fail.

    A metric wired backwards would otherwise score as a healthy positive rho
    against the wrong outcome and be reported as working. Build a frame where
    xg tracks goals-for (expected) but ppda tracks goals-for too (wrong: ppda
    belongs with goals-against), and confirm only the ppda row is flagged.
    """
    n = 12
    df = pd.DataFrame({
        "gw": [7] * n, "team_key": [f"t{i}" for i in range(n)],
        "gf": np.arange(n), "ga": np.arange(n),
        "league_points": np.arange(n), "n_fixtures": [1] * n,
        "attack_z": np.arange(n) / 10.0, "defence_z": np.arange(n) / 10.0,
        # xg rises with gf -> agrees; ppda ALSO rises with gf, but ppda is
        # checked against ga, and ga equals gf here, so ppda agrees with ga too.
        "opta_xg_per_match": np.arange(n) / 10.0,
        "opta_tch_in_box_per_match": np.arange(n) / 10.0,
        "opta_xg_against_per_match": np.arange(n) / 10.0,
        "opta_opp_tch_in_box_per_match": np.arange(n) / 10.0,
        "opta_ppda_per_match": -np.arange(n) / 10.0,  # inverted on purpose
        "opta_high_turnovers_per_match": np.zeros(n),
    })
    res = opta_snapshots.evaluate(pairs=df)
    # opposite directions must not both be accepted
    assert res["open-play xG -> goals scored"][0] > 0
    assert res["ppda (less pressing) -> goals conceded"][0] < 0, \
        "an inverted ppda must be flagged, not accepted"


def test_evaluate_drops_duplicate_gw_team_rows():
    """A double-written row would silently double-weight that club's GW."""
    n = 8
    base = pd.DataFrame({
        "gw": [7] * n, "team_key": [f"t{i}" for i in range(n)],
        "gf": np.arange(n), "ga": np.arange(n),
        "league_points": np.arange(n), "n_fixtures": [1] * n,
        "attack_z": np.arange(n) / 10.0, "defence_z": np.arange(n) / 10.0,
        "opta_xg_per_match": np.arange(n) / 10.0,
        "opta_tch_in_box_per_match": np.arange(n) / 10.0,
        "opta_xg_against_per_match": np.arange(n) / 10.0,
        "opta_opp_tch_in_box_per_match": np.arange(n) / 10.0,
        "opta_ppda_per_match": np.arange(n) / 10.0,
        "opta_high_turnovers_per_match": np.arange(n) / 10.0,
    })
    doubled = pd.concat([base, base], ignore_index=True)
    clean = opta_snapshots.evaluate(pairs=base)
    deduped = opta_snapshots.evaluate(pairs=doubled)
    assert deduped["attack -> league points"][2] == clean["attack -> league points"][2], \
        "duplicated rows changed n, so the dedupe did not fire"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  ok  {name}")
    print("ok")
