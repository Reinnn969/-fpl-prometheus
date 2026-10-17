import os
import sys
import json
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
import opta_feed
import opta_strength


def _payload(rows):
    """Minimal tournamentstats payload with the sections the module reads."""
    def section(fields):
        return [
            dict(r, contestantClubName=name) for name, r in rows
        ]
    return {
        "team": {
            "attack": {"overall": [{"contestantClubName": n, "xg": r["xg"],
                                    "tch_in_box": r["tch"], "played": r["games"]}
                                   for n, r in rows],
                       "misc": [{"contestantClubName": n, "tch_in_box": r["tch"]}
                                for n, r in rows],
                       "set_piece": []},
            "defending": {"overall": [{"contestantClubName": n,
                                       "xg_against": r["xga"]} for n, r in rows],
                          "misc": [{"contestantClubName": n,
                                    "opp_tch_in_box": r["opp_tch"]} for n, r in rows]},
            "sequences": {"overall": [{"contestantClubName": n, "ppda": r["ppda"]}
                                      for n, r in rows]},
        },
        "lastUpdated": "2026-10-16T08:25:43.472Z",
    }


def test_team_key_joins_fpl_and_opta_spellings():
    """The feed and the FPL bootstrap spell clubs differently.

    These are the pairs that actually occur in the live feeds; a miss here
    silently drops a club from the adjustment (or, worse, matches the wrong
    one), so each is asserted literally.
    """
    assert opta_feed.team_key("Brighton & Hove Albion") == opta_feed.team_key("Brighton")
    assert opta_feed.team_key("Tottenham Hotspur") == opta_feed.team_key("Spurs")
    assert opta_feed.team_key("Manchester United") == opta_feed.team_key("Man Utd")
    assert opta_feed.team_key("Nottingham Forest") == opta_feed.team_key("Nott'm Forest")
    assert opta_feed.team_key("Leeds United") == opta_feed.team_key("Leeds")
    assert opta_feed.team_key("AFC Bournemouth") == opta_feed.team_key("Bournemouth")
    # identity is preserved for names that already agree, and is idempotent
    for n in ("Arsenal", "Brentford", "Hull City", "Coventry City"):
        assert opta_feed.team_key(n) == opta_feed.team_key(opta_feed.team_key(n))


def test_team_key_is_not_identity_so_aliases_matter():
    """Guards against the alias table silently becoming a no-op."""
    assert opta_feed.team_key("Brighton & Hove Albion") != \
        opta_feed.norm_name("Brighton & Hove Albion")


def test_opta_ratings_direct_directions():
    """Sign conventions: stronger attack vs stronger defence.

    Team A creates more and concedes less; team B the reverse. A must come out
    with the HIGHER attack z and the HIGHER defence z (higher strength = harder
    opponent, so a good defence is a high value).
    """
    rows = [("A", {"games": 6, "xg": 15.0, "tch": 200.0, "xga": 3.0,
                   "opp_tch": 60.0, "ppda": 8.0}),
            ("B", {"games": 6, "xg": 3.0, "tch": 60.0, "xga": 15.0,
                   "opp_tch": 200.0, "ppda": 20.0})]
    r = opta_strength.opta_ratings(_payload(rows)).set_index("team_key")
    assert r.loc["a", "attack_z"] > r.loc["b", "attack_z"]
    assert r.loc["a", "defence_z"] > r.loc["b", "defence_z"]


def test_adjust_strength_lookup_is_scale_preserving():
    """The whole point: output stays on the 4-digit training scale.

    Substituting raw Opta numbers (ppda ~8-22) would put inference outside the
    range the model was trained on. Mean and spread must survive the blend.
    """
    names = ["Arsenal", "Brentford", "Chelsea", "Everton", "Fulham", "Leeds"]
    rows = [(n, {"games": 6, "xg": 5.0 + i, "tch": 100.0 + 10 * i,
                 "xga": 10.0 - i, "opp_tch": 120.0 - 5 * i, "ppda": 10.0 + i})
            for i, n in enumerate(names)]
    ratings = opta_strength.opta_ratings(_payload(rows))

    base = {i: {"strength_attack_home": 1000.0 + 12 * i,
                "strength_attack_away": 1050.0 + 12 * i,
                "strength_defence_home": 1100.0 + 5 * i,
                "strength_defence_away": 1150.0 + 5 * i,
                "strength_overall_home": 1050.0 + 8 * i,
                "strength_overall_away": 1100.0 + 8 * i}
            for i in range(6)}

    # Opta's keys are the club names above; make the bootstrap agree with them.
    bootstrap = {"teams": [{"id": i, "name": n} for i, n in enumerate(names)]}
    payload = _payload(rows)

    def stats(lookup, col):
        v = [r[col] for r in lookup.values()]
        return float(np.mean(v)), float(np.std(v))

    out = opta_strength.adjust_strength_lookup(base, bootstrap, payload=payload,
                                               raw_dir="/nonexistent")
    # BOTH sides. Checking only _home is what let a real bug through: the
    # lookup's away columns sit ~64 points above its home columns, and a single
    # home-derived reference dragged every away rating ~16 points low.
    for col in ("strength_attack", "strength_defence", "strength_overall"):
        for side in ("home", "away"):
            f = f"{col}_{side}"
            bm, bs = stats(base, f)
            am, as_ = stats(out, f)
            assert abs(bm - am) < 0.5, f"{f} mean drifted {bm} -> {am}"
            assert abs(bs - as_) < 0.5, f"{f} spread drifted {bs} -> {as_}"
            assert min(r[f] for r in out.values()) > 900, f"{f} left the 4-digit scale"
    # each side must keep its own level, not be dragged toward the other's
    assert stats(out, "strength_attack_away")[0] - \
        stats(out, "strength_attack_home")[0] > 20, "home/away levels collapsed"


def test_low_sample_teams_are_left_alone():
    """Under MIN_GAMES the historical rating must pass through untouched."""
    rows = [("A", {"games": 2, "xg": 15.0, "tch": 200.0, "xga": 3.0,
                   "opp_tch": 60.0, "ppda": 8.0}),
            ("B", {"games": 6, "xg": 3.0, "tch": 60.0, "xga": 15.0,
                   "opp_tch": 200.0, "ppda": 20.0}),
            ("C", {"games": 6, "xg": 4.0, "tch": 70.0, "xga": 14.0,
                   "opp_tch": 190.0, "ppda": 19.0})]
    ratings = opta_strength.opta_ratings(_payload(rows))
    assert ratings.set_index("team_key").loc["a", "games"] < opta_strength.MIN_GAMES

    base = {i: {"strength_attack_home": 1000.0 + 10 * i,
                "strength_attack_away": 1000.0 + 10 * i,
                "strength_defence_home": 1100.0,
                "strength_defence_away": 1100.0,
                "strength_overall_home": 1050.0,
                "strength_overall_away": 1050.0}
            for i, n in enumerate(["A", "B", "C"])}
    bootstrap = {"teams": [{"id": i, "name": n} for i, n in enumerate(["A", "B", "C"])]}
    out = opta_strength.adjust_strength_lookup(base, bootstrap,
                                               payload=_payload(rows),
                                               raw_dir="/nonexistent")
    assert out[0]["strength_attack_home"] == 1000.0, "2-game club was re-rated"


def test_feed_failure_never_breaks_inference():
    """A third-party outage must degrade to the historical ratings, not raise."""
    base = {1: {"strength_attack_home": 1100.0, "strength_attack_away": 1100.0,
                "strength_defence_home": 1100.0, "strength_defence_away": 1100.0,
                "strength_overall_home": 1100.0, "strength_overall_away": 1100.0}}
    bootstrap = {"teams": [{"id": 1, "name": "Arsenal"}]}
    # raw_dir with no cache and no network access to the API base
    out = opta_strength.adjust_strength_lookup(
        base, bootstrap, payload={"team": {}}, raw_dir="/nonexistent")
    assert out == base


def test_team_metrics_missing_field_is_nan_not_error():
    """A field disappearing from the feed must not crash an inference run."""
    payload = _payload([("A", {"games": 6, "xg": 10.0, "tch": 100.0, "xga": 5.0,
                               "opp_tch": 80.0, "ppda": 12.0})])
    del payload["team"]["sequences"]  # ppda section vanishes
    df = opta_feed.team_metrics(payload)
    assert len(df) == 1
    assert np.isnan(df.loc[0, "opta_ppda"])
    assert df.loc[0, "opta_xg"] == 10.0


def test_match_players_handles_legal_vs_short_names():
    """FPL stores legal names, Opta stores short ones.

    "Gabriel dos Santos Magalhaes" (FPL) vs "Gabriel Magalhaes" (Opta) is the
    real case; a plain exact match misses it.
    """
    feed = [{"player": "Gabriel Magalhaes", "player_id": 99,
             "contestantClubName": "Arsenal", "apps": 6}]
    bootstrap = {
        "teams": [{"id": 1, "name": "Arsenal"}],
        "elements": [{"id": 7, "team": 1, "first_name": "Gabriel",
                      "second_name": "dos Santos Magalhaes"}],
    }
    matched = opta_feed.match_players(feed, bootstrap)
    assert len(matched) == 1
    assert matched.loc[0, "fpl_id"] == 7
    assert matched.loc[0, "opta_player_id"] == 99
    assert matched.loc[0, "match_type"] == "token_subset"


def test_match_players_drops_ambiguous_and_unplayed():
    """Two drop reasons, both of which silently corrupt stats if they don't hold.

    * ambiguous: two feed players whose names both normalise to the same key
      cannot be told apart, so neither is guessed at;
    * unplayed: a feed player with apps == 0 has no stats to offer.
    """
    bootstrap = {
        "teams": [{"id": 1, "name": "Arsenal"}],
        "elements": [{"id": 7, "team": 1, "first_name": "Joao",
                      "second_name": "Silva"}],
    }

    # Two feed rows that normalise to the SAME key (accent folding is exactly
    # what makes this happen in practice) cannot be told apart.
    ambiguous = [{"player": "Joao Silva", "player_id": 1,
                  "contestantClubName": "Arsenal", "apps": 5},
                 {"player": "João Silva", "player_id": 2,
                  "contestantClubName": "Arsenal", "apps": 5}]
    assert opta_feed.match_players(ambiguous, bootstrap).empty

    unplayed = [{"player": "Joao Silva", "player_id": 1,
                 "contestantClubName": "Arsenal", "apps": 0}]
    assert opta_feed.match_players(unplayed, bootstrap).empty

    # sanity: with exactly one played candidate it does match, so the two
    # assertions above are testing the drops and not an accidentally-dead path.
    one = [{"player": "Joao Silva", "player_id": 1,
            "contestantClubName": "Arsenal", "apps": 5}]
    assert len(opta_feed.match_players(one, bootstrap)) == 1


def test_gw_snapshot_is_written_once_and_unlabelled_always_appends():
    """A GW snapshot is captured pre-deadline; a later write is leakage.

    The feed is season-to-date, so re-running after the GW would overwrite the
    state the report was predicting with post-match data. The first file must
    survive and be returned again. Unlabelled snapshots have no GW to protect,
    so they stay append-only.
    """
    import tempfile
    import glob as _glob

    tmpdir = tempfile.mkdtemp()
    snap_dir = os.path.join(tmpdir, "opta", "snapshots")
    os.makedirs(snap_dir)
    first = os.path.join(snap_dir, "tournamentstats_gw07_20260101T000000Z.json")
    with open(first, "w") as f:
        json.dump({"marker": "pre-deadline"}, f)

    # Would hit the network if it did not short-circuit; the fixture's absence
    # of a cache is itself the proof that no fetch happened.
    assert opta_feed.snapshot(gw=7, raw_dir=tmpdir) == first
    assert len(_glob.glob(os.path.join(snap_dir, "tournamentstats_gw07_*"))) == 1

    # Unlabelled: append-only, so a second call makes a second file.
    calls = []
    real = opta_feed.fetch_tournament_stats
    opta_feed.fetch_tournament_stats = \
        lambda *a, **k: calls.append(1) or {"team": {}}
    try:
        a = opta_feed.snapshot(raw_dir=tmpdir)
        time.sleep(1.1)  # filename stamp is second-resolution
        b = opta_feed.snapshot(raw_dir=tmpdir)
    finally:
        opta_feed.fetch_tournament_stats = real
    assert a != b and len(calls) == 2


def test_composite_does_not_depend_on_units():
    """Each input must carry equal weight, whatever units Opta reports it in.

    Summing RAW rates before z-scoring silently lets the widest-ranged metric
    decide everything: touches-in-box has an sd of ~5.5 per match against
    xg's ~0.3, so the raw sum was ~99.7% touches-in-box and ppda/xg_against
    contributed ~1% between them. The output still looked plausible, which is
    exactly why this needs pinning.

    Z-scoring per input makes the composite scale-free, so re-expressing a
    metric in different units cannot move it. Under the raw-sum version,
    scaling ppda by 1000 dominates the defence composite.
    """
    names = ["Arsenal", "Brentford", "Chelsea", "Everton", "Fulham", "Leeds"]

    def rows(scale_ppda):
        return [(n, {"games": 6, "xg": 5.0 + 3 * i, "tch": 100.0 + 30 * i,
                     "xga": 10.0 - 2 * i, "opp_tch": 120.0 - 15 * i,
                     "ppda": (10.0 + i) * scale_ppda})
                for i, n in enumerate(names)]

    def defence_z(scale_ppda):
        r = opta_strength.opta_ratings(_payload(rows(scale_ppda)))
        return r.set_index("team_key")["defence_z"].sort_index()

    base = defence_z(1.0)
    rescaled = defence_z(1000.0)
    assert np.allclose(base.to_numpy(), rescaled.to_numpy(), atol=1e-9), \
        "composite moved when a metric's units changed"
    # and it must not be a trivially-dead all-zero column either
    assert base.abs().sum() > 0.1


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  ok  {name}")
    print("ok")
