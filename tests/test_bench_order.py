"""Tests for FPL bench ordering and autosub resolution (src/bench_order.py).

Two rules from the official FPL game, both easy to get subtly wrong:

1. BENCH ORDER decides substitution priority. The bench goalkeeper is fixed in
   the "Sub GK" slot; the three outfield subs should be ordered by how likely
   they are to actually play, so the man most likely to score is the first one
   on when a starter is ruled out.

2. AUTOSUB MUST KEEP THE FORMATION LEGAL. A valid XI is 1 GK plus outfield
   counts of 3-5 DEF, 2-5 MID, 1-3 FWD. A bench forward cannot come on for a
   defender if that would leave 4 FWD or fewer than 3 DEF — FPL skips that sub
   and tries the next bench player.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "src")))

from bench_order import order_bench, resolve_autosubs, is_valid_xi


def _p(eid, pos, pred=2.0, p_play=0.5):
    return {"id": eid, "name": f"P{eid}", "pos": pos, "pred": pred,
            "p_play": p_play}


def _counts(rows):
    c = {"GKP": 0, "DEF": 0, "MID": 0, "FWD": 0}
    for r in rows:
        c[r["pos"]] += 1
    return c


class TestOrderBench:

    def test_goalkeeper_always_first(self):
        """The bench GK is 'Sub GK' — a fixed slot, never sorted among outfield."""
        bench = [_p(4, "FWD", pred=9.0, p_play=0.95),
                 _p(1, "GKP", pred=0.1, p_play=0.05),
                 _p(2, "DEF", pred=1.0, p_play=0.10),
                 _p(3, "MID", pred=2.0, p_play=0.90)]
        out = order_bench(bench)
        assert out[0]["pos"] == "GKP", "GK must occupy the Sub GK slot"
        assert [r["id"] for r in out[1:]] == [4, 3, 2]

    def test_outfield_sorted_by_playing_probability_not_position(self):
        """A high-probability FWD must outrank a low-probability DEF.

        The old sort was (position, -pred), which put every DEF ahead of every
        MID and FWD regardless of who was actually going to play.
        """
        bench = [_p(1, "GKP", p_play=0.0),
                 _p(2, "DEF", pred=6.0, p_play=0.20),
                 _p(3, "MID", pred=3.0, p_play=0.80),
                 _p(4, "FWD", pred=4.0, p_play=0.95)]
        out = order_bench(bench)
        assert [r["pos"] for r in out[1:]] == ["FWD", "MID", "DEF"]

    def test_ties_fall_back_to_predicted_points(self):
        """Equal play probability must not produce an arbitrary order."""
        bench = [_p(1, "GKP", p_play=0.0),
                 _p(2, "DEF", pred=1.0, p_play=0.5),
                 _p(3, "MID", pred=5.0, p_play=0.5),
                 _p(4, "FWD", pred=3.0, p_play=0.5)]
        out = order_bench(bench)
        assert [r["id"] for r in out[1:]] == [3, 4, 2]

    def test_missing_p_play_falls_back_to_pred(self):
        """A row without p_play (older call sites) must still order sanely."""
        bench = [{"id": 1, "pos": "GKP", "pred": 0.0},
                 {"id": 2, "pos": "DEF", "pred": 1.0},
                 {"id": 3, "pos": "MID", "pred": 5.0},
                 {"id": 4, "pos": "FWD", "pred": 3.0}]
        out = order_bench(bench)
        assert [r["id"] for r in out[1:]] == [3, 4, 2]

    def test_empty_bench(self):
        assert order_bench([]) == []

    def test_does_not_mutate_input(self):
        bench = [_p(1, "GKP"), _p(2, "DEF", p_play=0.1), _p(3, "MID", p_play=0.9)]
        before = [r["id"] for r in bench]
        order_bench(bench)
        assert [r["id"] for r in bench] == before

    def test_single_outfield_bench_keeps_gk_first(self):
        out = order_bench([_p(2, "MID", p_play=0.9), _p(1, "GKP", p_play=0.0)])
        assert [r["id"] for r in out] == [1, 2]


class TestFormationValidity:

    def test_valid_343(self):
        assert is_valid_xi({"GKP": 1, "DEF": 3, "MID": 4, "FWD": 3})

    def test_valid_541(self):
        assert is_valid_xi({"GKP": 1, "DEF": 5, "MID": 4, "FWD": 1})

    def test_rejects_two_defenders(self):
        assert not is_valid_xi({"GKP": 1, "DEF": 2, "MID": 5, "FWD": 3})

    def test_rejects_zero_forwards(self):
        assert not is_valid_xi({"GKP": 1, "DEF": 5, "MID": 5, "FWD": 0})

    def test_rejects_four_forwards(self):
        assert not is_valid_xi({"GKP": 1, "DEF": 3, "MID": 3, "FWD": 4})

    def test_rejects_six_defenders(self):
        assert not is_valid_xi({"GKP": 1, "DEF": 6, "MID": 2, "FWD": 2})

    def test_rejects_no_goalkeeper(self):
        assert not is_valid_xi({"GKP": 0, "DEF": 5, "MID": 3, "FWD": 3})

    def test_rejects_wrong_total(self):
        assert not is_valid_xi({"GKP": 1, "DEF": 3, "MID": 3, "FWD": 3})


class TestResolveAutosubs:

    def _xi_343(self):
        return ([_p(10, "GKP"), _p(11, "DEF"), _p(12, "DEF"), _p(13, "DEF"),
                 _p(14, "MID"), _p(15, "MID"), _p(16, "MID"), _p(17, "MID"),
                 _p(18, "FWD"), _p(19, "FWD"), _p(20, "FWD")],
                [_p(1, "GKP"), _p(2, "DEF"), _p(3, "MID"), _p(4, "FWD")])

    def test_nobody_out_means_no_subs(self):
        xi, bench = self._xi_343()
        final, subs = resolve_autosubs(xi, bench, playing_ids=set(range(10, 21)))
        assert subs == []
        assert [r["id"] for r in final] == [r["id"] for r in xi]

    def test_gk_injury_brings_on_the_bench_gk(self):
        xi, bench = self._xi_343()
        final, subs = resolve_autosubs(xi, bench, playing_ids=set(range(11, 21)))
        assert subs == [1]
        assert any(r["id"] == 1 for r in final)
        assert not any(r["id"] == 10 for r in final)

    def test_defender_out_needs_a_defender_back(self):
        """3-4-3 with a DEF out is 2-4-3. Only a DEF sub restores 3 DEF."""
        xi, bench = self._xi_343()
        final, subs = resolve_autosubs(xi, bench, playing_ids=set(range(10, 21)) - {11})
        assert subs == [2], f"expected the DEF sub, got {subs}"
        assert is_valid_xi(_counts(final))

    def test_skips_an_illegal_sub_and_takes_the_next(self):
        """3-4-3, one MID out -> 3-3-3. A FWD sub would make it 3-3-4 (4 FWD
        is illegal), so the resolver must skip him and take the DEF."""
        xi = [_p(10, "GKP"), _p(11, "DEF"), _p(12, "DEF"), _p(13, "DEF"),
              _p(14, "MID"), _p(15, "MID"), _p(16, "MID"), _p(17, "MID"),
              _p(18, "FWD"), _p(19, "FWD"), _p(20, "FWD")]
        # Bench order deliberately puts the FWD first.
        bench = [_p(1, "GKP"), _p(4, "FWD"), _p(2, "DEF")]
        final, subs = resolve_autosubs(xi, bench, playing_ids=set(range(10, 21)) - {14})
        assert 4 not in subs, "a 4th FWD would be an illegal formation"
        assert subs == [2], f"expected the DEF sub, got {subs}"
        assert is_valid_xi(_counts(final))

    def test_mid_out_can_be_covered_by_a_forward(self):
        """3-4-3 with a MID out -> 3-3-3. A FWD sub gives 3-3-4? No: max 3 FWD.
        A DEF sub gives 4-3-3, which is legal."""
        xi = [_p(10, "GKP"), _p(11, "DEF"), _p(12, "DEF"), _p(13, "DEF"),
              _p(14, "MID"), _p(15, "MID"), _p(16, "MID"), _p(17, "MID"),
              _p(18, "FWD"), _p(19, "FWD"), _p(20, "FWD")]
        bench = [_p(1, "GKP"), _p(2, "DEF")]
        final, subs = resolve_autosubs(xi, bench, playing_ids=set(range(10, 21)) - {14})
        assert subs == [2]
        assert is_valid_xi(_counts(final))

    def test_unrepairable_xi_takes_no_illegal_sub(self):
        """Two DEFs out of a 3-4-3 leaves 1 DEF. One bench DEF only gets back
        to 2 — still illegal — so no sub may be made."""
        xi, bench = self._xi_343()
        final, subs = resolve_autosubs(xi, bench,
                                       playing_ids=set(range(10, 21)) - {11, 12})
        assert 2 not in subs, "bringing on one DEF still leaves 2 DEF"
        assert not is_valid_xi(_counts(final)), "the XI really is unrepairable"

    def test_never_plays_more_than_three_outfield_subs(self):
        """FPL allows at most three outfield substitutions per GW.

        With only the goalkeeper playing, no legal 11-man XI exists at all, so
        the resolver must not invent one — it may only ever field up to three
        bench outfielders, and must never produce a squad larger than 11.
        """
        xi, bench = self._xi_343()
        final, subs = resolve_autosubs(xi, bench, playing_ids={10})
        assert len([s for s in subs if s != 1]) <= 3
        assert len(final) <= 11, "autosubs must never pad the XI past 11"

    def test_all_starters_playing_is_a_noop_even_with_empty_bench(self):
        xi, _ = self._xi_343()
        final, subs = resolve_autosubs(xi, [], playing_ids=set(range(10, 21)))
        assert subs == []
        assert len(final) == 11

    def test_bench_gk_not_used_for_an_outfield_injury(self):
        """The Sub GK only ever replaces the starting GK."""
        xi, bench = self._xi_343()
        final, subs = resolve_autosubs(xi, bench, playing_ids=set(range(10, 21)) - {11})
        assert 1 not in subs, "the bench GK must not cover an outfield slot"

    def test_substitution_preserves_xi_size(self):
        xi, bench = self._xi_343()
        for out_id in (11, 12, 13, 14, 18, 10):
            final, _ = resolve_autosubs(
                xi, bench, playing_ids=set(range(10, 21)) - {out_id})
            assert len(final) == 11, f"XI shrank when {out_id} was out"
