"""The injury guard must cover the WHOLE horizon, not just the next gameweek.

Background: `chance_of_playing_next_round` is a statement about ONE gameweek,
and `multi_gw_forecast` applied it to `gw_vectors[next_gw]` only. Every later
column therefore carried a full, undiscounted prediction for a player the API
had already ruled out. Verified live on 2026-10-23: Saka (`i`, "Thigh injury -
Unknown return date", chance_next=0) scored 0.00 for GW8 but 5.26 for GW9 and
was the GW9 vice-captain; 22 players with status i/s/u carried GW9-11
predictions above 0.5.

The API does not publish a per-gameweek probability, so the guard reads what
it can: the club's own "Expected back <date>" note when there is one, and the
player's `status` otherwise. Anything not explicitly ruled out is left alone —
this must not become a second opinion on doubtful players.
"""

import datetime as dt
import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "src")))

import multi_gw_forecast as mgf  # noqa: E402

# GW8 deadline 23 Oct, GW9 31 Oct, GW10 6 Nov — the live 2026-27 calendar.
EVENTS = [
    {"id": 8, "deadline_time": "2026-10-23T17:30:00Z"},
    {"id": 9, "deadline_time": "2026-10-31T11:00:00Z"},
    {"id": 10, "deadline_time": "2026-11-06T18:30:00Z"},
]
GWS = [8, 9, 10]


def _player(pid, status="a", chance=None, news=""):
    return {"id": pid, "web_name": f"P{pid}", "status": status,
            "chance_of_playing_next_round": chance, "news": news}


def _bootstrap(*players):
    return {"events": EVENTS, "elements": list(players)}


class TestParseExpectedReturn(unittest.TestCase):
    def test_parses_the_day_and_month_from_the_news_string(self):
        got = mgf.parse_expected_return(
            "Hamstring injury - Expected back 1 Nov", dt.date(2026, 10, 23))
        self.assertEqual(got, dt.date(2026, 11, 1))

    def test_rolls_into_next_year_when_the_month_has_passed(self):
        """"Expected back 2 Jan" in late October means January of NEXT year.

        The API never includes a year, so reading it literally would place the
        return nine months in the past and make the player available for every
        remaining gameweek — the exact bug, wearing a date.
        """
        got = mgf.parse_expected_return(
            "Knee injury - Expected back 2 Jan", dt.date(2026, 10, 23))
        self.assertEqual(got, dt.date(2027, 1, 2))

    def test_unknown_return_date_yields_none(self):
        self.assertIsNone(mgf.parse_expected_return(
            "Thigh injury - Unknown return date", dt.date(2026, 10, 23)))

    def test_transfer_news_yields_none(self):
        self.assertIsNone(mgf.parse_expected_return(
            "Has joined Juventus on loan for the rest of the season",
            dt.date(2026, 10, 23)))

    def test_parses_a_suspension_end_date(self):
        """Two live players read "Suspended until 31 Oct". A one-match ban
        must not be treated as a season-long absence."""
        got = mgf.parse_expected_return(
            "Suspended until 31 Oct", dt.date(2026, 10, 23))
        self.assertEqual(got, dt.date(2026, 10, 31))


class TestAvailabilityMask(unittest.TestCase):
    def _mask(self, bootstrap):
        return mgf.availability_mask(bootstrap, GWS)

    def test_unknown_return_date_rules_out_the_whole_horizon(self):
        """The Saka case: injured, no return date, so no gameweek is safe."""
        m = self._mask(_bootstrap(
            _player(1, "i", 0, "Thigh injury - Unknown return date")))
        for gw in GWS:
            self.assertEqual(m[gw].get(1), 0.0,
                             f"GW{gw}: undated injury must be ruled out")

    def test_expected_return_date_clears_the_gameweeks_after_it(self):
        """Back 1 Nov: out for GW8 (23 Oct) and GW9 (31 Oct), in for GW10."""
        m = self._mask(_bootstrap(
            _player(1, "i", 0, "Hamstring injury - Expected back 1 Nov")))
        self.assertEqual(m[8].get(1), 0.0)
        self.assertEqual(m[9].get(1), 0.0, "return date is after the GW9 deadline")
        self.assertEqual(m[10].get(1), 1.0, "GW10 deadline (6 Nov) is past 1 Nov")

    def test_return_date_on_the_deadline_day_counts_as_available(self):
        """Expected back 31 Oct vs a 31 Oct 11:00 deadline: he can play."""
        m = self._mask(_bootstrap(
            _player(1, "i", 0, "Thigh injury - Expected back 31 Oct")))
        self.assertEqual(m[9].get(1), 1.0)

    def test_suspension_runs_THROUGH_its_end_date(self):
        """"Suspended until 31 Oct" is the opposite of "back 31 Oct".

        An injury note names the first day the player can play; a suspension
        note names the last match he misses. Same date, opposite meaning — so
        the suspension covers GW9 (deadline 31 Oct) and lifts for GW10.
        """
        m = self._mask(_bootstrap(
            _player(1, "s", 0, "Suspended until 31 Oct")))
        self.assertEqual(m[9].get(1), 0.0, "banned for the 31 Oct fixture")
        self.assertEqual(m[10].get(1), 1.0, "ban served, back for GW10")

    def test_available_player_is_never_ruled_out(self):
        m = self._mask(_bootstrap(_player(1, "a", None, "")))
        for gw in GWS:
            self.assertEqual(m[gw].get(1), 1.0)

    def test_doubtful_player_is_never_ruled_out(self):
        """`d` is a real option; the next-GW multiplier already handles it."""
        m = self._mask(_bootstrap(_player(1, "d", 50, "75% chance of playing")))
        for gw in GWS:
            self.assertEqual(m[gw].get(1), 1.0)

    def test_departed_player_is_ruled_out(self):
        m = self._mask(_bootstrap(
            _player(1, "u", 0, "Has joined Al Hilal permanently")))
        for gw in GWS:
            self.assertEqual(m[gw].get(1), 0.0)

    def test_missing_events_rule_out_the_undated_injury_only(self):
        """No calendar => no way to compare dates, so a dated return is
        treated like an undated one rather than being handed a free pass."""
        bs = _bootstrap(_player(1, "i", 0, "Hamstring injury - Expected back 1 Nov"),
                        _player(2, "a", None, ""))
        bs.pop("events")
        m = mgf.availability_mask(bs, GWS)
        for gw in GWS:
            self.assertEqual(m[gw].get(1), 0.0)
            self.assertEqual(m[gw].get(2), 1.0)


class TestGuardZeroesForecastColumns(unittest.TestCase):
    def test_injured_players_later_gameweeks_are_zeroed(self):
        """The wiring: GW9 and GW10 columns, not just GW8.

        Two players with identical predictions so nothing but the guard can
        separate them.
        """
        gw_vectors = {gw: pd.Series({1: 5.26, 2: 5.26}) for gw in GWS}
        bs = _bootstrap(
            _player(1, "i", 0, "Thigh injury - Unknown return date"),
            _player(2, "a", None, ""))
        out = mgf.apply_availability_guard(gw_vectors, bs, GWS)

        for gw in GWS:
            self.assertEqual(out[gw].get(1), 0.0, f"GW{gw} must be zeroed")
            self.assertAlmostEqual(out[gw].get(2), 5.26)

    def test_guard_leaves_a_negative_prediction_of_a_fit_player_alone(self):
        """Zeroing must key on status, never on the sign of the prediction."""
        gw_vectors = {gw: pd.Series({1: -0.3}) for gw in GWS}
        out = mgf.apply_availability_guard(
            gw_vectors, _bootstrap(_player(1, "a", None, "")), GWS)
        self.assertAlmostEqual(out[9].get(1), -0.3)

    def test_guard_tolerates_a_player_missing_from_the_bootstrap(self):
        """A pool id with no bootstrap entry must default to available."""
        gw_vectors = {gw: pd.Series({99: 4.0}) for gw in GWS}
        out = mgf.apply_availability_guard(
            gw_vectors, _bootstrap(_player(1, "i", 0, "")), GWS)
        self.assertAlmostEqual(out[9].get(99), 4.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
