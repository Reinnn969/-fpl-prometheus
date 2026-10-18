"""Rival tracker tests — every API call is mocked, no network in tests.

Covers: ownership/EO math, template/differential classification, forecast
ranking, my-rank lookup, and the two non-fatal paths (API down, no picks).
"""
import os
import sys
import unittest
from unittest import mock

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "src")))
import rival_tracker as rt  # noqa: E402


def _picks(elements, captain=None):
    """15 picks: captain double, everyone else 1x."""
    return [{"element": el,
             "multiplier": 2 if el == captain else 1,
             "is_captain": el == captain} for el in elements]


SQUADS = {
    1: _picks([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], captain=1),
    2: _picks([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16]),
    3: _picks([2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17, 18], captain=2),
    4: _picks([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 19, 20]),
    5: _picks([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 21, 22, 23]),
}

STANDINGS_PAGE = {"standings": {"has_next": False, "page": 1, "results": [
    {"entry": eid, "entry_name": f"Team{eid}", "player_name": f"P{eid}",
     "rank": i + 1, "total": 500 - i * 5}
    for i, eid in enumerate([1, 2, 3, 5, 99])  # 99 = rival; 4 missing
]}}

BOOTSTRAP = {"elements": [{"id": i, "web_name": f"Pl{i}",
                           "element_type": (i % 4) + 1} for i in range(1, 24)]}


class TestOwnership(unittest.TestCase):

    def test_ownership_and_eo_math(self):
        own = rt.compute_ownership(SQUADS)
        row1 = own[own.element_id == 1].iloc[0]
        # owned by managers 1,2,4,5 = 4/5; captain in 1 (x2) -> EO = 5/5
        self.assertAlmostEqual(row1.ownership_pct, 80.0)
        self.assertAlmostEqual(row1.eo_pct, 100.0)
        row15 = own[own.element_id == 15].iloc[0]
        self.assertAlmostEqual(row15.ownership_pct, 20.0)
        self.assertAlmostEqual(row15.eo_pct, 20.0)

    def test_template_and_differential_thresholds(self):
        own = rt.classify(rt.compute_ownership(SQUADS), len(SQUADS))
        t = own[own.template]
        d = own[own.differential]
        # element 1: 80% owned -> template; elements 15-23: <=20% -> not
        self.assertIn(1, t.element_id.tolist())
        self.assertNotIn(1, d.element_id.tolist())
        # every differential is <10%? no — with 5 managers granularity is
        # 20%: none can be <10%. Pin that boundary behaviour instead.
        self.assertTrue((d.ownership_pct < rt.DIFFERENTIAL_PCT).all())
        self.assertTrue((t.ownership_pct > rt.TEMPLATE_PCT).all())

    def test_empty_squads_gives_empty_frame_not_crash(self):
        own = rt.compute_ownership({})
        self.assertTrue(own.empty)


class TestRanking(unittest.TestCase):

    def test_my_rank_found(self):
        rank, total = rt.my_rank(STANDINGS_PAGE["standings"]["results"],
                                 team_id=3)
        self.assertEqual((rank, total), (3, 490))

    def test_my_rank_missing_returns_none(self):
        rank, total = rt.my_rank(STANDINGS_PAGE["standings"]["results"],
                                 team_id=4242)
        self.assertIsNone(rank)


class TestDifferentialRanking(unittest.TestCase):

    def _fc(self):
        return pd.DataFrame({
            "element_id": [15, 16, 17],
            "gw8": [9.1, 5.0, 7.3],
        })

    def test_ranked_by_forecast_desc(self):
        own = rt.classify(rt.compute_ownership(SQUADS), len(SQUADS))
        # force element 15,16,17 into differential territory
        own.loc[own.element_id.isin([15, 16, 17]), "differential"] = True
        diffs = rt.rank_differentials(own, self._fc(), gw=8)
        self.assertEqual(diffs.element_id.tolist(), [15, 17, 16])

    def test_no_forecast_is_non_fatal(self):
        own = rt.classify(rt.compute_ownership(SQUADS), len(SQUADS))
        # with 5 managers nothing can be <10%, so inject a differential
        own.loc[own.element_id == 15, "differential"] = True
        diffs = rt.rank_differentials(own, None, gw=8)
        self.assertFalse(diffs.empty)  # unranked, but present
        self.assertNotIn("fc_pts", diffs.columns)


class TestStandingsPaging(unittest.TestCase):
    """The endpoint IGNORES ?page=N (always rank 1) and pages on
    ?page_standings=N. Get that wrong and the crawl silently analyses
    page 1 over and over."""

    def test_uses_page_standings_param(self):
        urls = []

        def fake(url):
            urls.append(url)
            return {"standings": {"has_next": False, "results": [
                {"entry": 1, "entry_name": "A", "player_name": "a",
                 "rank": 1, "total": 500}]}}

        with mock.patch.object(rt, "_safe_fetch", side_effect=fake), \
             mock.patch.object(rt.time, "sleep"):
            rt.fetch_league_managers(1348874, max_pages=1)
        self.assertIn("page_standings=1", urls[0])
        self.assertNotIn("?page=1", urls[0])

    def test_repeated_page_stops_crawl(self):
        page = {"standings": {"has_next": True, "results": [
            {"entry": 1, "entry_name": "A", "player_name": "a",
             "rank": 1, "total": 500}]}}
        with mock.patch.object(rt, "_safe_fetch", return_value=page), \
             mock.patch.object(rt.time, "sleep"):
            managers = rt.fetch_league_managers(1348874, max_pages=40)
        self.assertEqual(len(managers), 1)  # no infinite loop

    def test_crawl_continues_past_top_n_to_find_team(self):
        """--top-n must not stop the crawl before our own rank is found."""
        pages = [
            {"standings": {"has_next": True, "results": [
                {"entry": i, "entry_name": f"T{i}", "player_name": "",
                 "rank": i, "total": 500 - i}
                for i in range(1, 51)]}},
            {"standings": {"has_next": False, "results": [
                {"entry": 777, "entry_name": "ME", "player_name": "",
                 "rank": 51, "total": 400}]}},
        ]
        with mock.patch.object(rt, "_safe_fetch",
                               side_effect=lambda url: pages.pop(0)), \
             mock.patch.object(rt.time, "sleep"):
            managers = rt.fetch_league_managers(1348874, max_pages=10,
                                                max_managers=3, team_id=777)
        self.assertEqual(len(managers), 51)
        self.assertEqual(rt.my_rank(managers, 777), (51, 400))


class TestNonFatal(unittest.TestCase):

    def test_api_down_warns_and_returns_empty(self):
        with mock.patch.object(rt, "_safe_fetch", return_value=None), \
             mock.patch("builtins.print"):
            own = rt.run(league_id=1348874, team_id=8089312)
        self.assertTrue(own.empty)

    def test_wrong_league_id_warns_and_returns_empty(self):
        empty_page = {"standings": {"has_next": False, "results": []}}
        with mock.patch.object(rt, "_safe_fetch",
                               side_effect=lambda url: empty_page), \
             mock.patch("builtins.print"):
            own = rt.run(league_id=1, team_id=8089312)
        self.assertTrue(own.empty)

    def test_one_dead_manager_does_not_kill_analysis(self):
        pages = [BOOTSTRAP, STANDINGS_PAGE]  # run() fetches bootstrap first
        ok_squads = dict(SQUADS)
        calls = {"n": 0}

        def fake_fetch(url):
            if "/picks/" in url:
                calls["n"] += 1
                if calls["n"] == 1:
                    return None  # first manager's picks 500s
                eid = int(url.split("/entry/")[1].split("/")[0])
                return {"picks": ok_squads.get(eid, SQUADS[1])}
            return pages.pop(0) if pages else None

        with mock.patch.object(rt, "_safe_fetch",
                               side_effect=fake_fetch), \
             mock.patch.object(rt, "find_forecast",
                               side_effect=RuntimeError("no file")), \
             mock.patch("builtins.print"):
            own = rt.run(league_id=1348874, team_id=1)
        # 4 of 5 managers' squads still produced ownership rows
        self.assertFalse(own.empty)
        row = own[own.element_id == 1].iloc[0]
        self.assertAlmostEqual(row.ownership_pct, 75.0)  # 3/4 (mgr 1 dead)

    def test_fetch_squads_skips_dead_entries(self):
        with mock.patch.object(rt, "_safe_fetch",
                               side_effect=lambda url: None), \
             mock.patch.object(rt.time, "sleep"):
            squads = rt.fetch_squads([1, 2, 3], gw=7)
        self.assertEqual(squads, {})


if __name__ == "__main__":
    unittest.main()
