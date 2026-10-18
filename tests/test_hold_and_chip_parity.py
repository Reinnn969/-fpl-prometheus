"""Chip estimates must describe the plan the report actually prints.

Regression for the bug where chip_planner.run_chip_planner called solve_milp
without sell_price_by_id / bank / the guardrail dicts, so it solved a DIFFERENT
plan than run_plan — the Bench Boost bench in the export named players who were
not the plan's bench (and the numbers moved run-to-run). Both entry points must
now agree on the plan, and `no_sell_ids` must hold.
"""
import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "src")))
from optimizer_engine import solve_milp            # noqa: E402
from transfer_planner import build_guardrail_dicts  # noqa: E402


def _pool(horizon=2, gw_pts=None, n_extra_def=0):
    """Valid 15-man FPL shape: 2 GKP / 5 DEF / 5 MID / 3 FWD, 3 per club.

    `n_extra_def` appends buyable DEFs on fresh clubs (6, 7, 8...) so a sell is
    actually possible — with a pool equal to the squad there is nobody to sign
    and every transfer is trivially blocked.
    """
    shape = [1, 1] + [2] * 5 + [3] * 5 + [4] * 3
    n = 15 + n_extra_def
    if gw_pts is None:
        gw_pts = [[5.0] * n for _ in range(horizon)]
    pool = pd.DataFrame({
        "element_id": list(range(1, n + 1)),
        "name": [f"Player{i}" for i in range(1, n + 1)],
        "position": shape + [2] * n_extra_def,
        "team": [1, 2, 3, 4, 5] * 3 + list(range(6, 6 + n_extra_def)),
        "value": [50] * n,
    })
    for t in range(horizon):
        pool[f"gw{7 + t}"] = gw_pts[t]
    return pool


class TestNoSellLock(unittest.TestCase):

    def test_locked_player_is_never_sold(self):
        # Player4 is the worst DEF by a mile: without the lock the solver sells
        # them at t=0; with it they must stay for the whole horizon.
        pts = [[5.0] * 17, [5.0] * 17]
        for t in range(2):
            pts[t][3] = 0.0          # Player4 (element_id 4) is the dud
            pts[t][15] = 9.0         # buyable replacement DEF
        pool = _pool(2, pts, n_extra_def=2)
        squad = list(pool["element_id"])
        cols = ["gw7", "gw8"]

        status, _, results, _ = solve_milp(
            pool=pool, forecast=pool, budget=1000.0, ft_start=1, horizon=2,
            max_hit_per_gw=1, squad_ids=squad, horizon_cols=cols, time_limit=10)
        self.assertIn(status, ("Optimal", "Feasible"))
        baseline_sales = [n for r in results for _, n in r["transfers_out"]]
        self.assertIn("Player4", baseline_sales,
                      "precondition: unlocked solve should sell the dud")

        status, _, results, _ = solve_milp(
            pool=pool, forecast=pool, budget=1000.0, ft_start=1, horizon=2,
            max_hit_per_gw=1, squad_ids=squad, horizon_cols=cols, time_limit=10,
            no_sell_ids=[4])
        self.assertIn(status, ("Optimal", "Feasible"))
        for r in results:
            self.assertNotIn(4, [i for i, _ in r["transfers_out"]])
            self.assertIn(4, r["squad"])

    def test_no_sell_ids_ignores_unknown_ids(self):
        pool = _pool(1)
        squad = list(pool["element_id"])
        status, _, _, _ = solve_milp(
            pool=pool, forecast=pool, budget=1000.0, ft_start=1, horizon=1,
            max_hit_per_gw=1, squad_ids=squad, horizon_cols=["gw7"],
            time_limit=10, no_sell_ids=[999, 1000])
        self.assertIn(status, ("Optimal", "Feasible"))


class TestGuardrailDictsShared(unittest.TestCase):
    """run_plan and chip_planner must build the SAME guardrail dicts, else the
    chip advisor scores a lineup the report never prints."""

    def test_overrides_and_ownership_are_applied(self):
        bootstrap = {
            "elements": [
                {"id": 1, "web_name": "Haaland", "status": "a",
                 "chance_of_playing_this_round": None,
                 "selected_by_percent": "42.0"},
                {"id": 2, "web_name": "De Cuyper", "status": "d",
                 "chance_of_playing_this_round": 25,
                 "selected_by_percent": None},
            ]
        }
        xm, status, own = build_guardrail_dicts(bootstrap)
        # overrides.json pins haaland to xM 90 / fit and "de cuyper" to xM 90.
        self.assertEqual(xm[1], 90.0)
        self.assertEqual(status[1], "a")
        self.assertEqual(own[1], 42.0)
        self.assertEqual(xm[2], 90.0, "overrides.json pins 'de cuyper' xM=90")
        self.assertEqual(own[2], 0.0, "missing ownership must degrade to 0.0")

    def test_returned_dicts_cover_every_element(self):
        bootstrap = {"elements": [
            {"id": i, "web_name": f"P{i}", "status": "a",
             "chance_of_playing_this_round": 100,
             "selected_by_percent": "1.0"} for i in range(1, 6)]}
        xm, status, own = build_guardrail_dicts(bootstrap)
        for d in (xm, status, own):
            self.assertEqual(set(d), {1, 2, 3, 4, 5})


if __name__ == "__main__":
    unittest.main()
