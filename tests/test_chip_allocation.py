"""Chip allocation: burned chips must never be re-offered.

Regression for the GW7 incident: the FPL API spells triple captain "3xc",
the old fetch_chips_used only normalised "freehit", so "triple_captain"
stayed absent from chips_used and available_chips happily re-offered the
burned chip. The MILP then played TC again in GW13/14. Normalisation is
the fix; these tests pin it (no live API in tests).
"""
import os
import sys
import unittest
from unittest import mock

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "src")))
import chip_planner  # noqa: E402
from chip_planner import available_chips, fetch_chips_used  # noqa: E402


class TestChipNormalisation(unittest.TestCase):

    def test_api_names_map_to_canonical(self):
        history = {"chips": [
            {"name": "wildcard", "event": 3},
            {"name": "freehit", "event": 5},
            {"name": "3xc", "event": 7},
            {"name": "bboost", "event": 9},
        ], "current": []}
        with mock.patch.object(chip_planner, "fetch_json",
                               return_value=history):
            used = fetch_chips_used(1)
        self.assertEqual(used, {"wildcard": [3], "free_hit": [5],
                                "triple_captain": [7], "bench_boost": [9]})

    def test_burned_3xc_is_not_available_in_period1(self):
        """The incident: '3xc' at GW7 must consume the P1 TC allocation.
        Real state as of GW7: WC@3, FH@5, TC@7 burned -> only BB left."""
        used = {"wildcard": [3], "free_hit": [5], "triple_captain": [7]}
        self.assertEqual(available_chips(used, current_gw=7),
                         ["bench_boost"])

    def test_only_burned_chip_type_is_excluded(self):
        used = {"triple_captain": [7]}
        self.assertEqual(available_chips(used, current_gw=9),
                         ["wildcard", "bench_boost", "free_hit"])

    def test_period2_resets_every_chip(self):
        used = {"wildcard": [3], "free_hit": [5], "triple_captain": [7]}
        self.assertEqual(available_chips(used, current_gw=20),
                         ["wildcard", "bench_boost", "triple_captain",
                          "free_hit"])


class TestSolveMilpChipGuardrail(unittest.TestCase):
    """solve_milp can only model BB/TC — WC/FH must never reach it, because
    the run_plan auto-fetch is the only thing standing between the API and
    the MILP's offered chip types."""

    def test_solve_milp_rejects_unsupported_chip_types(self):
        from optimizer_engine import solve_milp
        pool = pd.DataFrame({
            "element_id": range(1, 16),
            "name": [f"P{i}" for i in range(1, 16)],
            "position": [1, 1] + [2] * 5 + [3] * 5 + [4] * 3,
            "team": [1, 2, 3, 4, 5] * 3,
            "value": [50] * 15,
            "gw7": [5.0] * 15,
        })
        with self.assertRaises(ValueError):
            solve_milp(pool=pool, forecast=pool.copy(), budget=1000.0,
                       ft_start=1, horizon=1, max_hit_per_gw=1,
                       squad_ids=list(range(1, 16)),
                       horizon_cols=["gw7"], time_limit=5,
                       chips_enabled=True, chip_types=("wildcard",))


if __name__ == "__main__":
    unittest.main()
