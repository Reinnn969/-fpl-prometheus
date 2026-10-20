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

    def test_period1_chip_deadline_is_gw19(self):
        """The solver guard and available_chips() must share one boundary."""
        self.assertEqual(chip_planner.chip_deadline_gw(8), 19)
        self.assertEqual(chip_planner.chip_deadline_gw(19), 19)
        self.assertIsNone(chip_planner.chip_deadline_gw(20))
        # None means "unknown GW"; available_chips() treats that as period 1,
        # so the deadline must agree instead of raising TypeError.
        self.assertEqual(chip_planner.chip_deadline_gw(None), 19)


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


class TestChipFetchNonFatal(unittest.TestCase):
    """The non-fatal rule: a chips-API outage must never crash the run, and
    must never be silently read as "no chips burned" (that assumption is what
    re-offered the spent TC). Both call sites fall back to solving WITHOUT
    chips instead of guessing."""

    @staticmethod
    def _forecast():
        ids = list(range(1, 16))
        return pd.DataFrame({
            "element_id": ids,
            "name": [f"P{i}" for i in ids],
            "position": [1, 1] + [2] * 5 + [3] * 5 + [4] * 3,
            "value": [50] * 15,
            "gw8": [5.0] * 15,
        })

    @staticmethod
    def _squad():
        ids = list(range(1, 16))
        return pd.DataFrame({"element_id": ids, "sell_price_m": [5.0] * 15})

    def test_run_chip_planner_returns_none_when_api_down(self):
        fc = self._forecast()
        with mock.patch.object(chip_planner, "load_bootstrap", return_value={}), \
             mock.patch.object(chip_planner, "detect_next_gw", return_value=8), \
             mock.patch.object(chip_planner, "find_forecast",
                               return_value=(fc, "fake.csv")), \
             mock.patch.object(chip_planner, "fetch_squad",
                               return_value=(self._squad(),
                                             {"value_total": 75.0, "bank": 0.0})), \
             mock.patch.object(chip_planner, "build_pool", return_value=fc), \
             mock.patch.object(chip_planner, "fetch_chips_used",
                               side_effect=RuntimeError("API down")), \
             mock.patch.object(chip_planner, "solve_milp") as milp:
            self.assertIsNone(chip_planner.run_chip_planner(
                1, 1, 1, 1, 8, None, print_out=False))
        milp.assert_not_called()

    def test_run_plan_disables_chips_when_api_down(self):
        import transfer_planner
        fc = self._forecast()
        with mock.patch.object(transfer_planner, "load_bootstrap",
                               return_value={"elements": []}), \
             mock.patch.object(transfer_planner, "detect_next_gw",
                               return_value=8), \
             mock.patch.object(transfer_planner, "find_forecast",
                               return_value=(fc, "fake.csv")), \
             mock.patch.object(transfer_planner, "fetch_squad",
                               return_value=(self._squad(),
                                             {"value_total": 75.0, "bank": 0.0})), \
             mock.patch.object(transfer_planner, "solve_milp",
                               return_value=("Optimal", 1.0, [], 0.1)) as milp, \
             mock.patch.object(chip_planner, "fetch_chips_used",
                               side_effect=RuntimeError("API down")):
            res = transfer_planner.run_plan(1, 1, 1, 1, 8, None,
                                            print_out=False, chips_enabled=True)
        self.assertEqual(milp.call_args.kwargs["chip_types"], ())
        self.assertEqual(res["status"], "Optimal")

    def test_run_plan_still_drops_burned_chip(self):
        """Positive control: when the API IS reachable the burned TC (GW7,
        period 1) is excluded from the co-optimised set."""
        import transfer_planner
        fc = self._forecast()
        with mock.patch.object(transfer_planner, "load_bootstrap",
                               return_value={"elements": []}), \
             mock.patch.object(transfer_planner, "detect_next_gw",
                               return_value=8), \
             mock.patch.object(transfer_planner, "find_forecast",
                               return_value=(fc, "fake.csv")), \
             mock.patch.object(transfer_planner, "fetch_squad",
                               return_value=(self._squad(),
                                             {"value_total": 75.0, "bank": 0.0})), \
             mock.patch.object(transfer_planner, "solve_milp",
                               return_value=("Optimal", 1.0, [], 0.1)) as milp:
            transfer_planner.run_plan(
                1, 1, 1, 1, 8, None, print_out=False, chips_enabled=True,
                chips_used={"wildcard": [3], "free_hit": [5],
                            "triple_captain": [7]})
        self.assertEqual(milp.call_args.kwargs["chip_types"], ("bench_boost",))
        self.assertEqual(milp.call_args.kwargs["chip_deadline_gw"], 19)

    def test_chip_advisor_drops_options_past_gw19(self):
        """The weekly report reads chip timing from chip_planner, NOT from
        solve_milp's co-optimised chips. A GW18..GW20 horizon must not offer a
        period-1 chip in GW20."""
        rows = [{"gw": "gw18", "bench_pts": 1.0},
                {"gw": "gw19", "bench_pts": 2.0},
                {"gw": "gw20", "bench_pts": 99.0}]
        best = max(rows, key=lambda r: r["bench_pts"])
        capped, best_capped = chip_planner._cap_period1(rows, best, 19,
                                                        "bench_pts")
        self.assertEqual([r["gw"] for r in capped], ["gw18", "gw19"])
        self.assertEqual(best_capped["gw"], "gw19")

        _, best_p2 = chip_planner._cap_period1(rows, best, None, "bench_pts")
        self.assertEqual(best_p2["gw"], "gw20")

if __name__ == "__main__":
    unittest.main()
