"""Chip co-optimisation in solve_milp (Tahap 4).

The chip terms are linearised with one auxiliary binary per player per GW, so
these tests check the LINEARISATION is exact (the auxiliary really equals
play * (s - xi), not just <=), that the once-per-horizon and one-per-GW caps
hold, and that the chip-free solve is untouched.
"""
import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "src")))
from optimizer_engine import solve_milp            # noqa: E402

CHIPS = ("bench_boost", "triple_captain")


def _pool(gw7=None, horizon=1, start_gw=7):
    """Valid 15-man FPL shape: 2 GKP / 5 DEF / 5 MID / 3 FWD, 3 per club."""
    if gw7 is None:
        gw7 = [5.0] * 15
    if not isinstance(gw7[0], list):
        gw7 = [gw7 for _ in range(horizon)]
    pool = pd.DataFrame({
        "element_id": list(range(1, 16)),
        "name": [f"Player{i}" for i in range(1, 16)],
        "position": [1, 1] + [2] * 5 + [3] * 5 + [4] * 3,
        "team": [1, 2, 3, 4, 5] * 3,
        "value": [50] * 15,
    })
    for t in range(horizon):
        pool[f"gw{start_gw + t}"] = gw7[t]
    return pool, pool.copy(), list(pool["element_id"])


def _solve(pool, forecast, squad, horizon=1, start_gw=7, **kw):
    cols = [f"gw{start_gw + t}" for t in range(horizon)]
    return solve_milp(pool=pool, forecast=forecast, budget=1000.0, ft_start=1,
                      horizon=horizon, max_hit_per_gw=1, squad_ids=squad,
                      horizon_cols=cols, time_limit=10, **kw)


class TestChips(unittest.TestCase):

    def test_disabled_is_identical_to_no_arg(self):
        """chips_enabled=False must not move the plan, the objective, or add a
        chip anywhere. This is the regression contract that keeps chip
        co-optimisation strictly opt-in."""
        pool, forecast, squad = _pool()
        _, obj_a, res_a, _ = _solve(pool, forecast, squad)
        _, obj_b, res_b, _ = _solve(pool, forecast, squad,
                                    chips_enabled=False, chip_types=CHIPS)
        self.assertAlmostEqual(obj_a, obj_b, places=9)
        for r in res_a + res_b:
            self.assertIsNone(r["chip"])

    def test_unsupported_chip_type_raises(self):
        pool, forecast, squad = _pool()
        with self.assertRaises(ValueError):
            _solve(pool, forecast, squad, chips_enabled=True,
                   chip_types=("wildcard",))

    def test_triple_captain_adds_exactly_the_captain_points(self):
        """One dominant scorer: TC is worth 30, BB only 4*5 = 20, so TC is the
        pick and the objective must rise by exactly the captain's points."""
        gw = [5.0] * 15
        gw[6] = 30.0                       # element 7, a MID
        pool, forecast, squad = _pool(gw)
        _, obj_off, res_off, _ = _solve(pool, forecast, squad)
        _, obj_on, res_on, _ = _solve(pool, forecast, squad,
                                      chips_enabled=True, chip_types=CHIPS)
        self.assertEqual(res_on[0]["chip"], "triple_captain")
        self.assertEqual(res_off[0]["captain_id"], 7)
        self.assertAlmostEqual(obj_on - obj_off, 30.0, places=6)
        self.assertAlmostEqual(res_on[0]["chip_pts"], 30.0, places=6)

    def test_bench_boost_adds_exactly_the_bench_points(self):
        """All players equal at 10: BB is worth 4*10 = 40 against TC's 10, so
        BB is the pick and the objective rises by the 4 benched players."""
        pool, forecast, squad = _pool([10.0] * 15)
        _, obj_off, res_off, _ = _solve(pool, forecast, squad)
        _, obj_on, res_on, _ = _solve(pool, forecast, squad,
                                      chips_enabled=True, chip_types=CHIPS)
        self.assertEqual(res_on[0]["chip"], "bench_boost")
        bench_ids = [p["id"] for p in res_off[0]["bench_list"]]
        self.assertEqual(len(bench_ids), 4)
        self.assertAlmostEqual(obj_on - obj_off, 40.0, places=6)
        self.assertAlmostEqual(res_on[0]["chip_pts"], 40.0, places=6)

    def test_only_one_chip_per_gw(self):
        """Both chips offered, horizon 1: exactly one may be active."""
        pool, forecast, squad = _pool([10.0] * 15)
        _, _, res, _ = _solve(pool, forecast, squad, chips_enabled=True,
                              chip_types=CHIPS)
        self.assertIn(res[0]["chip"], CHIPS)

    def test_each_chip_at_most_once_across_the_horizon(self):
        """Horizon 3 with both chips: neither may repeat."""
        gw = [10.0] * 15
        pool, forecast, squad = _pool([gw, gw, gw], horizon=3)
        _, _, res, _ = _solve(pool, forecast, squad, horizon=3,
                              chips_enabled=True, chip_types=CHIPS)
        played = [r["chip"] for r in res if r["chip"]]
        self.assertEqual(len(played), len(set(played)),
                         f"a chip was played twice: {played}")

    def test_single_chip_type_can_still_play_its_one_week(self):
        """Offering only BB must still let it fire exactly once."""
        gw = [10.0] * 15
        pool, forecast, squad = _pool([gw, gw], horizon=2)
        _, _, res, _ = _solve(pool, forecast, squad, horizon=2,
                              chips_enabled=True, chip_types=("bench_boost",))
        played = [r["chip"] for r in res if r["chip"]]
        self.assertEqual(played, ["bench_boost"])

    def test_period1_chip_cannot_be_played_after_gw19(self):
        """A horizon crossing GW19 must not park the period-1 allocation in
        GW20. GW20 has the most bench points, so an unguarded solve picks it;
        with chip_deadline_gw=19 the chip must move to GW19 — still played,
        not silently suppressed."""
        zero, rich, richer = [0.0] * 15, [10.0] * 15, [20.0] * 15
        pool, forecast, squad = _pool([zero, rich, richer], horizon=3,
                                      start_gw=18)

        _, _, res_free, _ = _solve(
            pool, forecast, squad, horizon=3, start_gw=18,
            chips_enabled=True, chip_types=("bench_boost",))
        self.assertEqual(res_free[2]["chip"], "bench_boost")

        _, _, res_capped, _ = _solve(
            pool, forecast, squad, horizon=3, start_gw=18,
            chips_enabled=True, chip_types=("bench_boost",),
            chip_deadline_gw=19)
        # Deadline moves the play back to GW19 instead of dropping it.
        self.assertIsNone(res_capped[2]["chip"])
        self.assertEqual(res_capped[1]["chip"], "bench_boost")


if __name__ == "__main__":
    unittest.main()
