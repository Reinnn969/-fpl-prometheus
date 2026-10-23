"""Tests that the bench ORDER is actually used by the plan/lineup output.

`bench_order.py` can be perfect and still be dead code if `optimizer_engine` and
`lineup_optimizer` keep their own `(position, -pred)` sort. These tests pin the
wiring at the boundary the user actually sees: `bench_list` in the result dict.
"""

import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "src")))

from optimizer_engine import solve_milp


def _pool_with_bench_contrast():
    """A legal 15 where the BEST bench player is a FWD and the worst is a DEF.

    Under the old (position, -pred) sort the DEF always came first, which is
    exactly the bug: a defender who will not play sitting ahead of a forward
    who will.
    """
    pool = pd.DataFrame({
        "element_id": list(range(1, 16)),
        "name": [f"Player{i}" for i in range(1, 16)],
        "position": [1, 1] + [2] * 5 + [3] * 5 + [4] * 3,
        "team": [1, 2, 3, 4, 5] * 3,
        "value": [50] * 15,
    })
    # The XI will be the 11 highest gw7 scores. Give the 4 lowest scores to
    # one of each position so the bench is GKP/DEF/MID/FWD.
    scores = [0.0] * 15
    for idx in range(15):
        scores[idx] = 10.0 - idx * 0.1
    pool["gw7"] = scores
    return pool


class TestBenchOrderWiring(unittest.TestCase):

    def test_bench_list_is_gk_first_then_by_playing_probability(self):
        """`bench_list` must not be ordered by position after the GK."""
        pool = _pool_with_bench_contrast()
        forecast = pool.copy()
        squad = list(pool["element_id"])
        # element 1 (GKP) is out of the XI; among the outfield bench, give the
        # FWD the highest xM and the DEF the lowest.
        xm = {i: 90.0 for i in squad}
        xm[1] = 90.0
        # Identify the bench by running once, then re-run with xM shaped so the
        # FWD is clearly the most likely to play.
        _, _, base, _ = solve_milp(
            pool=pool, forecast=forecast, budget=1000.0, ft_start=1,
            horizon=1, max_hit_per_gw=1, squad_ids=squad,
            horizon_cols=["gw7"], time_limit=10)
        bench_ids = [r["id"] for r in base[0]["bench_list"]]
        self.assertEqual(len(bench_ids), 4)
        # Shape xM so the bench FWD is likeliest and the bench DEF least.
        for r in base[0]["bench_list"]:
            if r["pos"] == "FWD":
                xm[r["id"]] = 95.0
            elif r["pos"] == "DEF":
                xm[r["id"]] = 5.0
        _, _, res, _ = solve_milp(
            pool=pool, forecast=forecast, budget=1000.0, ft_start=1,
            horizon=1, max_hit_per_gw=1, squad_ids=squad,
            horizon_cols=["gw7"], time_limit=10, xM_dict=xm)
        ordered = res[0]["bench_list"]
        self.assertEqual(ordered[0]["pos"], "GKP", "Sub GK must be first")
        self.assertEqual(ordered[1]["pos"], "FWD",
                         "the most likely to play must be Sub 1")

    def test_bench_list_entries_carry_p_play(self):
        """The renderer needs the probability to show it; a missing key would
        silently fall back to the old ordering."""
        pool = _pool_with_bench_contrast()
        squad = list(pool["element_id"])
        xm = {i: 90.0 for i in squad}
        _, _, res, _ = solve_milp(
            pool=pool, forecast=pool.copy(), budget=1000.0, ft_start=1,
            horizon=1, max_hit_per_gw=1, squad_ids=squad,
            horizon_cols=["gw7"], time_limit=10, xM_dict=xm)
        for r in res[0]["bench_list"]:
            self.assertIn("p_play", r)


if __name__ == "__main__":
    unittest.main()
