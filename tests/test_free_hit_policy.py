"""Hit policy: `max_hit_per_gw=None` means UNCONSTRAINED.

Two contracts are pinned here, because both were broken by a silent ceiling:

1. None must mean "no cap". The solver takes a hit whenever the horizon pays
   for it, and never because a manager flag told it to.
2. The big-M in the hit linearisation must scale with the bound in force. The
   old constant BIG_M=10 capped TR[t] - FT[t] at 10 no matter what
   max_hit_per_gw said, so asking for 14 quietly returned 10.

The fixtures use a squad worth 0 against replacements worth 10, so swapping a
whole squad is worth exactly its hit cost and the bound is what decides.
"""
import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "src")))
from optimizer_engine import solve_milp            # noqa: E402

POS = [1, 1] + [2] * 5 + [3] * 5 + [4] * 3


def _pool(horizon=1, start_gw=8):
    """Old squad scores 0.0, replacement squad scores 10.0 (3 per club)."""
    rows = []
    for base, pts, teams in ((1, 0.0, [1, 2, 3, 4, 5] * 3),
                             (16, 10.0, [6, 7, 8, 9, 10] * 3)):
        for k in range(15):
            r = {"element_id": base + k, "name": f"P{base + k}",
                 "position": POS[k], "team": teams[k], "value": 50}
            for t in range(horizon):
                r[f"gw{start_gw + t}"] = pts
            rows.append(r)
    return pd.DataFrame(rows)


def _solve(cap, horizon=1, start_gw=8, **kw):
    pool = _pool(horizon, start_gw)
    cols = [f"gw{start_gw + t}" for t in range(horizon)]
    return solve_milp(pool=pool, forecast=pool.copy(), budget=1000.0,
                      ft_start=1, horizon=horizon, max_hit_per_gw=cap,
                      squad_ids=list(range(1, 16)), horizon_cols=cols,
                      time_limit=30, **kw)


class TestFreeHitPolicy(unittest.TestCase):

    def test_none_is_unconstrained(self):
        """None must allow more extra transfers than the old big-M of 10.

        Bench Boost is on so all 15 players score and swapping the whole squad
        is worth 14 hits — a bound the old big-M could not express.
        """
        status, obj, res, _ = _solve(None, chips_enabled=True,
                                     chip_types=("bench_boost",))
        self.assertEqual(status, "Optimal")
        # 15 replacements, 1 free transfer -> 14 paid transfers.
        self.assertEqual(res[0]["n_transfers"], 15)
        self.assertEqual(res[0]["hit_cost"], 56.0)

    def test_none_matches_explicit_high_cap(self):
        """A free run must reach the same optimum as a permissive explicit cap."""
        _, obj_free, res_free, _ = _solve(None, chips_enabled=True,
                                          chip_types=("bench_boost",))
        _, obj_cap, res_cap, _ = _solve(20, chips_enabled=True,
                                        chip_types=("bench_boost",))
        self.assertAlmostEqual(obj_free, obj_cap, places=6)
        self.assertEqual(res_free[0]["n_transfers"], res_cap[0]["n_transfers"])

    def test_cap_above_ten_is_not_truncated(self):
        """Regression: BIG_M=10 used to cap a 14-transfer plan at 10.

        With Bench Boost all 15 players score, so swapping the whole squad is
        worth 14 hits. Asking for 14 must actually deliver 14.
        """
        _, obj, res, _ = _solve(14, chips_enabled=True,
                                chip_types=("bench_boost",))
        r = res[0]
        self.assertEqual(r["chip"], "bench_boost")
        self.assertEqual(r["n_transfers"], 15)
        self.assertEqual(r["hit_cost"], 56.0)

    def test_zero_cap_still_forbids_hits(self):
        """The manual override must keep working as a real constraint."""
        status, obj, res, _ = _solve(0)
        self.assertEqual(status, "Optimal")
        self.assertEqual(res[0]["hit_cost"], 0.0)
        self.assertEqual(res[0]["n_transfers"], 1)


if __name__ == "__main__":
    unittest.main()
