import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "src")))
from optimizer_engine import solve_milp, RISK_MODES     # noqa: E402


def _pool(gw7=None):
    """Valid 15-man FPL shape: 2 GKP / 5 DEF / 5 MID / 3 FWD, 3 per club."""
    pool = pd.DataFrame({
        "element_id": list(range(1, 16)),
        "name": [f"Player{i}" for i in range(1, 16)],
        "position": [1, 1] + [2] * 5 + [3] * 5 + [4] * 3,
        "team": [1, 2, 3, 4, 5] * 3,
        "value": [50] * 15,
        "gw7": gw7 if gw7 is not None else [5.0] * 15,
    })
    return pool, pool.copy(), list(pool["element_id"])


def _solve(pool, forecast, squad, **kw):
    return solve_milp(pool=pool, forecast=forecast, budget=1000.0, ft_start=1,
                      horizon=1, max_hit_per_gw=1, squad_ids=squad,
                      horizon_cols=["gw7"], time_limit=10, **kw)


class TestRiskMode(unittest.TestCase):

    def test_none_is_identical_to_no_arg(self):
        """The regression contract: risk_mode=None must not move the plan or
        the objective. sigma_by_id is deliberately passed to prove it is inert
        without a mode — a stale sigma table can never leak into safe play."""
        pool, forecast, squad = _pool()
        sig = {i: (i % 5) / 5.0 for i in squad}
        _, obj_a, res_a, _ = _solve(pool, forecast, squad)
        _, obj_b, res_b, _ = _solve(pool, forecast, squad,
                                    risk_mode=None, sigma_by_id=sig)
        self.assertAlmostEqual(obj_a, obj_b, places=9)
        self.assertEqual([r["captain"] for r in res_a],
                         [r["captain"] for r in res_b])

    def test_mode_without_sigma_is_inert(self):
        """A mode with no sigma_by_id falls back with a warning, not a
        half-applied tilt."""
        pool, forecast, squad = _pool()
        _, obj_a, res_a, _ = _solve(pool, forecast, squad)
        for mode in RISK_MODES:
            _, obj_b, res_b, _ = _solve(pool, forecast, squad, risk_mode=mode)
            self.assertAlmostEqual(obj_a, obj_b, places=9, msg=mode)
            self.assertEqual([r["captain"] for r in res_a],
                             [r["captain"] for r in res_b], msg=mode)

    def test_unknown_mode_raises(self):
        pool, forecast, squad = _pool()
        with self.assertRaises(ValueError):
            _solve(pool, forecast, squad, risk_mode="yolo")

    def test_chase_hands_the_armband_to_the_higher_sigma(self):
        """Two identical predictions, different sigma. Safe play cannot tell
        them apart; chase must prefer the ceiling. The measured edge is a
        variance edge, so this is the only place the tilt should be visible."""
        pool, forecast, squad = _pool()
        pool.loc[pool.element_id == 8, "gw7"] = 6.0    # both MID, same pred
        pool.loc[pool.element_id == 9, "gw7"] = 6.0
        forecast = pool.copy()
        # Standardised sigma (mean 0, sd 1), as solve_milp expects.
        sig = {i: 0.0 for i in squad}
        sig[8], sig[9] = 1.5, -1.5   # element 8 is the ceiling pick
        _, _, safe, _ = _solve(pool, forecast, squad)
        _, _, risky, _ = _solve(pool, forecast, squad,
                                risk_mode="chase", sigma_by_id=sig)
        self.assertNotEqual(risky[0]["captain"], safe[0]["captain"],
                            "chase must break a dead tie on sigma")
        self.assertEqual(risky[0]["captain"], "Player8",
                         "chase must pick the higher-sigma of the two")

    def test_agresif_tilt_is_smaller_than_chase(self):
        self.assertLess(RISK_MODES["agresif"]["cap_sigma_k"],
                        RISK_MODES["chase"]["cap_sigma_k"])
        self.assertGreater(RISK_MODES["agresif"]["own_scale"],
                           RISK_MODES["chase"]["own_scale"],
                           "the milder mode should keep more of the "
                           "ownership tilt than the all-in one")


if __name__ == "__main__":
    unittest.main()
