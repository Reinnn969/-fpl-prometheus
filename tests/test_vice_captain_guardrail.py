"""The vice-captain must be someone who can actually play.

`vc_id` was `next((i for i in sorted_xi if i != cap_id), None)` — the second
highest scorer in the XI, with no reference to availability. The captain has
guardrails (`_clears_guardrails` blocks xM < 60 and status != 'a'); the VC has
none. So the armband's automatic fallback could land on the one player the
captain guardrails had just rejected.

The injury-horizon guard does not cover this: a `d` player keeps his full
prediction (only the NEXT gameweek is discounted by chance_of_playing), so a
doubtful 50/50 starter can sit second in the XI on merit and inherit the
armband the moment the captain is rested.
"""
import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "src")))

from optimizer_engine import solve_milp  # noqa: E402


def _pool(points):
    """15 players in a legal FPL shape: 2 GKP, 5 DEF, 5 MID, 3 FWD."""
    ids = list(range(1, 16))
    return pd.DataFrame({
        "element_id": ids,
        "name": [f"Player{i}" for i in ids],
        "position": [1, 1] + [2] * 5 + [3] * 5 + [4] * 3,
        "team": [1, 2, 3, 4, 5] * 3,
        "value": [50] * 15,
        "gw7": points,
    })


class TestViceCaptainGuardrail(unittest.TestCase):
    def test_doubtful_second_highest_scorer_is_not_vice_captain(self):
        pts = [5.0] * 15
        pts[2] = 10.5   # Player3 — eligible, takes the armband
        pts[3] = 10.0   # Player4 — doubtful, second highest, must NOT be VC
        pool = _pool(pts)

        squad_ids = list(pool["element_id"])
        xm_dict = {i: 90 for i in squad_ids}
        xm_dict[4] = 30          # doubtful: would fail the captain guardrail
        status_dict = {i: "a" for i in squad_ids}
        status_dict[4] = "d"

        status, _, results, _ = solve_milp(
            pool=pool, forecast=pool.copy(), budget=1000.0, ft_start=1,
            horizon=1, max_hit_per_gw=1, squad_ids=squad_ids,
            horizon_cols=["gw7"], time_limit=10,
            xM_dict=xm_dict, status_dict=status_dict)

        self.assertIn(status, ("Optimal", "Feasible"))
        self.assertEqual(results[0]["captain"], "Player3")
        self.assertNotEqual(
            results[0]["vice_captain"], "Player4",
            "a player the captain guardrail rejects cannot be the fallback "
            "armband holder")

    def test_vice_captain_is_still_named_when_nobody_is_eligible(self):
        """Degenerate squad: guardrails must degrade, not raise.

        If every XI player is doubtful, the VC still has to be *someone* —
        the same graceful-degradation rule the captain follows.
        """
        pts = [5.0] * 15
        pts[2] = 10.5
        pts[3] = 10.0
        pool = _pool(pts)

        squad_ids = list(pool["element_id"])
        status_dict = {i: "d" for i in squad_ids}
        xm_dict = {i: 30 for i in squad_ids}

        status, _, results, _ = solve_milp(
            pool=pool, forecast=pool.copy(), budget=1000.0, ft_start=1,
            horizon=1, max_hit_per_gw=1, squad_ids=squad_ids,
            horizon_cols=["gw7"], time_limit=10,
            xM_dict=xm_dict, status_dict=status_dict)

        self.assertIn(status, ("Optimal", "Feasible"))
        self.assertIn(results[0]["vice_captain"],
                      [f"Player{i}" for i in range(1, 16)])

    def test_without_guardrail_data_the_vice_captain_is_unchanged(self):
        """Chip/wildcard paths pass no dicts and must keep the old behaviour."""
        pts = [5.0] * 15
        pts[2] = 10.5
        pts[3] = 10.0
        pool = _pool(pts)

        status, _, results, _ = solve_milp(
            pool=pool, forecast=pool.copy(), budget=1000.0, ft_start=1,
            horizon=1, max_hit_per_gw=1, squad_ids=list(pool["element_id"]),
            horizon_cols=["gw7"], time_limit=10)

        self.assertIn(status, ("Optimal", "Feasible"))
        self.assertEqual(results[0]["captain"], "Player3")
        self.assertEqual(results[0]["vice_captain"], "Player4")


if __name__ == "__main__":
    unittest.main(verbosity=2)
