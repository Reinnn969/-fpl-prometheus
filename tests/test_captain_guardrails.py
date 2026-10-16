import sys
import os
import unittest
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from optimizer_engine import solve_milp

class TestCaptainGuardrails(unittest.TestCase):
    def test_captain_guardrails(self):
        # 15 players matching valid FPL squad structure: 2 GKP, 5 DEF, 5 MID, 3 FWD
        # Distributed across 5 teams (3 players each) to respect max 3 per club constraint
        pool = pd.DataFrame({
            "element_id": list(range(1, 16)),
            "name": [f"Player{i}" for i in range(1, 16)],
            "position": [1, 1] + [2]*5 + [3]*5 + [4]*3,
            "team": [1, 2, 3, 4, 5] * 3,
            "value": [50]*15,
            "gw7": [2.0, 15.0, 10.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0]
        })

        forecast = pool.copy()
        squad_ids = list(pool["element_id"])

        xm_dict = {i: 90 for i in squad_ids}
        xm_dict[2] = 30  # Player 2 has high points (15.0) but low xM (< 60)

        status_dict = {i: 'a' for i in squad_ids}
        status_dict[2] = 'd'  # Player 2 is doubtful

        status, obj, results, solve_time = solve_milp(
            pool=pool,
            forecast=forecast,
            budget=1000.0,
            ft_start=1,
            horizon=1,
            max_hit_per_gw=1,
            squad_ids=squad_ids,
            horizon_cols=["gw7"],
            time_limit=10,
            xM_dict=xm_dict,
            status_dict=status_dict
        )

        self.assertIn(status, ("Optimal", "Feasible"))
        captain_name = results[0]["captain"]
        self.assertNotEqual(captain_name, "Player2", "Player 2 should not be captain due to guardrails!")

if __name__ == "__main__":
    unittest.main()
