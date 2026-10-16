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

    def test_captain_stability_weight_prefers_price_and_ownership(self):
        # Player2 out-scores Player3 slightly, but is a cheap, barely-owned asset.
        # Player3 is a premium, widely-owned one. The stability weight must be
        # what flips this, since expected minutes are equal for both.
        pool = pd.DataFrame({
            "element_id": list(range(1, 16)),
            "name": [f"Player{i}" for i in range(1, 16)],
            "position": [1, 1] + [2]*5 + [3]*5 + [4]*3,
            "team": [1, 2, 3, 4, 5] * 3,
            "value": [40]*15,
            "gw7": [1.0]*15,
        })
        pool.loc[pool["element_id"] == 2, ["gw7", "value"]] = [10.5, 45]   # 4.5m, punt
        pool.loc[pool["element_id"] == 3, ["gw7", "value"]] = [10.0, 130]  # 13.0m, premium

        forecast = pool.copy()
        squad_ids = list(pool["element_id"])

        xm_dict = {i: 90 for i in squad_ids}
        status_dict = {i: "a" for i in squad_ids}
        own_dict = {i: 0.2 for i in squad_ids}
        own_dict[3] = 45.0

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
            status_dict=status_dict,
            own_dict=own_dict,
        )

        self.assertIn(status, ("Optimal", "Feasible"))
        self.assertEqual(
            results[0]["captain"], "Player3",
            "The premium, widely-owned asset should outrank a marginally "
            "higher-scoring punt once stability is weighted in.")

    def test_stability_weight_reacts_to_ownership_alone(self):
        # Same price for both, so only the ownership component of the weight
        # can flip this. Guards against the weight silently dropping ownership.
        pool = pd.DataFrame({
            "element_id": list(range(1, 16)),
            "name": [f"Player{i}" for i in range(1, 16)],
            "position": [1, 1] + [2]*5 + [3]*5 + [4]*3,
            "team": [1, 2, 3, 4, 5] * 3,
            "value": [100]*15,  # everyone 10.0m — price component is neutral
            "gw7": [1.0]*15,
        })
        pool.loc[pool["element_id"] == 2, "gw7"] = 10.5  # punt, almost nobody owns
        pool.loc[pool["element_id"] == 3, "gw7"] = 10.0  # premium pick, widely owned

        forecast = pool.copy()
        squad_ids = list(pool["element_id"])

        xm_dict = {i: 90 for i in squad_ids}
        status_dict = {i: "a" for i in squad_ids}
        own_dict = {i: 0.2 for i in squad_ids}
        own_dict[3] = 45.0  # the only difference between Player2 and Player3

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
            status_dict=status_dict,
            own_dict=own_dict,
        )

        self.assertIn(status, ("Optimal", "Feasible"))
        self.assertEqual(
            results[0]["captain"], "Player3",
            "With prices equal, ownership alone must be enough to prefer the "
            "widely-owned asset over the marginally higher-scoring punt.")

    def test_all_ineligible_pool_still_produces_a_plan(self):
        # Degenerate but real: a squad where nobody clears the guardrails (all
        # doubtful, or all with xM < 60). The MILP must still return a plan
        # with some captain rather than collapsing to Infeasible and losing
        # the whole transfer recommendation over the armband.
        pool = pd.DataFrame({
            "element_id": list(range(1, 16)),
            "name": [f"Player{i}" for i in range(1, 16)],
            "position": [1, 1] + [2]*5 + [3]*5 + [4]*3,
            "team": [1, 2, 3, 4, 5] * 3,
            "value": [50]*15,
            "gw7": [5.0]*15,
        })
        pool.loc[pool["element_id"] == 1, "gw7"] = 9.0  # best of a bad bunch

        forecast = pool.copy()
        squad_ids = list(pool["element_id"])

        status_dict = {i: "d" for i in squad_ids}  # nobody is 'a'
        xm_dict = {i: 30 for i in squad_ids}       # and nobody clears xM 60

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
            status_dict=status_dict,
        )

        self.assertIn(status, ("Optimal", "Feasible"),
                      "Guardrails must never make the plan infeasible on their own.")
        self.assertEqual(len(results), 1, "A plan must still be produced.")
        self.assertIn(results[0]["captain"], list(pool["name"]),
                      "Some captain must be named even when guardrails exclude everyone.")

    def test_stability_weight_is_opt_in(self):
        # Chip/wildcard solvers pass no guardrail dicts and must keep the old
        # unweighted behaviour: the raw highest scorer takes the armband even
        # when it is the cheap asset.
        pool = pd.DataFrame({
            "element_id": list(range(1, 16)),
            "name": [f"Player{i}" for i in range(1, 16)],
            "position": [1, 1] + [2]*5 + [3]*5 + [4]*3,
            "team": [1, 2, 3, 4, 5] * 3,
            "value": [40]*15,
            "gw7": [1.0]*15,
        })
        pool.loc[pool["element_id"] == 2, ["gw7", "value"]] = [10.5, 45]
        pool.loc[pool["element_id"] == 3, ["gw7", "value"]] = [10.0, 130]

        forecast = pool.copy()
        squad_ids = list(pool["element_id"])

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
        )

        self.assertIn(status, ("Optimal", "Feasible"))
        self.assertEqual(
            results[0]["captain"], "Player2",
            "Without guardrail data the weight must stay neutral (1.0), so "
            "the raw top scorer keeps the armband.")


if __name__ == "__main__":
    unittest.main()
