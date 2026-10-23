"""Tests that the MILP PRICES IN future price movement.

The solver used to treat every player's price as a constant across the horizon.
That lets it promise a purchase in three gameweeks that the manager will not be
able to afford when the time comes, because the target has risen in the
meantime. These tests pin the three behaviours that matter:

  * no price data at all -> the plan is BIT-IDENTICAL to before (a stale or
    empty table can never change a plan)
  * a target predicted to RISE is bought now; the one predicted to FALL is
    deferred, because deferring makes it cheaper
  * a player you already own does not mint cash when he rises — FPL pays only a
    fraction of the profit on a sale, so drifting the SELL price would let the
    solver buy-and-hold to fund itself out of thin air

Scenario used by the ordering test (two-gameweek horizon, 5.0m squad, 0 bank,
one transfer per GW so each purchase must be funded by a sale):

    R (id 16) rises +0.5m/GW and scores 40 / 40
    F (id 17) falls -0.5m/GW and scores 45 / 40

Without prices both orders are affordable and F-first wins on points, so the
plan buys F then R (objective 210).
With prices F-first is dead: at t=1 R costs 5.5m but the squad only has the
5.0m from the sale. R-first locks him in at 5.0m and then buys the cheaper F
for 4.5m, so the plan flips to R then F (objective 200). The 10-point drop is
the price of the rise, and it is exactly what "budget gets eroded" means.
"""

import os
import sys
import unittest

import pandas as pd
from unittest import mock

sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "src")))

from optimizer_engine import solve_milp          # noqa: E402


def _pool():
    """Legal 15 (2/5/5/3, 3 per club) at 5.0m, plus two targets (16, 17)."""
    rows = []
    teams = [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5]
    positions = [1, 1] + [2] * 5 + [3] * 5 + [4] * 3
    for idx, (pos, team) in enumerate(zip(positions, teams), start=1):
        rows.append({"element_id": idx, "name": f"Player{idx}",
                     "position": pos, "team": team, "value": 50})
    # Targets: one MID each, in clubs of their own so the 3-per-club cap is
    # untouched. R rises, F falls.
    rows.append({"element_id": 16, "name": "Riser", "position": 3,
                 "team": 6, "value": 50})
    rows.append({"element_id": 17, "name": "Faller", "position": 3,
                 "team": 7, "value": 50})
    return pd.DataFrame(rows)


def _forecast(pool, gw7=None, gw8=None):
    fc = pool.copy()
    fc["gw7"] = 0.0
    fc["gw8"] = 0.0
    if gw7:
        for eid, pts in gw7.items():
            fc.loc[fc.element_id == eid, "gw7"] = pts
    if gw8:
        for eid, pts in gw8.items():
            fc.loc[fc.element_id == eid, "gw8"] = pts
    return fc


def _solve(pool, forecast, **kw):
    """One transfer per GW (max_hit_per_gw=0) and an empty bank, so the order
    of the two purchases is decided by affordability alone."""
    squad = list(range(1, 16))
    return solve_milp(pool=pool, forecast=forecast, budget=100.0, ft_start=1,
                      horizon=2, max_hit_per_gw=0, squad_ids=squad,
                      horizon_cols=["gw7", "gw8"], time_limit=10,
                      bank=0.0, **kw)


def _bought(res, t):
    return [eid for eid, _ in res[t]["transfers_in"]]


class TestNoPriceDataIsInert(unittest.TestCase):

    def test_absent_table_changes_nothing(self):
        """An empty/absent table must leave the plan and objective untouched."""
        pool = _pool()
        fc = _forecast(pool, gw7={16: 40.0, 17: 45.0}, gw8={16: 40.0, 17: 40.0})
        _, obj_a, res_a, _ = _solve(pool, fc)
        _, obj_b, res_b, _ = _solve(pool, fc, price_delta_by_id=None)
        _, obj_c, res_c, _ = _solve(pool, fc, price_delta_by_id={})
        self.assertAlmostEqual(obj_a, obj_b, places=9)
        self.assertAlmostEqual(obj_a, obj_c, places=9)
        self.assertEqual([r["transfers_in"] for r in res_a],
                         [r["transfers_in"] for r in res_b])
        self.assertEqual([r["transfers_in"] for r in res_a],
                         [r["transfers_in"] for r in res_c])

    def test_zero_deltas_change_nothing(self):
        pool = _pool()
        fc = _forecast(pool, gw7={16: 40.0, 17: 45.0}, gw8={16: 40.0, 17: 40.0})
        _, obj_a, res_a, _ = _solve(pool, fc)
        zeros = {i: 0.0 for i in range(1, 18)}
        _, obj_b, res_b, _ = _solve(pool, fc, price_delta_by_id=zeros)
        self.assertAlmostEqual(obj_a, obj_b, places=9)
        self.assertEqual([r["transfers_in"] for r in res_a],
                         [r["transfers_in"] for r in res_b])


class TestRisingTargetIsBoughtEarlier(unittest.TestCase):

    def setUp(self):
        self.pool = _pool()
        self.fc = _forecast(self.pool, gw7={16: 40.0, 17: 45.0},
                            gw8={16: 40.0, 17: 40.0})

    def test_baseline_buys_the_faller_first(self):
        """Pin the behaviour we are about to change: with static prices the
        solver takes the 12-point player now and the other one next week."""
        _, obj, res, _ = _solve(self.pool, self.fc)
        self.assertEqual(_bought(res, 0), [17])
        self.assertEqual(_bought(res, 1), [16])

    def test_price_aware_plan_buys_the_riser_first(self):
        """R's rise makes the faller-first sequence unaffordable, so the plan
        must lock R's cheap price now and buy F next week when he is cheaper."""
        _, obj, res, _ = _solve(
            self.pool, self.fc, price_delta_by_id={16: 5.0, 17: -5.0})
        self.assertEqual(_bought(res, 0), [16],
                         "the rising target must be bought before he rises")
        self.assertEqual(_bought(res, 1), [17],
                         "the falling target must be deferred until cheaper")

    def test_the_change_is_visible_in_the_objective(self):
        _, obj_base, _, _ = _solve(self.pool, self.fc)
        _, obj_priced, _, _ = _solve(
            self.pool, self.fc, price_delta_by_id={16: 5.0, 17: -5.0})
        self.assertGreater(obj_base, obj_priced,
                           "pricing in the rise must cost points, not mint them")


class TestHoldingARiserMintsNoCash(unittest.TestCase):

    def test_owned_riser_does_not_change_the_plan(self):
        """FPL pays only part of a rise back on a sale, so the MILP must not
        treat an owned riser as a cash machine. A huge predicted rise on a
        player who is only ever SOLD must leave the plan identical."""
        pool = _pool()
        fc = _forecast(pool, gw7={16: 40.0, 17: 45.0}, gw8={16: 40.0, 17: 40.0})
        _, obj_a, res_a, _ = _solve(pool, fc)
        # Player 8 is a 5.0m MID in the squad; predict a big rise on him.
        _, obj_b, res_b, _ = _solve(pool, fc, price_delta_by_id={8: 20.0})
        self.assertAlmostEqual(obj_a, obj_b, places=9)
        self.assertEqual([r["transfers_in"] for r in res_a],
                         [r["transfers_in"] for r in res_b])


class TestPriceFloorHoldsInTheSolver(unittest.TestCase):

    def test_a_freefalling_player_is_never_priced_below_4m(self):
        """A crashed price would let the solver buy anyone for nothing. The
        4.0m floor must hold on the price vector the MILP actually uses, not
        just inside cost_series."""
        import optimizer_engine
        seen = {}
        real = optimizer_engine.price_predictor.cost_series

        def spy(now_cost_m, delta_per_gw, horizon):
            series = real(now_cost_m, delta_per_gw, horizon)
            seen["min"] = min(series)
            return series

        pool = _pool()
        fc = _forecast(pool)
        with mock.patch.object(optimizer_engine.price_predictor,
                               "cost_series", side_effect=spy):
            _solve(pool, fc, price_delta_by_id={16: -6.0})
        self.assertGreaterEqual(seen.get("min", 0.0), 4.0,
                                "the MILP must never see a sub-4.0m price")


def _fake_result(fc):
    """A minimal shape chip_planner can score (it needs gw/squad/xi_ids)."""
    ids = list(fc["element_id"])
    return {"gw": "gw7", "squad": ids, "xi_ids": ids[:11],
            "transfers_in": [], "transfers_out": [], "n_transfers": 0,
            "hit_count": 0, "hit_cost": 0, "xi_base": 50.0, "xi_capt": 55.0,
            "chip": None, "chip_pts": 0.0, "captain": fc["name"].iloc[0],
            "captain_id": ids[0], "vice_captain": None, "vice_captain_id": None,
            "formation": "3-4-3", "xi_list": [], "bench_list": []}


class TestPlanWiring(unittest.TestCase):
    """`run_plan` must actually hand the predictions to the solver.

    A perfect price table is dead weight if the caller never passes it, which
    is exactly how the guardrail dicts regressed before (see
    test_hold_and_chip_parity.py). These pin the call boundary.
    """

    def test_run_plan_forwards_predicted_deltas(self):
        from unittest import mock
        import transfer_planner

        fc = _forecast(_pool())
        squad = pd.DataFrame({"element_id": list(range(1, 16)),
                              "sell_price_m": [5.0] * 15})
        bootstrap = {"elements": [
            {"id": i, "status": "a", "chance_of_playing_next_round": None,
             "transfers_in_event": 500_000 if i == 16 else 100,
             "transfers_out_event": 100,
             "selected_by_percent": "10.0"}
            for i in range(1, 18)], "total_players": 10_000_000}

        with mock.patch.object(transfer_planner, "load_bootstrap",
                               return_value=bootstrap), \
             mock.patch.object(transfer_planner, "detect_next_gw",
                               return_value=7), \
             mock.patch.object(transfer_planner, "find_forecast",
                               return_value=(fc, "fake.csv")), \
             mock.patch.object(transfer_planner, "fetch_squad",
                               return_value=(squad, {"value_total": 75.0,
                                                     "bank": 0.0})), \
             mock.patch.object(transfer_planner, "solve_milp",
                               return_value=("Optimal", 1.0, [], 0.1)) as milp:
            transfer_planner.run_plan(1, 1, 1, 1, 7, None, print_out=False)

        deltas = milp.call_args.kwargs.get("price_delta_by_id")
        self.assertIsNotNone(deltas, "run_plan must pass price_delta_by_id")
        self.assertGreater(deltas[16], 0,
                           "a heavily-bought player must carry a positive delta")

    def test_chip_planner_solves_the_same_price_aware_plan(self):
        """chip_planner re-solves run_plan's plan to score chips. If it omits
        the price table it prices a DIFFERENT plan, and the Bench Boost numbers
        describe a bench that appears nowhere in the report — the exact
        regression test_hold_and_chip_parity.py was written for."""
        from unittest import mock
        import chip_planner

        # Positive scores across the board: chip_planner's Free-Hit pool drops
        # every player scoring 0, and an empty pool raises before the solve.
        fc = _forecast(_pool(), gw7={i: 5.0 for i in range(1, 18)},
                       gw8={i: 5.0 for i in range(1, 18)})
        squad = pd.DataFrame({"element_id": list(range(1, 16)),
                              "sell_price_m": [5.0] * 15})
        bootstrap = {"elements": [
            {"id": i, "status": "a", "chance_of_playing_next_round": None,
             "transfers_in_event": 500_000 if i == 16 else 100,
             "transfers_out_event": 100,
             "selected_by_percent": "10.0"}
            for i in range(1, 18)], "total_players": 10_000_000}

        with mock.patch.object(chip_planner, "load_bootstrap",
                               return_value=bootstrap), \
             mock.patch.object(chip_planner, "detect_next_gw",
                               return_value=7), \
             mock.patch.object(chip_planner, "find_forecast",
                               return_value=(fc, "fake.csv")), \
             mock.patch.object(chip_planner, "fetch_squad",
                               return_value=(squad, {"value_total": 75.0,
                                                     "bank": 0.0})), \
             mock.patch.object(chip_planner, "build_pool",
                               return_value=fc), \
             mock.patch.object(chip_planner, "fetch_chips_used",
                               return_value={}), \
             mock.patch.object(chip_planner, "solve_milp",
                               return_value=("Optimal", 1.0,
                                             [_fake_result(fc)], 0.1)) as milp:
            chip_planner.run_chip_planner(1, 1, 1, 1, 7, None, print_out=False)

        # The FIRST solve is the plan; later calls are per-GW wildcard rebuilds
        # that intentionally solve a sub-problem (free_start=True).
        plan_call = milp.call_args_list[0]
        deltas = plan_call.kwargs.get("price_delta_by_id")
        self.assertIsNotNone(
            deltas, "chip_planner must solve the same price-aware plan")
        self.assertGreater(deltas[16], 0)


if __name__ == "__main__":
    unittest.main()
