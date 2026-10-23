"""A manual squad must be priced like a real one.

`fetch_squad` reconstructs each player's FPL SELL price (half of any rise since
the buy). `load_manual_squad` used the CURRENT price instead, which overstates
the squad's selling power — on team 8089312 that inflated the budget by exactly
1.20m (101.90 vs the real 100.70), and the transfer plan then planned purchases
the manager could not afford.

These pin that both loaders agree for the same 15 players.
"""

import json
import os
import sys
import tempfile
import unittest
import unittest.mock

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "src")))

import utils


def _bootstrap():
    """A 15-man squad where every player is priced ABOVE what was paid, so
    every sell price is strictly below the current price."""
    elements = []
    teams = [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5]
    positions = [1, 1] + [2] * 5 + [3] * 5 + [4] * 3
    for i, (pos, team) in enumerate(zip(positions, teams), start=1):
        elements.append({
            "id": i, "web_name": f"Player{i}", "element_type": pos,
            "team": team, "now_cost": 60,      # 6.0m now
            "status": "a", "news": "",
        })
    return {"elements": elements, "total_players": 1_000_000}


class TestManualSquadSellPrices(unittest.TestCase):

    def test_manual_squad_uses_sell_prices_not_current_prices(self):
        """Paid 5.0m, now 6.0m -> FPL sells at 5.5m, not 6.0m."""
        boot = _bootstrap()
        cfg = {
            "gw": 8, "bank": 0.4, "captain": "Player1",
            "vice_captain": "Player2",
            "starting_xi": [f"Player{i}" for i in range(1, 12)],
            "bench": [f"Player{i}" for i in range(12, 16)],
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json",
                                         delete=False) as f:
            json.dump(cfg, f)
            path = f.name
        try:
            sell = {i: 5.5 for i in range(1, 16)}   # paid 5.0, now 6.0
            squad, meta = utils.load_manual_squad(
                path, boot, sell_prices=sell)
        finally:
            os.unlink(path)

        self.assertEqual(len(squad), 15)
        self.assertTrue((squad["sell_price_m"] == 5.5).all(),
                        "manual squads must carry the SELL price")
        self.assertAlmostEqual(meta["value_total"], 15 * 5.5, places=6)
        self.assertAlmostEqual(meta["value_total"] + meta["bank"],
                               15 * 5.5 + 0.4, places=6)

    def test_without_sell_prices_it_still_works(self):
        """No sell table (e.g. offline): fall back to the current price rather
        than crashing or producing NaN."""
        boot = _bootstrap()
        cfg = {
            "gw": 8, "bank": 0.0, "captain": "Player1",
            "vice_captain": "Player2",
            "starting_xi": [f"Player{i}" for i in range(1, 12)],
            "bench": [f"Player{i}" for i in range(12, 16)],
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json",
                                         delete=False) as f:
            json.dump(cfg, f)
            path = f.name
        try:
            squad, meta = utils.load_manual_squad(path, boot)
        finally:
            os.unlink(path)

        self.assertTrue(squad["sell_price_m"].notna().all())
        self.assertAlmostEqual(meta["value_total"], 15 * 6.0, places=6)


class TestRunPlanPricesAManualSquadCorrectly(unittest.TestCase):
    """The loader supports sell_prices; the CALL SITES must actually pass it.

    Testing only the loader is how this bug survived: `load_manual_squad`
    accepted `sell_prices` but none of its seven callers forwarded it, so every
    `--squad-override` run silently budgeted at current prices. On team
    8089312 that was +1.20m of phantom budget.

    Only the network is faked; `build_sell_prices` and `load_manual_squad` run
    for real, and the assertion is on run_plan's reported budget — the number
    the report prints and the solver is handed.
    """

    def test_run_plan_budget_uses_sell_prices_for_a_manual_squad(self):
        from unittest import mock
        import transfer_planner

        boot = _bootstrap()
        # Everyone cost 6.0m now, everyone was bought at 5.0m -> sell 5.5m.
        transfers = [{"element_in": i, "element_in_cost": 50,
                      "element_out": 0, "element_out_cost": 0,
                      "event": 2} for i in range(1, 16)]
        history = {"history": [{"round": 1, "value": 50}]}

        def fake_fetch(url, *a, **k):
            if "/transfers/" in url:
                return transfers
            if "element-summary" in url:
                return history
            raise AssertionError(f"unexpected network call: {url}")

        fc = pd.DataFrame({
            "element_id": list(range(1, 16)),
            "name": [f"Player{i}" for i in range(1, 16)],
            "value": [60] * 15,
            "gw8": [5.0] * 15,
        })

        cfg = {
            "gw": 8, "bank": 0.4, "captain": "Player1",
            "vice_captain": "Player2",
            "starting_xi": [f"Player{i}" for i in range(1, 12)],
            "bench": [f"Player{i}" for i in range(12, 16)],
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json",
                                         delete=False) as f:
            json.dump(cfg, f)
            path = f.name

        try:
            utils._TRANSFERS_CACHE.clear()
            utils._ELEMENT_SUMMARY_CACHE.clear()
            with mock.patch.object(utils, "fetch_json",
                                   side_effect=fake_fetch), \
                 mock.patch.object(transfer_planner, "load_bootstrap",
                                   return_value=boot), \
                 mock.patch.object(transfer_planner, "detect_next_gw",
                                   return_value=8), \
                 mock.patch.object(transfer_planner, "find_forecast",
                                   return_value=(fc, "f.csv")), \
                 mock.patch.object(transfer_planner, "build_pool",
                                   return_value=fc.copy()), \
                 mock.patch.object(transfer_planner, "greedy_xi_from_squad",
                                   return_value=(0.0, {})), \
                 mock.patch.object(transfer_planner, "build_guardrail_dicts",
                                   return_value=({}, {}, {})), \
                 mock.patch.object(transfer_planner.price_predictor,
                                   "predict_from_bootstrap", return_value={}), \
                 mock.patch.object(transfer_planner, "solve_milp",
                                   return_value=("Optimal", 1.0, [], 0.1)):
                result = transfer_planner.run_plan(
                    8089312, 0, 1, 1, 8, path, print_out=False)
        finally:
            os.unlink(path)

        self.assertAlmostEqual(
            result["budget"], 15 * 5.5 + 0.4, places=6,
            msg="a manual squad must budget at SELL prices (5.5), not current "
                "prices (6.0) — otherwise the plan buys what it cannot afford")


class TestLoaderComputesSellPricesFromTeamId(unittest.TestCase):
    """`team_id=` must be enough — the loader derives sell prices itself.

    Seven call sites each had to remember to build and forward a sell table,
    and all seven forgot. Making the loader do it from `team_id` means the
    invariant lives in one place and cannot be forgotten again.
    """

    def test_team_id_triggers_sell_price_lookup(self):
        boot = _bootstrap()
        cfg = {
            "gw": 8, "bank": 0.4, "captain": "Player1",
            "vice_captain": "Player2",
            "starting_xi": [f"Player{i}" for i in range(1, 12)],
            "bench": [f"Player{i}" for i in range(12, 16)],
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json",
                                         delete=False) as f:
            json.dump(cfg, f)
            path = f.name
        try:
            with unittest.mock.patch.object(
                    utils, "build_sell_prices",
                    return_value={i: 5.5 for i in range(1, 16)}) as bsp:
                squad, meta = utils.load_manual_squad(path, boot,
                                                      team_id=8089312)
        finally:
            os.unlink(path)

        bsp.assert_called_once()
        self.assertTrue((squad["sell_price_m"] == 5.5).all(),
                        "team_id must drive real sell prices, not current ones")
        self.assertAlmostEqual(meta["value_total"], 15 * 5.5, places=6)


class TestManualSquadCanPinSellPrices(unittest.TestCase):
    """A transfer the API cannot see must still be priced correctly.

    When the manager has already confirmed a transfer that is not yet in
    entry/{id}/transfers/, the manual JSON is the only record of it.
    `build_sell_prices` then reconstructs the new player from his round-1
    price, which is wrong: he was bought THIS week, so he sells at what was
    paid. The JSON can pin the real sell prices.
    """

    def test_json_sell_prices_win_over_the_api_lookup(self):
        boot = _bootstrap()
        cfg = {
            "gw": 8, "bank": 0.4, "captain": "Player1",
            "vice_captain": "Player2",
            "starting_xi": [f"Player{i}" for i in range(1, 12)],
            "bench": [f"Player{i}" for i in range(12, 16)],
            # Only player 11 is pinned; the rest come from the API lookup.
            "sell_prices": {"Player11": 6.1},
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json",
                                         delete=False) as f:
            json.dump(cfg, f)
            path = f.name
        try:
            with unittest.mock.patch.object(
                    utils, "build_sell_prices",
                    return_value={i: 5.5 for i in range(1, 16)}):
                squad, meta = utils.load_manual_squad(path, boot,
                                                      team_id=8089312)
        finally:
            os.unlink(path)

        by_name = dict(zip(squad["name"], squad["sell_price_m"]))
        self.assertAlmostEqual(by_name["Player11"], 6.1, places=6,
                               msg="a pinned sell price must override the API")
        self.assertAlmostEqual(by_name["Player1"], 5.5, places=6,
                               msg="unpinned players still use the API lookup")
        self.assertAlmostEqual(meta["value_total"],
                               6.1 + 14 * 5.5, places=6)


if __name__ == "__main__":
    unittest.main()
