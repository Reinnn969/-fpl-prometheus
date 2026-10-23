"""The export must carry per-transfer and per-player sell prices.

The dashboard can only show what the export hands it. It had no price on any
transfer row (so a move's cost was invisible) and no sell_price_m on squad
rows (so the "Harga" column summed to now_cost, 101.5m, against the Akun
panel's 100.3m sell basis).

Also pins `ft_used`: it was filled from the solver's `ft_available`, so a
field named "used" carried "available". Nothing rendered it yet, which is
exactly why it survived.
"""
import json
import os
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "src")))

import weekly_report as wr  # noqa: E402

BOOTSTRAP = {
    "teams": [{"id": 1, "name": "Arsenal", "short_name": "ARS"}],
    "elements": [
        {"id": 1, "team": 1, "element_type": 3, "web_name": "B.Fernandes",
         "now_cost": 118, "selected_by_percent": "27.4", "status": "a"},
        {"id": 2, "team": 1, "element_type": 3, "web_name": "Rogers",
         "now_cost": 80, "selected_by_percent": "79.0", "status": "a"},
    ],
}
FIXTURES = [{"event": 9, "team_h": 1, "team_a": 1,
             "team_h_difficulty": 3, "team_a_difficulty": 3}]


def _fc_df():
    return pd.DataFrame([
        {"element_id": 1, "name": "B.Fernandes", "team": "ARS",
         "team_name": "Arsenal", "team_id": 1, "position": 3, "pos_num": 3,
         "value": 118, "gw9": 5.5},
        {"element_id": 2, "name": "Rogers", "team": "ARS", "team_name": "Arsenal",
         "team_id": 1, "position": 3, "pos_num": 3, "value": 80, "gw9": 5.0},
    ])


def _squad_df():
    # Sell price deliberately BELOW now_cost (11.8): FPL refunds only half of
    # a rise. If the export silently falls back to now_cost, this test sees
    # 11.8 instead of 11.0 and fails — which is the whole point.
    return pd.DataFrame([
        {"element_id": 1, "name": "B.Fernandes", "price_m": 11.8,
         "sell_price_m": 11.0},
    ])


def _branch():
    # NOTE: branch["squad"] is the {"xi": ..., "bench": ...} markup dict in
    # production and carries no prices. The priced DataFrame is on
    # branch["plan"]["squad"] — putting it anywhere else makes this test pass
    # against a shape that never occurs.
    return {
        "squad_ids": [1, 2],
        "squad": {"xi": [], "bench": [], "value": 100.7},
        "plan": {
            "results": [{
                "gw": "gw9",
                "transfers_out": [(1, "B.Fernandes")],
                "transfers_in": [(2, "Rogers")],
                "hit_cost": 0, "n_transfers": 1, "ft_available": 1,
                "captain": "Haaland", "captain_id": 1,
            }],
            "budget": 100.7, "meta": {"bank": 0.4},
            "squad": _squad_df(),
        },
        "summary": {"chip_timing": []},
    }


class ExportTransferPricesTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        path = wr.write_export_json(_branch(), None, _fc_df(), FIXTURES,
                                    BOOTSTRAP, 9, 1, 8089312, 1, self._tmp.name)
        with open(path, encoding="utf-8") as fh:
            self.doc = json.load(fh)

    def tearDown(self):
        self._tmp.cleanup()

    def test_transfer_row_carries_sell_price_of_the_player_sold(self):
        row = self.doc["transfer_plan"][0]
        self.assertEqual(row["out_prices_m"], [11.0],
                         "must be the SELL price (11.0), not now_cost (11.8)")

    def test_transfer_row_carries_buy_price_of_the_player_bought(self):
        row = self.doc["transfer_plan"][0]
        self.assertEqual(row["in_prices_m"], [8.0])

    def test_squad_rows_carry_sell_price(self):
        row = self.doc["squad"][0]
        self.assertEqual(row["sell_price_m"], 11.0,
                         "squad rows must carry the SELL price, not now_cost")

    def test_ft_used_is_transfers_made_not_ft_available(self):
        """One transfer made with 1 FT available: used=1, available=1.

        The old code wrote ft_available into ft_used, so this test only bites
        when the two differ — which is the GW8 case (0 available, 0 used) and
        the over-budget case (1 available, 2 used).
        """
        self.assertEqual(self.doc["transfer_plan"][0]["ft_used"], 1)


class ExportFtUsedDiffersTest(unittest.TestCase):
    def test_two_transfers_with_one_ft_uses_two(self):
        branch = _branch()
        branch["plan"]["results"][0]["transfers_out"] = [(1, "B.Fernandes")]
        branch["plan"]["results"][0]["n_transfers"] = 2
        branch["plan"]["results"][0]["ft_available"] = 1
        with tempfile.TemporaryDirectory() as d:
            path = wr.write_export_json(branch, None, _fc_df(), FIXTURES,
                                        BOOTSTRAP, 9, 1, 8089312, 1, d)
            with open(path, encoding="utf-8") as fh:
                doc = json.load(fh)

        row = doc["transfer_plan"][0]
        self.assertEqual(row["ft_used"], 2,
                         "ft_used must count transfers, not free transfers left")
        self.assertEqual(row["ft_available"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
