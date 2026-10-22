"""The export JSON must carry prices on the £million scale, not tenths.

FPL's `now_cost` is in TENTHS of a million: Raya's `now_cost` is 61, i.e.
£6.1m. `write_export_json` divided it by 100, so every exported price came out
10x too small — Raya shipped as `"price_m": 0.61`, Haaland as `1.57` instead of
`15.7`. The HTML dashboard renders that field verbatim (`£0.6m`), so the bug was
visible in the shipped dashboard, and it was latent in every earlier export
(GW4, GW6, GW7) too.

Every other price path in the repo divides by 10 (`utils.py`, `html_dashboard.
_price_m`, `lineup_optimizer.price`, `_differential_alts`). This test pins the
export to that same convention so the two documents can never disagree again.
"""
import json
import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "src")))

import weekly_report as wr  # noqa: E402


# now_cost is in tenths: 61 -> £6.1m, 157 -> £15.7m
BOOTSTRAP = {
    "teams": [{"id": 1, "name": "Arsenal", "short_name": "ARS"},
              {"id": 2, "name": "Man City", "short_name": "MCI"}],
    "elements": [
        {"id": 1, "team": 1, "element_type": 1, "web_name": "Raya",
         "now_cost": 61, "selected_by_percent": "44.4", "status": "a"},
        {"id": 2, "team": 2, "element_type": 4, "web_name": "Haaland",
         "now_cost": 157, "selected_by_percent": "76.8", "status": "a"},
    ],
}

FIXTURES = [{"event": 8, "team_h": 1, "team_a": 2,
             "team_h_difficulty": 3, "team_a_difficulty": 3}]


def _fc_df():
    return pd.DataFrame([
        {"element_id": 1, "name": "Raya", "team": "ARS", "team_name": "Arsenal",
         "team_id": 1, "position": 1, "pos_num": 1, "value": 61, "gw8": 4.4},
        {"element_id": 2, "name": "Haaland", "team": "MCI",
         "team_name": "Man City", "team_id": 2, "position": 4, "pos_num": 4,
         "value": 157, "gw8": 7.2},
    ])


def _branch():
    return {"squad_ids": [1, 2], "plan": {"results": []},
            "summary": {"chip_timing": []}}


class ExportPriceScaleTest(unittest.TestCase):
    def setUp(self):
        import tempfile
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name
        path = wr.write_export_json(_branch(), None, _fc_df(), FIXTURES,
                                    BOOTSTRAP, 8, 1, 8089312, 1, self.dir)
        with open(path, encoding="utf-8") as fh:
            self.doc = json.load(fh)

    def tearDown(self):
        self._tmp.cleanup()

    def _squad_price(self, name):
        return next(p["price_m"] for p in self.doc["squad"]
                    if p["name"] == name)

    def test_squad_prices_are_millions_not_tenths(self):
        self.assertAlmostEqual(self._squad_price("Raya"), 6.1, places=3)
        self.assertAlmostEqual(self._squad_price("Haaland"), 15.7, places=3)

    def test_all_players_prices_are_millions(self):
        by_id = {p["id"]: p["price_m"] for p in self.doc["all_players"]}
        self.assertAlmostEqual(by_id[1], 6.1, places=3)
        self.assertAlmostEqual(by_id[2], 15.7, places=3)

    def test_squad_and_all_players_agree(self):
        """Two price paths in one document — they must never diverge again.

        Joined on element id: 20 live web_names are duplicated (two "King"s,
        etc.), so a name join would silently compare the wrong players.
        """
        by_id = {p["id"]: p["price_m"] for p in self.doc["all_players"]}
        for p in self.doc["squad"]:
            self.assertAlmostEqual(p["price_m"], by_id[p["element_id"]],
                                   places=3,
                                   msg=f"{p['name']} priced differently in "
                                       "squad vs all_players")

    def test_price_is_in_a_plausible_fpl_range(self):
        """A real FPL squad costs £4.0m-£15.7m per player. A 10x-too-small
        price is the specific failure this pins."""
        for p in self.doc["squad"]:
            self.assertGreaterEqual(p["price_m"], 4.0, f"{p['name']} too cheap")
            self.assertLessEqual(p["price_m"], 20.0, f"{p['name']} too dear")


if __name__ == "__main__":
    unittest.main(verbosity=2)
