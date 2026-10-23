"""The export must carry the solved squad's sell value and bank.

The Akun panel shows these numbers, and it must agree with the Rencana panel.
`branch["plan"]` already holds them (run_plan computes `budget` from the
per-player sell prices and `meta["bank"]`), but they were never written to the
export — so the panel had nothing to read and fell back to the API's stale
`last_deadline_value` (£101.7m against a real £100.7m).

Pins both fields, and pins them to the SELL-price basis rather than now_cost.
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
        {"id": 1, "team": 1, "element_type": 1, "web_name": "Raya",
         "now_cost": 61, "selected_by_percent": "44.4", "status": "a"},
    ],
}
FIXTURES = [{"event": 8, "team_h": 1, "team_a": 1,
             "team_h_difficulty": 3, "team_a_difficulty": 3}]


def _fc_df():
    return pd.DataFrame([
        {"element_id": 1, "name": "Raya", "team": "ARS", "team_name": "Arsenal",
         "team_id": 1, "position": 1, "pos_num": 1, "value": 61, "gw8": 4.4},
    ])


class ExportBudgetTest(unittest.TestCase):
    def _write(self, branch):
        with tempfile.TemporaryDirectory() as d:
            path = wr.write_export_json(branch, None, _fc_df(), FIXTURES,
                                        BOOTSTRAP, 8, 1, 8089312, 1, d)
            with open(path, encoding="utf-8") as fh:
                return json.load(fh)

    def test_meta_carries_squad_value_and_bank_from_the_plan(self):
        """60.0 sell value + 0.4 bank — NOT now_cost (61) and not 101.7."""
        branch = {"squad_ids": [1], "plan": {"results": [], "budget": 60.4,
                                             "meta": {"bank": 0.4}},
                  "summary": {"chip_timing": []}}
        doc = self._write(branch)

        self.assertAlmostEqual(doc["meta"]["squad_value_m"], 60.0, places=6)
        self.assertAlmostEqual(doc["meta"]["bank_m"], 0.4, places=6)

    def test_value_plus_bank_equals_the_plans_budget(self):
        """The panel shows both stats, so they must sum to what the plan used."""
        branch = {"squad_ids": [1], "plan": {"results": [], "budget": 100.7,
                                             "meta": {"bank": 0.4}},
                  "summary": {"chip_timing": []}}
        doc = self._write(branch)

        self.assertAlmostEqual(doc["meta"]["squad_value_m"]
                               + doc["meta"]["bank_m"], 100.7, places=6)

    def test_absent_plan_budget_writes_no_fields(self):
        """A legacy/partial branch must not fabricate a budget."""
        branch = {"squad_ids": [1], "plan": {"results": []},
                  "summary": {"chip_timing": []}}
        doc = self._write(branch)

        self.assertIsNone(doc["meta"].get("squad_value_m"))
        self.assertIsNone(doc["meta"].get("bank_m"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
