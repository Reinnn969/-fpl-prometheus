"""The export must record where the FT count came from, and what the API says.

`free_transfers` in the export was whatever the operator typed. The dashboard
cannot warn about a disagreement it never sees, so the export carries both the
API's own count and the source of the number that drove the plan.
"""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "src")))

import weekly_report as wr  # noqa: E402

BOOTSTRAP = {
    "teams": [{"id": 1, "name": "Arsenal", "short_name": "ARS"}],
    "elements": [
        {"id": 1, "team": 1, "element_type": 3, "web_name": "A",
         "now_cost": 60, "selected_by_percent": "10.0", "status": "a"},
    ],
}
FIXTURES = [{"event": 8, "team_h": 1, "team_a": 1,
             "team_h_difficulty": 3, "team_a_difficulty": 3}]


def _fc_df():
    return pd.DataFrame([
        {"element_id": 1, "name": "A", "team": "ARS", "team_name": "Arsenal",
         "team_id": 1, "position": 3, "pos_num": 3, "value": 60, "gw8": 5.0},
    ])


def _branch():
    return {"squad_ids": [1], "plan": {"results": [], "budget": 60.4,
                                       "meta": {"bank": 0.4}},
            "summary": {"chip_timing": []}}


class ExportFtProvenanceTest(unittest.TestCase):
    def _write(self, **kw):
        with tempfile.TemporaryDirectory() as d:
            path = wr.write_export_json(_branch(), None, _fc_df(), FIXTURES,
                                        BOOTSTRAP, 8, 1, 8089312, 1, d, **kw)
            with open(path, encoding="utf-8") as fh:
                return json.load(fh)

    def test_export_records_api_ft_and_source(self):
        doc = self._write(api_free_transfers=1, ft_source="cli")
        self.assertEqual(doc["meta"]["api_free_transfers"], 1)
        self.assertEqual(doc["meta"]["ft_source"], "cli")

    def test_absent_api_ft_writes_no_field(self):
        doc = self._write(ft_source="prompt")
        self.assertIsNone(doc["meta"].get("api_free_transfers"))
        self.assertEqual(doc["meta"]["ft_source"], "prompt")


if __name__ == "__main__":
    unittest.main(verbosity=2)
