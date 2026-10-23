"""The standalone lineup CLI must use the same bench order as the planner.

`optimize_lineup_for_gw` orders the bench by p_play only when it is handed an
xM table. The planner path always builds one, so leaving it out of `main()`
made the standalone CLI fall back to ordering by predicted points — a silent
divergence between the two entry points for the same squad and GW.
"""

import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "src")))

import lineup_optimizer


class TestLineupCliBenchOrder(unittest.TestCase):

    def test_main_passes_an_xm_table(self):
        """A p_play of 1.0/0.0 only reaches the bench if xM was forwarded."""
        captured = {}

        def fake_opt(squad_ids, fc_map, gw_col, **kw):
            captured.update(kw)
            return {"formation": None, "gw": gw_col, "reason": "stub"}

        with mock.patch.object(lineup_optimizer, "load_bootstrap",
                               return_value={"elements": []}), \
             mock.patch.object(lineup_optimizer, "detect_next_gw",
                               return_value=8), \
             mock.patch.object(lineup_optimizer, "find_forecast",
                               return_value=(_forecast(), "f.csv")), \
             mock.patch.object(lineup_optimizer, "fetch_squad",
                               return_value=(_squad(),
                                             {"manager_name": "tester"})), \
             mock.patch.object(lineup_optimizer, "optimize_lineup_for_gw",
                               side_effect=fake_opt), \
             mock.patch.object(sys, "argv", ["lineup_optimizer.py"]):
            lineup_optimizer.main()

        self.assertIn("xm_by_id", captured,
                      "main() must pass the xM table so the bench is ordered "
                      "by P(plays), matching the planner")
        self.assertIsNotNone(captured["xm_by_id"])


def _forecast():
    import pandas as pd
    ids = list(range(1, 16))
    return pd.DataFrame({"element_id": ids,
                         "name": [f"P{i}" for i in ids],
                         "value": [50] * 15,
                         "gw8": [5.0] * 15})


def _squad():
    import pandas as pd
    ids = list(range(1, 16))
    return pd.DataFrame({"element_id": ids, "pos_num": [1, 1] + [2] * 5
                         + [3] * 5 + [4] * 3,
                         "name": [f"P{i}" for i in ids],
                         "price_m": [5.0] * 15})


if __name__ == "__main__":
    unittest.main()
