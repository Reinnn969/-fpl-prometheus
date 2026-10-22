"""The solver must never be able to SIGN a player the API says is unavailable.

Background: `multi_gw_forecast` applies the `chance_of_playing` discount to the
NEXT gameweek only. From GW+1 onward an injured player therefore carries a
full, undiscounted prediction and ranks into the top-N per position that
`transfer_planner.build_pool` uses as its candidate list. Verified live on
2026-10-22: Semenyo (`i`, "Knee injury - Unknown return date", 40.3 horizon
pts), Martinez (`i`, 33.6) and Ekitike (`i`, 20.6) were all inside the pool,
and a forced solve bought Semenyo and kept him for four gameweeks.

`wildcard_optimizer` always filtered these out; `transfer_planner` and
`chip_planner` did not. These tests pin the filter on both paths, and pin the
one exception that must survive it: a player ALREADY in the squad stays in the
pool even when unavailable, because otherwise he could never be sold and the
squad-15 constraint would be infeasible.
"""

import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import transfer_planner
import chip_planner


def _forecast(rows):
    """rows: list of (element_id, name, position, value, gw8, gw9)."""
    return pd.DataFrame([
        {"element_id": eid, "name": nm, "position": pos, "value": val,
         "gw8": g8, "gw9": g9}
        for eid, nm, pos, val, g8, g9 in rows
    ])


def _bootstrap(statuses):
    """statuses: {element_id: status}."""
    return {"elements": [
        {"id": eid, "web_name": f"P{eid}", "status": st,
         "chance_of_playing_next_round": None}
        for eid, st in statuses.items()
    ]}


HORIZON = ["gw8", "gw9"]


class TestTransferPlannerPoolExcludesUnavailable(unittest.TestCase):
    def test_injured_player_with_high_prediction_is_not_buyable(self):
        """The Semenyo case: best prediction in the pool, but status 'i'."""
        fc = _forecast([
            (1, "Fit", 3, 50, 1.0, 1.0),
            (2, "Injured", 3, 50, 5.0, 5.0),      # would win the top-N easily
        ])
        pool = transfer_planner.build_pool(
            _bootstrap({1: "a", 2: "i"}), fc, [], HORIZON, top_n=40)
        self.assertNotIn(2, set(pool["element_id"]))
        self.assertIn(1, set(pool["element_id"]))

    def test_suspended_and_departed_are_excluded_too(self):
        fc = _forecast([
            (1, "Fit", 3, 50, 1.0, 1.0),
            (2, "Suspended", 3, 50, 5.0, 5.0),
            (3, "Departed", 3, 50, 4.0, 4.0),
        ])
        pool = transfer_planner.build_pool(
            _bootstrap({1: "a", 2: "s", 3: "u"}), fc, [], HORIZON, top_n=40)
        self.assertEqual(set(pool["element_id"]), {1})

    def test_unavailable_squad_member_stays_sellable(self):
        """A dead asset must remain in the pool so the plan can move him on.

        Dropping him would leave `squad15` unsatisfiable for that GW, and the
        plan would silently strand a player instead of selling him.
        """
        fc = _forecast([
            (1, "Fit", 3, 50, 1.0, 1.0),
            (2, "InjuredButMine", 3, 50, 0.5, 0.5),
        ])
        pool = transfer_planner.build_pool(
            _bootstrap({1: "a", 2: "i"}), fc, [2], HORIZON, top_n=40)
        self.assertIn(2, set(pool["element_id"]))

    def test_doubtful_player_is_still_buyable(self):
        """`d` is not in UNAVAILABLE_STATUS — a 50% starter is a real option."""
        fc = _forecast([(1, "Doubtful", 3, 50, 5.0, 5.0)])
        pool = transfer_planner.build_pool(
            _bootstrap({1: "d"}), fc, [], HORIZON, top_n=40)
        self.assertIn(1, set(pool["element_id"]))

    def test_missing_status_defaults_to_available(self):
        """A bootstrap entry with no `status` key must not be filtered out."""
        fc = _forecast([(1, "NoStatus", 3, 50, 5.0, 5.0)])
        pool = transfer_planner.build_pool(
            {"elements": [{"id": 1, "web_name": "NoStatus"}]}, fc, [],
            HORIZON, top_n=40)
        self.assertIn(1, set(pool["element_id"]))


class TestChipPlannerPoolExcludesUnavailable(unittest.TestCase):
    def test_free_hit_pool_excludes_unavailable(self):
        """14 unavailable players reached the GW9 Free-Hit pool on 2026-10-22."""
        fc = _forecast([
            (1, "Fit", 3, 50, 1.0, 1.0),
            (2, "Injured", 3, 50, 9.0, 9.0),
        ])
        pool = chip_planner.build_gw_pool(
            fc, "gw8", top_n=50, bootstrap=_bootstrap({1: "a", 2: "i"}))
        self.assertNotIn(2, set(pool["element_id"]))
        self.assertIn(1, set(pool["element_id"]))

    def test_pool_without_bootstrap_keeps_legacy_behaviour(self):
        """No live snapshot => no status data => nothing to filter on."""
        fc = _forecast([(1, "Fit", 3, 50, 1.0, 1.0)])
        pool = chip_planner.build_gw_pool(fc, "gw8", top_n=50)
        self.assertIn(1, set(pool["element_id"]))

    def test_evaluate_free_hit_passes_bootstrap_through(self):
        """The filter must reach the per-GW evaluator, not just the helper."""
        from unittest import mock

        fc = _forecast([
            (1, "Fit", 3, 50, 1.0, 1.0),
            (2, "Injured", 3, 50, 9.0, 9.0),
        ])
        seen = {}

        def _capture(pool, pts, budget, time_limit=60):
            seen["ids"] = set(pool["element_id"])
            return 0, 0, None, "invalid", 0

        results = [{"gw": "gw8", "xi_capt": 2.0}]
        with mock.patch.object(chip_planner, "one_off_gw_opt", _capture):
            chip_planner.evaluate_free_hit(
                results, fc, 100.0, bootstrap=_bootstrap({1: "a", 2: "i"}))
        self.assertIn(1, seen["ids"])
        self.assertNotIn(2, seen["ids"],
                         "injured player reached the Free-Hit solver")


class TestGuardrailUsesNextRound(unittest.TestCase):
    """`_this_round` goes stale once the deadline passes; `_next_round` does not."""

    def test_stale_this_round_does_not_block_captaincy(self):
        """The Isak case: this_round=25 (last GW), next_round=100 (this GW)."""
        bs = {"elements": [{
            "id": 1, "web_name": "Isak", "status": "a",
            "chance_of_playing_this_round": 25,
            "chance_of_playing_next_round": 100,
            "selected_by_percent": "13.2",
        }]}
        xm, status, _ = transfer_planner.build_guardrail_dicts(bs)
        self.assertEqual(xm[1], 90.0, "next_round=100 must yield xM 90")
        self.assertGreaterEqual(xm[1], 60.0, "must clear the captain guardrail")
        self.assertEqual(status[1], "a")

    def test_real_doubt_is_still_respected(self):
        """next_round=50 must still discount and still block the armband."""
        bs = {"elements": [{
            "id": 1, "web_name": "Saka", "status": "d",
            "chance_of_playing_this_round": 100,
            "chance_of_playing_next_round": 50,
            "selected_by_percent": "20.0",
        }]}
        xm, _, _ = transfer_planner.build_guardrail_dicts(bs)
        self.assertEqual(xm[1], 45.0)
        self.assertLess(xm[1], 60.0)

    def test_string_typed_chance_is_coerced(self):
        """The live API returns numeric fields as strings (`'44.5'`)."""
        bs = {"elements": [{
            "id": 1, "web_name": "X", "status": "a",
            "chance_of_playing_next_round": "50",
            "selected_by_percent": "1.0",
        }]}
        xm, _, own = transfer_planner.build_guardrail_dicts(bs)
        self.assertEqual(xm[1], 45.0)
        self.assertEqual(own[1], 1.0)

    def test_malformed_override_xm_does_not_break_the_build(self):
        """A null xM must fall back to the API value, not raise."""
        import json
        import tempfile
        from unittest import mock

        tmp = tempfile.mkdtemp()
        os.makedirs(os.path.join(tmp, "data"), exist_ok=True)
        with open(os.path.join(tmp, "data", "overrides.json"), "w") as f:
            json.dump({"X": {"xM": None}}, f)
        bs = {"elements": [{
            "id": 1, "web_name": "X", "status": "a",
            "chance_of_playing_next_round": 100,
            "selected_by_percent": "1.0",
        }]}
        with mock.patch.object(transfer_planner, "_project_root",
                               return_value=tmp):
            xm, _, _ = transfer_planner.build_guardrail_dicts(bs)
        self.assertEqual(xm[1], 90.0, "bad override must not zero the player")


if __name__ == "__main__":
    unittest.main()
