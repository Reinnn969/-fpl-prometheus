"""data/overrides.json must not silently contradict the live FPL API.

Background: on 19 Oct 2026 the file gained `"ajer": {"xM": 0, "status":
"benched"}`. Ajer was available, had started 7/7 games for 630 minutes, but
xM=0 multiplied every one of his 12 GW predictions to 0.00. He fell to the
bench and the transfer solver spent a free transfer selling a fit starter.

The parser cannot self-heal that entry: `update_overrides` only MERGES
(`current.update(new_data)`) and `fetch_fpl_news` only feeds it players whose
`news` string is non-empty — a recovered player has empty news, so he never
re-enters the input that could revise him.

`audit_overrides` is the guard. These tests pin its contract.
"""

import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import inference


def _el(eid, name, status="a", starts=7, minutes=630):
    return {
        "id": eid,
        "web_name": name,
        "status": status,
        "starts": starts,
        "minutes": minutes,
        "chance_of_playing_next_round": None,
        "news": "",
    }


def _bootstrap(*els):
    return {"elements": list(els)}


class TestAuditOverrides(unittest.TestCase):
    def _run(self, overrides, bootstrap):
        """Point inference._project_root at a temp dir holding the overrides."""
        tmp = tempfile.mkdtemp()
        os.makedirs(os.path.join(tmp, "data"), exist_ok=True)
        with open(os.path.join(tmp, "data", "overrides.json"), "w") as f:
            json.dump(overrides, f)
        with mock.patch.object(inference, "_project_root", return_value=tmp):
            return inference.audit_overrides(bootstrap)

    def test_fit_starter_pinned_to_zero_minutes_is_stale(self):
        """The exact Ajer case: available, 7 starts, forced to xM 0."""
        stale = self._run(
            {"ajer": {"xM": 0, "status": "benched"}},
            _bootstrap(_el(87, "Ajer")),
        )
        self.assertEqual(len(stale), 1, stale)
        self.assertEqual(stale[0]["name"], "ajer")
        self.assertIn("7 starts", stale[0]["reason"])

    def test_genuinely_injured_player_is_not_stale(self):
        """Szoboszlai really is `i` with a hamstring injury — leave him be."""
        stale = self._run(
            {"szoboszlai": {"xM": 0, "status": "injured"}},
            _bootstrap(_el(368, "Szoboszlai", status="i", starts=6,
                           minutes=471)),
        )
        self.assertEqual(stale, [])

    def test_fit_player_pinned_to_full_minutes_is_not_stale(self):
        stale = self._run(
            {"haaland": {"xM": 90, "status": "fit"}},
            _bootstrap(_el(411, "Haaland")),
        )
        self.assertEqual(stale, [])

    def test_bench_fringe_player_with_few_starts_is_not_stale(self):
        """A real benchwarmer (0 starts) may legitimately be pinned to xM 0."""
        stale = self._run(
            {"button": {"xM": 0, "status": "benched"}},
            _bootstrap(_el(302, "Button", starts=0, minutes=0)),
        )
        self.assertEqual(stale, [])

    def test_override_for_player_not_in_api_is_stale(self):
        stale = self._run(
            {"ghost": {"xM": 0, "status": "injured"}},
            _bootstrap(_el(1, "Raya")),
        )
        self.assertEqual(len(stale), 1, stale)
        self.assertIn("not in the live API", stale[0]["reason"])

    def test_missing_overrides_file_is_not_an_error(self):
        tmp = tempfile.mkdtemp()
        with mock.patch.object(inference, "_project_root", return_value=tmp):
            self.assertEqual(
                inference.audit_overrides(_bootstrap(_el(1, "Raya"))), [])

    def test_real_overrides_file_passes_against_live_shaped_bootstrap(self):
        """The committed file, checked against a bootstrap shaped like the
        real one at the time of the fix: only Szoboszlai (injured) and two
        fit players remain, so nothing should be flagged."""
        bootstrap = _bootstrap(
            _el(368, "Szoboszlai", status="i", starts=6, minutes=471),
            _el(411, "Haaland"),
            _el(115, "De Cuyper", starts=7, minutes=580),
        )
        stale = self._run(
            {"szoboszlai": {"xM": 0, "status": "injured"},
             "haaland": {"xM": 90, "status": "fit"},
             "de cuyper": {"xM": 90, "status": "fit"}},
            bootstrap,
        )
        self.assertEqual(stale, [])


if __name__ == "__main__":
    unittest.main()
