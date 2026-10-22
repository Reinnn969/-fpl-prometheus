"""Overrides must be keyed by element_id, not by web_name.

`data/overrides.json` is written by `press_conference_parser` and read by
three separate code paths (`inference.run_prediction`,
`multi_gw_forecast.generate_forecast`, `transfer_planner.build_guardrail_dicts`).
All three used to look the entry up by lowercased `web_name`.

`web_name` is not unique. The live bootstrap on 2026-10-22 contains 18
duplicated names, and three of those pairs are both real assets with >= 270
minutes each: Henderson (101/198), Martinez (28/419), Thomas (173/642). A
single `"martinez": {"xM": 0}` therefore zeroed BOTH the Chelsea and the
Man Utd Martinez — one hand-written line silently corrupting an unrelated
player's forecast, with nothing in the output pointing at the cause.

These tests pin the resolution rules:
  - `"id"` wins and targets exactly one player;
  - a unique name still resolves (backwards compatible with the existing file);
  - an ambiguous name is REFUSED rather than applied to everyone or to
    whichever player happens to be last in the list.
"""

import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import inference
import transfer_planner


def _bootstrap(rows):
    """rows: list of (element_id, web_name, status, starts, minutes)."""
    return {"elements": [
        {"id": eid, "web_name": nm, "status": st, "starts": starts,
         "minutes": mins,
         # The live API sets chance=0 for an injured player; a fit one has
         # 100 (or None). Keep the fixture consistent with that, otherwise
         # the API-derived xM is 90 for everyone and the test proves nothing.
         "chance_of_playing_next_round": 0 if st == "i" else 100,
         "selected_by_percent": "5.0"}
        for eid, nm, st, starts, mins in rows
    ]}


# Two real players who share a web_name, both established starters.
DUPLICATE = _bootstrap([
    (28, "Martinez", "i", 7, 630),     # Chelsea, injured
    (419, "Martinez", "a", 8, 720),    # Man Utd, fit
])


def _write_overrides(payload):
    tmp = tempfile.mkdtemp()
    os.makedirs(os.path.join(tmp, "data"), exist_ok=True)
    path = os.path.join(tmp, "data", "overrides.json")
    with open(path, "w") as f:
        json.dump(payload, f)
    return path


class TestLoadOverridesResolved(unittest.TestCase):
    def test_id_keyed_entry_targets_exactly_one_player(self):
        path = _write_overrides({"martinez-utd": {"id": 419, "xM": 0}})
        by_id, ambiguous = inference.load_overrides_resolved(
            DUPLICATE, path=path)
        self.assertEqual(set(by_id), {419})
        self.assertEqual(by_id[419]["xM"], 0)
        self.assertEqual(ambiguous, [],
                         "an id-keyed entry is never ambiguous")

    def test_unique_name_still_resolves(self):
        bs = _bootstrap([(1, "Haaland", "a", 9, 810),
                         (2, "Saka", "a", 9, 800)])
        path = _write_overrides({"haaland": {"xM": 90, "status": "fit"}})
        by_id, ambiguous = inference.load_overrides_resolved(bs, path=path)
        self.assertEqual(set(by_id), {1})
        self.assertEqual(ambiguous, [])

    def test_ambiguous_name_is_refused_not_applied_to_both(self):
        """The Martinez case: one entry must not zero two different players."""
        path = _write_overrides({"martinez": {"xM": 0}})
        by_id, ambiguous = inference.load_overrides_resolved(
            DUPLICATE, path=path)
        self.assertEqual(by_id, {},
                         "an ambiguous name must apply to NOBODY")
        self.assertEqual(len(ambiguous), 1)
        name, ids = ambiguous[0]
        self.assertEqual(name, "martinez")
        self.assertEqual(sorted(ids), [28, 419])

    def test_name_matching_is_case_insensitive(self):
        bs = _bootstrap([(1, "Haaland", "a", 9, 810)])
        path = _write_overrides({"HAALAND": {"xM": 45}})
        by_id, _ = inference.load_overrides_resolved(bs, path=path)
        self.assertEqual(by_id[1]["xM"], 45)

    def test_unknown_name_is_ignored_silently_here(self):
        """audit_overrides reports it; the resolver just has nothing to apply."""
        path = _write_overrides({"nobody": {"xM": 0}})
        by_id, ambiguous = inference.load_overrides_resolved(
            DUPLICATE, path=path)
        self.assertEqual(by_id, {})
        self.assertEqual(ambiguous, [])

    def test_missing_file_returns_empty(self):
        by_id, ambiguous = inference.load_overrides_resolved(
            DUPLICATE, path="/nonexistent/overrides.json")
        self.assertEqual((by_id, ambiguous), ({}, []))

    def test_non_integer_id_is_skipped(self):
        path = _write_overrides({"x": {"id": "abc", "xM": 0}})
        by_id, _ = inference.load_overrides_resolved(DUPLICATE, path=path)
        self.assertEqual(by_id, {})


class TestGuardrailUsesElementId(unittest.TestCase):
    def test_duplicate_name_override_does_not_leak_to_namesake(self):
        """Old behaviour: `{k.lower(): v}` kept the LAST namesake, so both
        players got xM=0. New behaviour: neither does."""
        path = _write_overrides({"martinez": {"xM": 0}})
        with mock.patch.object(transfer_planner, "_project_root",
                               return_value=os.path.dirname(
                                   os.path.dirname(path))):
            with mock.patch.object(inference, "_project_root",
                                   return_value=os.path.dirname(
                                       os.path.dirname(path))):
                xm, _, _ = transfer_planner.build_guardrail_dicts(DUPLICATE)
        self.assertEqual(xm[419], 90.0,
                         "the fit Man Utd Martinez must not be zeroed")
        self.assertEqual(xm[28], 0.0,
                         "the injured Chelsea Martinez keeps his API value")

    def test_id_override_reaches_the_right_namesake(self):
        path = _write_overrides({"martinez-utd": {"id": 419, "xM": 30}})
        with mock.patch.object(inference, "_project_root",
                               return_value=os.path.dirname(
                                   os.path.dirname(path))):
            xm, _, _ = transfer_planner.build_guardrail_dicts(DUPLICATE)
        self.assertEqual(xm[419], 30.0)
        self.assertEqual(xm[28], 0.0)


class TestAuditOverrides(unittest.TestCase):
    def test_ambiguous_name_is_flagged_with_ids(self):
        path = _write_overrides({"martinez": {"xM": 0}})
        with mock.patch.object(inference, "_project_root",
                               return_value=os.path.dirname(
                                   os.path.dirname(path))):
            stale = inference.audit_overrides(DUPLICATE)
        self.assertEqual(len(stale), 1)
        self.assertIn("share this web_name", stale[0]["reason"])
        self.assertIn("419", stale[0]["reason"])

    def test_id_keyed_entry_that_is_suppressing_a_fit_starter_is_flagged(self):
        path = _write_overrides({"martinez-utd": {"id": 419, "xM": 0}})
        with mock.patch.object(inference, "_project_root",
                               return_value=os.path.dirname(
                                   os.path.dirname(path))):
            stale = inference.audit_overrides(DUPLICATE)
        self.assertEqual(len(stale), 1)
        self.assertIn("suppresses", stale[0]["reason"])

    def test_unknown_id_is_flagged(self):
        path = _write_overrides({"ghost": {"id": 9999, "xM": 0}})
        with mock.patch.object(inference, "_project_root",
                               return_value=os.path.dirname(
                                   os.path.dirname(path))):
            stale = inference.audit_overrides(DUPLICATE)
        self.assertEqual(len(stale), 1)
        self.assertIn("not in the live API pool", stale[0]["reason"])


if __name__ == "__main__":
    unittest.main()
