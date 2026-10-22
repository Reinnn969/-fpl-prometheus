"""Ownership features must keep the scale TRAINING used.

`differential_index` and `xg_xa_ownership_ratio` divide by the absolute number
of managers who own a player. Training reads that from `merged_gw.csv`'s
`selected` column; the live bootstrap has no such field — only
`selected_by_percent`.

The serving code used to read `player.get("selected", 0) or 0`, which is 0 for
EVERY player, so both features collapsed into pure functions of recent form:

    differential_index = (r3 + 1) / (0 + 1) * 1000 = (r3 + 1) * 1000

Consequences measured on GW8 before the fix:
  - median differential_index 3000 (training p50 0.04, p99 2.53)
  - corr(differential_index, rolling_3_avg_total_points) = +1.000
    (training: +0.004)
  - 65% of players moved >30 ranks; ridge's negative coefficient on the
    feature punished in-form players harder the better they played, which is
    why the GW8 plan sold Groß (r3 8.33) for King (r3 2.00).

These tests pin the SCALE and the INDEPENDENCE, not any specific player.
"""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "src")))
from inference import player_selected_count            # noqa: E402


TOTAL_PLAYERS = 11_144_208


def _player(pct):
    """A live-bootstrap element: has selected_by_percent, NOT `selected`."""
    return {"web_name": "Test", "selected_by_percent": str(pct)}


class TestPlayerSelectedCount(unittest.TestCase):
    def test_reconstructs_absolute_count(self):
        # 45.5% of 11.14M managers
        self.assertAlmostEqual(
            player_selected_count(_player(45.5), TOTAL_PLAYERS),
            0.455 * TOTAL_PLAYERS, places=3)

    def test_matches_training_scale_for_a_star(self):
        # Haaland sits at ~76.8%, i.e. ~8.3M managers in 2024-25 training data.
        got = player_selected_count(_player(76.8), TOTAL_PLAYERS)
        self.assertGreater(got, 8_000_000)
        self.assertLess(got, 9_000_000)

    def test_missing_fields_do_not_crash(self):
        self.assertEqual(player_selected_count({}, TOTAL_PLAYERS), 0.0)
        self.assertEqual(player_selected_count({"selected_by_percent": None},
                                               TOTAL_PLAYERS), 0.0)
        self.assertEqual(player_selected_count({"selected_by_percent": "n/a"},
                                               TOTAL_PLAYERS), 0.0)
        self.assertEqual(player_selected_count(_player(10.0), None), 0.0)

    def test_never_reads_the_training_only_selected_key(self):
        """A `selected` key must be IGNORED — it is absent live, and honouring
        it would re-introduce two code paths with different scales."""
        p = {"selected": 5_000_000, "selected_by_percent": "10.0"}
        self.assertAlmostEqual(player_selected_count(p, TOTAL_PLAYERS),
                               0.10 * TOTAL_PLAYERS, places=3)


class TestDifferentialIndexScale(unittest.TestCase):
    """The formula itself must produce training-scale numbers from live fields."""

    def test_form_alone_cannot_explode_the_feature(self):
        # A player with NO owners: 0.0% of managers -> sel = 0.
        sel = player_selected_count(_player(0.0), TOTAL_PLAYERS)
        di = (8.33 + 1.0) / (sel + 1.0) * 1000.0
        # Before the fix this same expression ran with sel=0 for a player
        # owned by 5M managers and still produced 9333. Now zero-ownership is
        # the ONLY way to get the large value, which is what training saw.
        self.assertGreater(di, 1000)

    def test_owned_player_stays_near_training_p99(self):
        # Groß: r3 8.33 at 45.5% ownership -> training-scale, well under p99.9.
        sel = player_selected_count(_player(45.5), TOTAL_PLAYERS)
        di = (8.33 + 1.0) / (sel + 1.0) * 1000.0
        self.assertLess(di, 1.0)

    def test_independent_of_form_for_typical_players(self):
        """With real ownership the feature is dominated by 1/selected, so it
        must NOT be a monotone function of form. This is the regression the
        old code failed: corr was exactly +1.000."""
        rows = []
        for pct, r3 in [(45.5, 8.33), (76.8, 8.33), (18.5, 2.00),
                        (4.7, 2.00), (9.6, 4.33), (48.2, 4.33),
                        (11.3, 1.33), (2.0, 6.00)]:
            sel = player_selected_count(_player(pct), TOTAL_PLAYERS)
            rows.append({"pct": pct, "r3": r3,
                         "di": (r3 + 1.0) / (sel + 1.0) * 1000.0})
        d = pd.DataFrame(rows)
        corr = d.di.corr(d.r3)
        self.assertLess(abs(corr), 0.9,
                        f"differential_index is collinear with form (r={corr:.3f})")


class TestServingPathsAgree(unittest.TestCase):
    """Both serve paths must call the SAME helper — a copied formula is how
    the two paths drifted in the first place."""

    def test_no_serve_path_reads_selected_directly(self):
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        for rel in ("src/inference.py", "src/multi_gw_forecast.py"):
            with open(os.path.join(root, rel), encoding="utf-8") as fh:
                src = fh.read()
            self.assertNotIn('player.get("selected"', src,
                             f"{rel} still reads the training-only 'selected' "
                             "key — use player_selected_count()")
            self.assertIn("player_selected_count(", src,
                          f"{rel} must build ownership via player_selected_count()")


if __name__ == "__main__":
    unittest.main()
