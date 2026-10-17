#!/usr/bin/env python3
"""
Uji kontrak laporan mingguan: squad yang DITAMPILKAN dan DIKELUARKAN ke laporan
HARUS squad POST-TRANSFER (hasil solver untuk GW berikutnya) — bukan squad saat
ini. Pemain yang di-OUT harus hilang dari pitch/daftar, pemain IN harus muncul.

Referensi HANYA simbol SHIPPED di src/weekly_report.py + src/dashboard_style.py,
tanpa salinan logika, tanpa pytest (pakai stdlib unittest).
"""

import io
import os
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

import pandas as pd

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

import weekly_report as wr  # noqa: E402
from dashboard_style import svg_pitch, _row_slots  # noqa: E402


# --- fixtures: 2 tim, 1 fixture GW7 (team 1 home vs team 2) ----------------
BOOTSTRAP = {
    "teams": [{"id": 1, "short_name": "MUN"}, {"id": 2, "short_name": "MCI"},
              {"id": 3, "short_name": "SUN"}],
    "elements": [{"id": 101, "team": 1}, {"id": 202, "team": 1},
                 {"id": 303, "team": 3}, {"id": 404, "team": 1},
                 {"id": 505, "team": 3}, {"id": 606, "team": 1},
                 {"id": 707, "team": 3}, {"id": 808, "team": 1},
                 {"id": 909, "team": 3}, {"id": 111, "team": 1},
                 {"id": 222, "team": 3}, {"id": 333, "team": 1},
                 {"id": 444, "team": 3}, {"id": 555, "team": 1},
                 {"id": 666, "team": 3}],
}
FIXTURES = [{"event": 7, "team_h": 1, "team_a": 2},
            {"event": 7, "team_h": 3, "team_a": 2}]


def _xi_rows():
    """11 baris XI POST-TRANSFER: Mukiele & Mbeumo IN, Tarkowski/Szoboszlai OUT."""
    spec = [
        (1, "Raya", 101), (2, "Mukiele", 202), (2, "Calafiori", 303),
        (2, "Senesi", 404), (3, "Mbeumo", 505), (3, "B.Fernandes", 606),
        (3, "Sarr", 707), (3, "Rogers", 808), (4, "Haaland", 909),
        (4, "Barry", 111), (4, "Watkins", 222),
    ]
    rows = []
    for i, (pos, name, eid) in enumerate(spec):
        rows.append({"pos": wr.POS_SHORT[pos], "name": name, "team": "MUN",
                     "opponent": "vs MCI (H)", "pred": 5.0 - i * 0.1,
                     "flag": "[C]" if i == 8 else ("[VC]" if i == 4 else ""),
                     "ownership_pct": 1.8, "ownership_tier": "punt",
                     "element_id": eid})
    return rows


def _bench_rows():
    spec = [(1, "Roefs", 333), (2, "De Cuyper", 444), (3, "Ndiaye", 555),
            (4, "Isak", 666)]
    return [{"pos": wr.POS_SHORT[pos], "name": name, "team": "SUN",
             "opponent": "at MCI (A)", "pred": 2.0 - i * 0.2, "flag": "",
             "ownership_pct": 0.4, "ownership_tier": "punt",
             "element_id": eid} for i, (pos, name, eid) in enumerate(spec)]


def _fake_branch():
    return {
        "type": "tidak", "next_gw": 7, "current_gw": 6, "team_id": 1,
        "summary": {"squad_rating": 80, "squad_xi_pts": 40.0,
                    "squad_xi_base": 34.0, "budget": 100.0,
                    "recommendation": ["satu baris rekomendasi"],
                    "chip_timing": [], "chip_callout": None, "notes": []},
        "post_transfer": {"formation": "1-3-4-3", "gw": "gw7",
                          "captain": "Haaland", "vice_captain": "Mbeumo"},
        "squad": {"xi": _xi_rows(), "bench": _bench_rows(), "value": 100.0},
    }


def _out_df():
    return pd.DataFrame({"name": ["A", "B"], "team": ["MUN", "MCI"],
                         "predicted_points": [5.0, 4.0]})


# ---------------------------------------------------------------------------
# 1. Opponent helper
# ---------------------------------------------------------------------------

class OpponentTest(unittest.TestCase):
    def test_home_and_away_wording(self):
        self.assertEqual(wr._opp_for(1, BOOTSTRAP, FIXTURES, 7),
                         "vs MCI (H)")
        self.assertEqual(wr._opp_for(2, BOOTSTRAP, FIXTURES, 7),
                         "at MUN (A)")

    def test_no_fixture_that_gw_is_empty(self):
        self.assertEqual(wr._opp_for(1, BOOTSTRAP, FIXTURES, 8), "")
        self.assertEqual(wr._opp_for(None, BOOTSTRAP, FIXTURES, 7), "")
        self.assertEqual(wr._opp_for(1, BOOTSTRAP, None, 7), "")


# ---------------------------------------------------------------------------
# 2. Rows carry the post-transfer squad + full display data
# ---------------------------------------------------------------------------

class LineupRowsTest(unittest.TestCase):
    def _plan(self):
        """Shaped exactly like optimizer_engine's results[t] (and lopt)."""
        def row(eid, name, pos, pred, cap=False, vc=False):
            return {"id": eid, "name": name, "pos": pos, "pred": pred,
                    "cost": 5.0, "captain": cap, "vice_captain": vc}
        xi = [row(101, "Raya", "GKP", 4.0),
              row(202, "Mukiele", "DEF", 3.2),
              row(505, "Mbeumo", "MID", 4.19, cap=True),
              row(909, "Haaland", "FWD", 6.0, vc=True)]
        bench = [row(333, "Roefs", "GKP", 1.5),
                 row(444, "De Cuyper", "DEF", 1.17)]
        return {"formation": "1-2-2-2", "gw": "gw7", "xi_list": xi,
                "bench_list": bench}

    def test_rows_carry_id_team_opponent_ownership(self):
        xi, bench = wr._lineup_rows(self._plan(), 7, {202: 1.8}, BOOTSTRAP,
                                    FIXTURES)
        self.assertEqual(len(xi), 4)
        self.assertEqual(len(bench), 2)
        muk = next(r for r in xi if r["name"] == "Mukiele")
        self.assertEqual(muk["element_id"], 202)
        self.assertEqual(muk["team"], "MUN")
        self.assertEqual(muk["opponent"], "vs MCI (H)")
        self.assertEqual(muk["ownership_pct"], 1.8)
        self.assertEqual(muk["ownership_tier"], "punt")
        self.assertEqual(muk["flag"], "")
        self.assertEqual(muk["pred"], 3.2)

    def test_captain_and_vice_flags(self):
        xi, _ = wr._lineup_rows(self._plan(), 7, {}, BOOTSTRAP, FIXTURES)
        flags = {r["name"]: r["flag"] for r in xi}
        self.assertEqual(flags["Mbeumo"], "[C]")
        self.assertEqual(flags["Haaland"], "[VC]")
        self.assertEqual(flags["Raya"], "")

    def test_post_transfer_squad_replaces_out_players(self):
        """Tarkowski & Szoboszlai OUT -> absen; Mukiele & Mbeumo IN -> hadir."""
        xi, bench = wr._lineup_rows(self._plan(), 7, {}, BOOTSTRAP, FIXTURES)
        names = [r["name"] for r in xi + bench]
        self.assertIn("Mukiele", names)
        self.assertIn("Mbeumo", names)
        self.assertNotIn("Tarkowski", names)
        self.assertNotIn("Szoboszlai", names)

    def test_rows_without_id_are_dropped_not_duplicated(self):
        plan = {"xi_list": [{"name": "Ghost", "pos": "DEF", "pred": 1.0}],
                "bench_list": []}
        xi, bench = wr._lineup_rows(plan, 7, {}, BOOTSTRAP, FIXTURES)
        self.assertEqual(xi, [])
        self.assertEqual(bench, [])


# ---------------------------------------------------------------------------
# 2b. Fallback rows: the pre-transfer squad renders the same display fields
# ---------------------------------------------------------------------------

class SquadMarkupTest(unittest.TestCase):
    """`_squad_markup` feeds the console XI / pitch whenever the MILP has no
    solution, so its rows must carry team + opponent like `_lineup_rows`."""

    def _sqa(self):
        start = pd.DataFrame([
            {"element_id": 101, "name": "Raya", "position": "GKP",
             "pred": 4.0, "is_captain": False, "is_vice_captain": False,
             "team_id": 1},
            {"element_id": 202, "name": "Mukiele", "position": "DEF",
             "pred": 3.2, "is_captain": True, "is_vice_captain": False,
             "team_id": 3},
        ])
        bench = pd.DataFrame([
            {"element_id": 333, "name": "Roefs", "position": "GKP",
             "pred": 1.5, "is_captain": False, "is_vice_captain": False,
             "team_id": 2},
        ])
        return {"starting": start, "bench": bench}

    def test_rows_carry_team_opponent_and_ownership(self):
        xi, bench = wr._squad_markup(self._sqa(), {202: 1.8}, BOOTSTRAP,
                                     FIXTURES, 7)
        raya = next(r for r in xi if r["name"] == "Raya")
        self.assertEqual(raya["team"], "MUN")
        self.assertEqual(raya["opponent"], "vs MCI (H)")
        self.assertEqual(raya["flag"], "")
        muk = next(r for r in xi if r["name"] == "Mukiele")
        self.assertEqual(muk["team"], "SUN")
        self.assertEqual(muk["opponent"], "vs MCI (H)")
        self.assertEqual(muk["flag"], "[C]")
        self.assertEqual(muk["ownership_pct"], 1.8)
        self.assertEqual(bench[0]["team"], "MCI")
        self.assertEqual(bench[0]["opponent"], "at MUN (A)")

    def test_no_bootstrap_still_yields_rows(self):
        xi, _ = wr._squad_markup(self._sqa(), {})
        self.assertEqual(len(xi), 2)
        self.assertEqual(xi[0]["team"], "")
        self.assertEqual(xi[0]["opponent"], "")

    def test_missing_element_id_becomes_none_not_crash(self):
        sqa = self._sqa()
        sqa["starting"].loc[0, "element_id"] = None
        xi, _ = wr._squad_markup(sqa, {}, BOOTSTRAP, FIXTURES, 7)
        self.assertIsNone(xi[0]["element_id"])
        self.assertEqual(xi[0]["ownership_pct"], 0.0)


# ---------------------------------------------------------------------------
# 3. Position normalisation
# ---------------------------------------------------------------------------
class PosNumTest(unittest.TestCase):
    def test_accepts_int_and_short_string(self):
        for v, want in ((1, 1), ("GKP", 1), ("GK", 1), ("DEF", 2),
                        ("MID", 3), ("FWD", 4), (4, 4)):
            self.assertEqual(wr._pnum(v), want, v)

    def test_unknown_is_zero(self):
        self.assertEqual(wr._pnum(None), 0)
        self.assertEqual(wr._pnum("XYZ"), 0)


# ---------------------------------------------------------------------------
# 4. CLI: explicit post-transfer XI + bench sub order
# ---------------------------------------------------------------------------

class CliPostTransferTest(unittest.TestCase):
    def _stdout(self, branch):
        buf = io.StringIO()
        with redirect_stdout(buf):
            wr._print_ringkasan(7, 6, _out_df(), branch)
        return buf.getvalue()

    def test_starting_xi_grouped_by_position_with_opponent(self):
        txt = self._stdout(_fake_branch())
        self.assertIn("SQUAD POST-TRANSFER", txt)
        self.assertIn("1-3-4-3", txt)
        for pos in ("GK", "DEF", "MID", "FWD"):
            self.assertRegex(txt, rf"(?m)^\s*{pos}\s+\S")
        self.assertIn("vs MCI (H)", txt)
        self.assertIn("[C]", txt)
        self.assertIn("[VC]", txt)
        self.assertIn("Mukiele", txt)
        self.assertNotIn("Tarkowski", txt)

    def test_bench_sub_order_labels(self):
        txt = self._stdout(_fake_branch())
        self.assertIn("BENCH SUB ORDER", txt)
        for lbl in ("Sub GK", "Sub 1", "Sub 2", "Sub 3"):
            self.assertIn(lbl, txt)

    def test_missing_post_transfer_falls_back_to_current_squad_label(self):
        br = _fake_branch()
        br["post_transfer"] = None
        txt = self._stdout(br)
        self.assertIn("SQUAD SAAT INI", txt)


# ---------------------------------------------------------------------------
# 5. HTML dashboard: post-transfer pitch + no duplicated chip subtitle
# ---------------------------------------------------------------------------

class DashboardHtmlTest(unittest.TestCase):
    def _html(self, branch):
        out = pd.DataFrame({"name": ["A"], "team": ["MUN"],
                            "position": [3], "predicted_points": [5.0]})
        with tempfile.TemporaryDirectory() as d:
            path = wr.generate_weekly_dashboard(branch, out, d)
            with open(path, encoding="utf-8") as f:
                return f.read()

    def test_pitch_shows_post_transfer_squad_and_opponent(self):
        html = self._html(_fake_branch())
        self.assertIn("Mukiele", html)
        self.assertNotIn("Tarkowski", html)
        self.assertIn("vs MCI (H)", html)
        self.assertIn("Sub GK", html)

    def test_chip_callout_subtitle_not_duplicated(self):
        """The disclaimer must appear once, not twice.

        `_chip_callout` used to bake the sentence into `text` while the HTML
        renderer set the same sentence as the sub-line, so the dashboard printed
        it twice; the renderer then suppressed its own copy by string-matching
        the wording. Driving the real producer keeps the two in step.
        """
        cc = wr._chip_callout({"avail": ["bench_boost"], "evals": {
            "bench_best": {"gw": 7, "bench_pts": 3.5}}}, next_gw=7)
        self.assertEqual(cc["type"], "recommend")

        br = _fake_branch()
        br["summary"]["chip_callout"] = cc
        html = self._html(br)
        self.assertEqual(html.count("tetap di tangan kamu"), 1,
                         "disclaimer rendered twice")
        self.assertIn("Bench Boost", html)


# ---------------------------------------------------------------------------
# 6. Pitch SVG: symmetric, non-overlapping cards for every formation
# ---------------------------------------------------------------------------

class PitchLayoutTest(unittest.TestCase):
    WIDTH = 680

    def test_centres_symmetric_about_pitch_centre(self):
        inner = self.WIDTH - 2 * 14
        for n in range(1, 6):
            slots = _row_slots(n, inner, 14, 140, 8)
            centres = [cx for cx, _ in slots]
            self.assertAlmostEqual(sum(centres) / n, self.WIDTH / 2, places=6)
            # mirror: centre_i == width - centre_{n-1-i}
            for i, cx in enumerate(centres):
                self.assertAlmostEqual(cx, self.WIDTH - centres[n - 1 - i],
                                       places=6)

    def test_cards_never_overlap(self):
        inner = self.WIDTH - 2 * 14
        for n in range(1, 6):
            slots = _row_slots(n, inner, 14, 140, 8)
            for i in range(1, n):
                left = slots[i][0] - slots[i][1] / 2
                right_prev = slots[i - 1][0] + slots[i - 1][1] / 2
                self.assertGreaterEqual(left - right_prev, 7.9, f"n={n}")

    def test_svg_contains_opponent_and_all_eleven_cards(self):
        players = _xi_rows()
        players = [{"name": r["name"], "pos": wr._pnum(r["pos"]),
                    "pts": r["pred"], "cap": r["flag"] == "[C]",
                    "vc": r["flag"] == "[VC]", "opponent": r["opponent"],
                    "ownership_pct": r["ownership_pct"],
                    "ownership_tier": r["ownership_tier"]} for r in players]
        svg = svg_pitch(players)
        self.assertEqual(len(re.findall(r'rx="12"', svg)), 11)
        self.assertIn("vs MCI (H)", svg)

    def test_five_man_line_renders_five_cards(self):
        players = [{"name": f"D{i}", "pos": 2, "pts": 1.0} for i in range(5)]
        svg = svg_pitch(players)
        self.assertEqual(len(re.findall(r'rx="12"', svg)), 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)