"""The dashboard's Akun panel must agree with its Rencana panel.

`render_akun` read `last_deadline_value` from the FPL entry API, which is the
value at the LAST deadline — it does not know about a transfer made after it.
On GW8 that showed £101.7m while the plan (correctly priced at sell value)
worked from £100.7m, so one dashboard displayed two different budgets.

The export already carries the solved squad, so the panel reads its own
numbers from there and only falls back to the API when they are absent.
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "src")))

import html_dashboard as hd  # noqa: E402


def _export(**meta):
    return {"meta": meta, "squad": [], "transfer_plan": [],
            "chip_timing": [], "all_players": []}


def _entry(value_tenths=1017, bank_tenths=4):
    return {
        "summary_overall_rank": 1_208_798,
        "summary_overall_points": 475,
        "last_deadline_value": value_tenths,
        "last_deadline_bank": bank_tenths,
        "name": "Rafi",
        "player_first_name": "Rafi",
        "player_last_name": "Aja",
    }


def test_akun_uses_sell_value_from_export_not_stale_api_value():
    """101.7m from the API is stale; the export says 100.3m sell value."""
    html = hd.render_akun(_entry(), _export(squad_value_m=100.3, bank_m=0.4))

    assert "£100.3m" in html, "must show the sell-value squad total"
    assert "£101.7m" not in html, "stale last_deadline_value must not appear"
    assert "£0.4m" in html


def test_akun_falls_back_to_api_when_export_has_no_value():
    html = hd.render_akun(_entry(), _export())

    assert "£101.7m" in html, "offline/legacy export: keep the API figure"
    assert "£0.4m" in html


def test_akun_shows_dashes_when_no_entry_and_no_export_value():
    html = hd.render_akun(None, _export())

    assert "£" not in html, "no data anywhere: show dashes, never a guess"
    assert html.count("—") >= 4
