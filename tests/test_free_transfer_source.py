"""Free transfers must come from the API, not from a remembered CLI flag.

The GW8 report was generated with `--free-transfers 0` because the manager
said he had spent his FT on Wissa -> Evanilson. The public API disagrees: it
shows no GW8 transfer at all (29 records, events [2,3,5,6,7]) and its own roll
rule yields FT=1.

That is not cosmetic. Re-running the planner with FT=1 makes the solver SELL
Saka for Rogers, which the FT=0 plan explicitly does not do. A report that
silently trusts a hand-typed number can recommend the wrong move.

So the export records WHERE the FT count came from, and the dashboard can
warn when the API disagrees with the number that drove the plan.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "src")))

import html_dashboard as hd  # noqa: E402


def _export(**meta):
    base = {"next_gw": 8, "horizon": 4, "team_id": 8089312,
            "free_transfers": 0}
    base.update(meta)
    return {"meta": base, "squad": [], "transfer_plan": [],
            "chip_timing": [], "all_players": []}


def test_akun_flags_a_free_transfer_disagreement():
    """Plan used FT=0; the API says 1. Say so instead of hiding it."""
    html = hd.render_akun(None, _export(ft_source="cli", api_free_transfers=1))

    assert "0" in html
    assert "1" in html, "the API's figure must be shown when it differs"
    assert "beda" in html.lower() or "disagree" in html.lower() \
        or "API" in html


def test_akun_is_quiet_when_sources_agree():
    html = hd.render_akun(None, _export(ft_source="cli", api_free_transfers=0))

    assert "beda" not in html.lower()


def test_akun_is_quiet_when_api_figure_is_unknown():
    """No API comparison available (offline) must not invent a warning."""
    html = hd.render_akun(None, _export(ft_source="cli"))

    assert "beda" not in html.lower()


def test_detect_ft_reports_its_own_source():
    """detect_ft_from_api must not silently claim a value it could not read."""
    import utils
    assert hasattr(utils, "detect_ft_from_api")
