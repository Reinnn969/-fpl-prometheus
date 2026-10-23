"""Every price and transfer number in the dashboard must mean what it says.

A Data Integrity Sweep against the live API found three defects:

1. The transfer table showed no prices at all, so a manager could not check
   what a move actually costs. Sell price (what you bank) and buy price (what
   you pay) are different numbers for the same player, and FPL refunds only
   half of any rise.
2. `ft_used` was filled from the solver's `ft_available`, so the field named
   "used" held "available". Harmless only while nothing rendered it.
3. The squad table's "Harga" column summed to 101.5m (now_cost) while the
   Akun panel said 100.3m (sell value) — the same 1.2m gap that started this,
   reappearing inside one document.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "src")))

import html_dashboard as hd  # noqa: E402


def test_transfer_table_shows_sell_and_buy_price():
    """GW9: sell B.Fernandes at 11.8, buy Rogers at 8.0."""
    plan = [{
        "gw": "gw9", "transfers_out": ["B.Fernandes"],
        "transfers_in": ["Rogers"], "hit_cost": 0, "captain": "Haaland",
        "out_prices_m": [11.8], "in_prices_m": [8.0],
    }]
    out = hd.render_transfer_table(plan)

    assert "11.8" in out, "the sell price must be visible"
    assert "8.0" in out, "the buy price must be visible"


def test_transfer_table_without_prices_still_renders():
    """Legacy export: no price fields, but the move is still readable."""
    plan = [{"gw": "gw9", "transfers_out": ["A"], "transfers_in": ["B"],
             "hit_cost": 0, "captain": "C"}]
    out = hd.render_transfer_table(plan)

    assert "A" in out and "B" in out


def test_transfer_table_marks_a_gw_with_no_moves():
    plan = [{"gw": "gw8", "transfers_out": [], "transfers_in": [],
             "hit_cost": 0, "captain": "Haaland",
             "out_prices_m": [], "in_prices_m": []}]
    out = hd.render_transfer_table(plan)

    assert "gw8".upper() in out.upper()


def test_squad_table_can_show_sell_price_column():
    """The squad table's price must be the same basis as the Akun panel."""
    squad = [{"element_id": 1, "name": "Raya", "position": "GKP",
              "team": "ARS", "price_m": 6.1, "sell_price_m": 6.0,
              "ownership_pct": 45.0, "squad_role": "starter",
              "predicted_points_per_gw": {"gw8": 4.6}}]
    out = hd.render_squad_table(squad, ["gw8"])

    assert "6.0" in out, "sell price must be shown"
    assert "6.1" in out, "current price is still useful context"
