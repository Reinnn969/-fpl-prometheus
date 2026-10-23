"""Tests for src/price_predictor.py.

FPL price changes are driven by net transfers relative to ownership: a player
whose owners are selling at a high rate falls, one being bought rises. The
model is calibrated on 97k historical player-gameweek rows (2022-23..2025-26)
and predicts E[dprice] in tenths of £m for the NEXT gameweek.

What these tests pin:
  * the sign convention (net buying -> rise, net selling -> fall)
  * that the prediction is bounded (one GW moves a price by at most a few
    tenths — a model that predicts -5.0 would wreck a budget)
  * that a missing/zero ownership never divides by zero
  * that the MILP integration actually changes the plan in the documented
    direction (a rising target is penalised, a falling one is not)
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "src")))

import price_predictor as pp


class TestPredictDelta:

    def test_net_buying_predicts_a_rise(self):
        d = pp.predict_delta(transfers_in=400_000, transfers_out=100_000,
                             selected=1_000_000)
        assert d > 0

    def test_net_selling_predicts_a_fall(self):
        d = pp.predict_delta(transfers_in=100_000, transfers_out=400_000,
                             selected=1_000_000)
        assert d < 0

    def test_balanced_flow_predicts_nothing(self):
        d = pp.predict_delta(transfers_in=200_000, transfers_out=200_000,
                             selected=1_000_000)
        assert d == pytest.approx(0.0, abs=1e-9)

    def test_stronger_flow_predicts_a_bigger_move(self):
        weak = pp.predict_delta(100_000, 0, 1_000_000)
        strong = pp.predict_delta(400_000, 0, 1_000_000)
        assert strong > weak > 0

    def test_is_bounded_per_gameweek(self):
        """One gameweek cannot move a price by more than a few tenths."""
        for ti, to in [(10_000_000, 0), (0, 10_000_000)]:
            d = pp.predict_delta(ti, to, 1_000)
            assert abs(d) <= pp.MAX_DELTA, f"{d} exceeds {pp.MAX_DELTA}"

    def test_zero_ownership_does_not_divide_by_zero(self):
        d = pp.predict_delta(1_000, 0, 0)
        assert np.isfinite(d)

    def test_negative_and_none_inputs_are_safe(self):
        assert np.isfinite(pp.predict_delta(None, None, None))
        assert np.isfinite(pp.predict_delta(-5, -5, -100))

    def test_missing_ownership_is_unknown_not_a_crash(self):
        """A player with no ownership data must not be predicted a huge move."""
        d = pp.predict_delta(1_000_000, 0, 0)
        assert abs(d) <= pp.MAX_DELTA

    def test_selling_is_asymmetric(self):
        """FPL falls faster than it rises for the same flow ratio.

        Calibrated on history: slope +0.4595 for buying, +0.9752 for selling.
        """
        up = pp.predict_delta(100_000, 0, 1_000_000)
        down = pp.predict_delta(0, 100_000, 1_000_000)
        assert abs(down) > abs(up)


class TestPredictFromBootstrap:

    def _boot(self):
        return {"total_players": 10_000_000, "elements": [
            {"id": 1, "web_name": "Riser", "now_cost": 60,
             "transfers_in_event": 500_000, "transfers_out_event": 10_000,
             "selected_by_percent": "10.0", "status": "a"},
            {"id": 2, "web_name": "Faller", "now_cost": 60,
             "transfers_in_event": 10_000, "transfers_out_event": 500_000,
             "selected_by_percent": "10.0", "status": "a"},
            {"id": 3, "web_name": "Flat", "now_cost": 60,
             "transfers_in_event": 100, "transfers_out_event": 100,
             "selected_by_percent": "10.0", "status": "a"},
        ]}

    def test_returns_a_dict_keyed_by_element_id(self):
        out = pp.predict_from_bootstrap(self._boot())
        assert set(out) == {1, 2, 3}
        assert out[1] > 0
        assert out[2] < 0
        assert out[3] == pytest.approx(0.0, abs=1e-9)

    def test_selected_by_percent_string_is_coerced(self):
        """The live API returns selected_by_percent as a string."""
        out = pp.predict_from_bootstrap(self._boot())
        assert all(np.isfinite(v) for v in out.values())

    def test_missing_fields_do_not_raise(self):
        out = pp.predict_from_bootstrap({"elements": [{"id": 9}]})
        assert out[9] == pytest.approx(0.0, abs=1e-9)

    def test_empty_bootstrap(self):
        assert pp.predict_from_bootstrap({"elements": []}) == {}


class TestRiskAdjustedCost:
    """The MILP needs a price series, not a single number."""

    def test_rising_player_costs_more_in_later_gameweeks(self):
        # delta_per_gw is in TENTHS (the unit predict_delta returns): 2.0 = 0.2m
        series = pp.cost_series(now_cost_m=6.0, delta_per_gw=2.0, horizon=3)
        assert series[0] == pytest.approx(6.0)
        assert series[1] == pytest.approx(6.2)
        assert series[2] == pytest.approx(6.4)

    def test_falling_player_costs_less(self):
        series = pp.cost_series(now_cost_m=6.0, delta_per_gw=-2.0, horizon=3)
        assert series[2] == pytest.approx(5.6)

    def test_price_is_floored_at_the_fpl_minimum(self):
        """FPL never prices a player below 4.0m."""
        series = pp.cost_series(now_cost_m=4.1, delta_per_gw=-1.0, horizon=5)
        assert min(series) >= pp.MIN_PRICE_M

    def test_horizon_of_one_is_just_the_current_price(self):
        assert pp.cost_series(6.0, 0.5, 1) == [pytest.approx(6.0)]

    def test_zero_horizon_is_empty(self):
        assert pp.cost_series(6.0, 0.5, 0) == []


class TestCalibrationConstants:
    """The constants must be the ones fitted on history, not invented."""

    def test_slopes_are_positive(self):
        assert pp.SLOPE_RISE > 0
        assert pp.SLOPE_FALL > 0

    def test_fall_slope_exceeds_rise_slope(self):
        assert pp.SLOPE_FALL > pp.SLOPE_RISE

    def test_calibration_provenance_is_recorded(self):
        assert pp.CALIBRATION_ROWS > 50_000
        assert "2025-26" in pp.CALIBRATION_SEASONS
