"""DGW fatigue decay + minute-saturation cap in multi_gw_forecast."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from multi_gw_forecast import (  # noqa: E402
    DGW_MINUTE_SATURATION,
    DGW_SECOND_FIXTURE_DECAY,
    combine_fixture_predictions,
)


def test_single_fixture_player_is_untouched():
    """A normal (non-DGW) player must pass through exactly."""
    out = combine_fixture_predictions([6.0, 9.0], [1, 2])
    assert out[1] == 6.0
    assert out[2] == 9.0


def test_dgw_second_fixture_is_decayed():
    """Decay alone: an asymmetric double where the cap does not bind.

    [10, 4] -> [10, 4*decay] = 12.67, well under the 10*1.67 = 16.67 ceiling,
    so the result is the decay and nothing else.
    """
    out = combine_fixture_predictions([10.0, 4.0], [7, 7])
    assert abs(out[7] - (10.0 + 4.0 * DGW_SECOND_FIXTURE_DECAY)) < 1e-9
    assert out[7] < 14.0, "raw sum must not survive"


def test_dgw_sum_is_capped_at_saturation():
    """Cap alone: a double whose decayed total still exceeds 150 minutes."""
    out = combine_fixture_predictions([10.0, 15.0], [3, 3])
    # decayed [10, 10] = 20 > 10 * 1.667 = 16.67 -> the cap is binding here
    assert abs(out[3] - 10.0 * DGW_MINUTE_SATURATION) < 1e-9
    assert out[3] < 20.0


def test_symmetric_double_is_governed_by_decay_not_capped():
    """The two constants share one minute model, so a mirror double of equal
    fixtures sits exactly on the ceiling: decay decides 1 + d, and d = 60/90
    means 1 + d == 150/90. If the cap were ever set below 1 + decay it would
    silently swallow the fatigue penalty for every realistic DGW."""
    assert DGW_MINUTE_SATURATION >= 1.0 + DGW_SECOND_FIXTURE_DECAY - 1e-12
    out = combine_fixture_predictions([8.0, 8.0], [5, 5])
    assert abs(out[5] - 8.0 * (1.0 + DGW_SECOND_FIXTURE_DECAY)) < 1e-9


def test_blank_and_mixed_players_stay_independent():
    """DGW decay must not leak onto other players in the same array."""
    out = combine_fixture_predictions([4.0, 5.0, 5.0], [1, 2, 2])
    assert out[1] == 4.0
    assert abs(out[2] - (5.0 + 5.0 * DGW_SECOND_FIXTURE_DECAY)) < 1e-9
    assert len(out) == 2


if __name__ == "__main__":
    test_single_fixture_player_is_untouched()
    test_dgw_second_fixture_is_decayed()
    test_dgw_sum_is_capped_at_saturation()
    test_symmetric_double_is_governed_by_decay_not_capped()
    test_blank_and_mixed_players_stay_independent()
    print("test_dgw_decay: 5/5 OK")