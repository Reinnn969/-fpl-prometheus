"""Tests for the play-probability multiplier (src/play_prob.py).

The bug these exist to prevent: an early calibration was
`y = slope * (prod * p30) + intercept` with intercept ~1.03, fitted on played
rows only. On the live GW8 pool that gave every injured and benched player a
free 1.03 points — 174 of 668 players landed exactly on that floor, including
players with `chance_of_playing_next_round = 0`. The adopted form is
`y = p30 * (slope * prod + intercept)`, which is zero-preserving.
"""

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import play_prob


class _FakeBooster:
    def __init__(self, p):
        self._p = p

    def predict(self, X, num_iteration=None):
        return np.full(len(X), self._p)


def _fake_loaded(p, slope=0.87, intercept=0.92):
    meta = {"features": list(play_prob.EXTRA_COLS),
            "calibration": {"slope": slope, "intercept": intercept}}
    return (_FakeBooster(p), meta)


@pytest.fixture
def fake_model(monkeypatch):
    def install(p, slope=0.87, intercept=0.92):
        monkeypatch.setattr(play_prob, "load",
                            lambda: _fake_loaded(p, slope, intercept))
        monkeypatch.setattr(play_prob, "available", lambda: True)
    return install


def _rows(n=3):
    import pandas as pd
    return pd.DataFrame({c: np.zeros(n) for c in play_prob.EXTRA_COLS})


def test_apply_is_zero_preserving(fake_model):
    """p=0 must give exactly 0, never the calibration intercept."""
    fake_model(0.0)
    out, info = play_prob.apply(_rows(), np.array([2.0, 3.0, 5.0]))
    assert np.allclose(out, 0.0), f"got {out}"
    assert info is not None


def test_apply_never_returns_the_bare_intercept(fake_model):
    """No player may land on a constant floor — the original defect."""
    fake_model(1e-9)
    out, _ = play_prob.apply(_rows(), np.array([0.0, 2.0, 4.0]))
    assert np.all(out < 1e-6), f"got {out}"


def test_apply_scales_with_probability(fake_model):
    """Higher P(plays) must never produce a lower prediction."""
    fake_model(0.9)
    hi, _ = play_prob.apply(_rows(), np.array([4.0]))
    fake_model(0.3)
    lo, _ = play_prob.apply(_rows(), np.array([4.0]))
    assert hi[0] > lo[0]


def test_apply_matches_documented_formula(fake_model):
    fake_model(0.5, slope=0.8, intercept=1.0)
    out, _ = play_prob.apply(_rows(), np.array([3.0]))
    assert out[0] == pytest.approx(0.5 * (0.8 * 3.0 + 1.0))


def test_missing_model_is_a_noop(monkeypatch):
    monkeypatch.setattr(play_prob, "load", lambda: None)
    base = np.array([1.5, 2.5])
    out, info = play_prob.apply(_rows(), base)
    assert np.allclose(out, base)
    assert info is None


def test_probability_skips_when_features_missing(fake_model):
    """A partial row set is worse than no adjustment: return None, not 0s."""
    import pandas as pd
    fake_model(0.5)
    partial = pd.DataFrame({play_prob.EXTRA_COLS[0]: [0.0, 1.0]})
    assert play_prob.probability(partial) is None


def test_extra_history_features_uses_bench_rows():
    """Bench rows must stay in the windows — that is what training saw."""
    hist = [{"minutes": 90, "starts": 1},
            {"minutes": 0, "starts": 0},
            {"minutes": 0, "starts": 0}]
    f = play_prob.extra_history_features(hist)
    assert f["prev_minutes"] == 0.0
    assert f["prev_played"] == 0.0
    assert f["rolling_3_avg_starts"] == pytest.approx(1 / 3)


def test_extra_history_features_empty_history():
    f = play_prob.extra_history_features([])
    assert all(np.isnan(v) for v in f.values())


def test_production_meta_uses_the_zero_preserving_form():
    """Guard the shipped artifact, not just the code path."""
    path = os.path.join(os.path.dirname(__file__), "..", "models",
                        "play_prob_meta.json")
    if not os.path.exists(path):
        pytest.skip("play_prob_meta.json not present")
    with open(path) as f:
        meta = json.load(f)
    assert meta["calibration"]["form"] == "p30 * (slope * prod + intercept)"
    assert meta["calibration"]["slope"] > 0
