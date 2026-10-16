import pandas as pd
import numpy as np
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from feature_engine import _compute_rolling_features, ROLLING_CLIP


def test_feature_clipping():
    """The rolling ceiling must be PER COLUMN, not one flat number.

    A flat cap (the 8.0 that used to be here) crushes minutes — 90-minute
    regulars read as 8.0 on the TRAINING path while the serving paths leave
    them at 90.0, which is silent train/serve skew.
    """
    df = pd.DataFrame({
        "element": [1, 1, 1],
        "season": ["2024-25"] * 3,
        "round": [1, 2, 3],
        "total_points": [20, 24, 2],  # rolling3 @ r3 = mean(20,24) = 22.0
        "minutes": [90, 90, 90],      # rolling3 @ r3 = 90.0 — must survive
        "bps": [10, 77, 10],          # rolling3 @ r3 = mean(10,77) = 43.5
    })
    processed = _compute_rolling_features(df)
    r3 = processed.loc[processed["round"] == 3].iloc[0]

    # minutes: a 90-minute history stays 90 — never clipped
    assert r3["rolling_3_avg_minutes"] == 90.0, (
        f"minutes must not be clipped below its own ceiling, got "
        f"{r3['rolling_3_avg_minutes']}")

    # total_points: spike capped at 15 (22.0 -> 15.0)
    assert r3["rolling_3_avg_total_points"] == 15.0, (
        f"expected total_points capped at 15.0, got "
        f"{r3['rolling_3_avg_total_points']}")

    # bps: capped at 40 (43.5 -> 40.0)
    assert r3["rolling_3_avg_bps"] == 40.0, (
        f"expected bps capped at 40.0, got {r3['rolling_3_avg_bps']}")


def test_rolling_clip_covers_every_source_column():
    """Every rolling source stat needs an explicit ceiling — a missing key
    would silently leave that column uncapped on the training path."""
    from feature_engine import ROLLING_SOURCE_COLS
    missing = [c for c in ROLLING_SOURCE_COLS if c not in ROLLING_CLIP]
    assert not missing, f"no rolling clip ceiling defined for: {missing}"
    assert all(v > 0 for v in ROLLING_CLIP.values())


if __name__ == "__main__":
    test_feature_clipping()
    test_rolling_clip_covers_every_source_column()
    print("ok")