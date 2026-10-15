import pandas as pd
import numpy as np
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from feature_engine import _compute_rolling_features

def test_feature_clipping():
    df = pd.DataFrame({
        "element": [1, 1, 1],
        "season": ["2024-25"] * 3,
        "round": [1, 2, 3],
        "total_points": [2, 24, 2]
    })
    processed = _compute_rolling_features(df)
    # Without clipping, rolling 3 avg at round 3 would be (2+24)/2 = 13.0
    # With clipping (e.g. z-score or cap on rolling source stats), it should be lower.
    val = processed.loc[processed["round"] == 3, "rolling_3_avg_total_points"].iloc[0]
    assert val < 10.0, f"Expected rolling average to be smoothed/clipped below 10.0, got {val}"
