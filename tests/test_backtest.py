import unittest
import pandas as pd
import numpy as np
import os
import sys

# Ensure src is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from backtest import run_walk_forward_backtest

class TestBacktest(unittest.TestCase):
    def test_run_walk_forward_backtest_interface(self):
        # Test that run_walk_forward_backtest runs and returns a DataFrame with expected columns
        df = run_walk_forward_backtest(start_gw=2, end_gw=3)
        self.assertIsInstance(df, pd.DataFrame)
        expected_cols = ["element", "total_points", "round", "predicted_points"]
        for col in expected_cols:
            self.assertIn(col, df.columns)

if __name__ == "__main__":
    unittest.main()
