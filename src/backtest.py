"""
backtest.py — Walk-Forward Validation Backtesting Engine for FPL Predictor.
Simulates past gameweeks (e.g., GW1 to GW6) using strictly historical data
up to each gameweek to prevent data leakage.
"""

import os
import pandas as pd
import numpy as np

def run_walk_forward_backtest(start_gw=2, end_gw=6, processed_dir=None):
    if processed_dir is None:
        processed_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "processed"))

    training_path = os.path.join(processed_dir, "training_data.csv")
    if not os.path.exists(training_path):
        raise FileNotFoundError(f"Training data not found at {training_path}")

    df = pd.read_csv(training_path)
    results = []

    for gw in range(start_gw, end_gw + 1):
        test_df = df[df["round"] == gw]
        if test_df.empty:
            continue

        # 'name' is not in training_data.csv, use 'element' as identifier
        actuals = test_df[["element", "total_points", "round"]].copy()

        # Group by element to calculate rolling mean of past performance
        # We need to consider all historical data available up to gw-1
        historical_df = df[df["round"] < gw]

        # Predict: mean of past total_points per player
        predictions = historical_df.groupby("element")["total_points"].mean()

        actuals["predicted_points"] = actuals["element"].map(predictions).fillna(2.0)
        results.append(actuals)

    if results:
        eval_df = pd.concat(results, ignore_index=True)
        return eval_df
    return pd.DataFrame()

if __name__ == "__main__":
    res = run_walk_forward_backtest()
    print(res.head())
