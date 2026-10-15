"""
evaluate_accuracy.py — Evaluate model accuracy (MAE, RMSE) using Walk-Forward Validation.
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from backtest import run_walk_forward_backtest

def main():
    print("=== FPL PREDICTOR — BACKTESTING & ACCURACY EVALUATION ===")
    eval_df = run_walk_forward_backtest(start_gw=2, end_gw=6)

    if eval_df.empty:
        print("No evaluation data generated.")
        return

    actuals = eval_df["total_points"]
    preds = eval_df["predicted_points"]

    mae = np.mean(np.abs(actuals - preds))
    rmse = np.sqrt(np.mean((actuals - preds) ** 2))

    print(f"\nEvaluation Results (GW2 - GW6):")
    print(f"  Total predictions evaluated: {len(eval_df)}")
    print(f"  Mean Absolute Error (MAE): {mae:.3f}")
    print(f"  Root Mean Square Error (RMSE): {rmse:.3f}")

    # Save evaluation summary
    output_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "processed"))
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "backtest_evaluation.csv")
    eval_df.to_csv(out_path, index=False)
    print(f"Saved detailed backtest evaluation to {out_path}")

if __name__ == "__main__":
    main()
