import pandas as pd
import os, sys
sys.path.insert(0, os.path.abspath("src"))
from feature_engine import _add_season_order, _compute_rolling_features, _compute_std_features, _clean_raw

processed = os.path.abspath("data/processed")
df = pd.read_csv(os.path.join(processed, "training_data.csv"))
df = _clean_raw(df)

elem = 19
sub = df[df["element"] == elem].copy()
feat = _compute_rolling_features(sub)
feat = _compute_std_features(feat)
feat = _add_season_order(feat)
feat = feat.sort_values(["element", "season_order", "round"]).reset_index(drop=True)

# Manual rolling across seasons (per-group within element, which = full series here)
feat["r3_manual"] = feat["total_points"].rolling(3, min_periods=1).mean().shift(1)

# Manual STD: cummean WITHIN season, shifted within season
g = feat.groupby("season")
feat["cnt"] = g.cumcount() + 1
feat["csum"] = g["total_points"].cumsum()
feat["std_manual"] = feat.groupby("season").apply(
    lambda x: (x["total_points"].cumsum() / pd.Series(range(1, len(x) + 1), index=x.index)).shift(1)
).sort_index().values

m1 = (feat["rolling_3_avg_total_points"] - feat["r3_manual"]).abs() > 1e-9
m2 = (feat["std_avg_total_points"] - feat["std_manual"]).abs() > 1e-9
print(f"Rolling_3 mismatches (across-season): {int(m1.sum())}/{len(feat)}")
print(f"STD mismatches (within-season shift): {int(m2.sum())}/{len(feat)}")
if m2.any():
    print(feat[m2][["season","round","total_points","std_avg_total_points","std_manual"]])

# Verify STD at season GW1 is NaN (no prior data in season), not bleed
feat_s = feat.sort_values(["season_order","round"])
print()
print("=== STD at each season's GW1 (should be NaN or its own first value) ===")
for season in feat_s["season"].unique():
    first = feat_s[feat_s["season"]==season].iloc[0]
    print(f"  {season} GW{int(first['round'])}: std_avg_points={first['std_avg_total_points']}")
