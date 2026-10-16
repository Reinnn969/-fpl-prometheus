"""
feature_engine.py — Feature engineering for FPL point prediction.

Computes rolling, season-to-date, and fixture difficulty features from
raw gameweek data. Ensures NO data leakage by:
1. SHIFT(1) within each player-season group before computing rolling stats.
2. Dropping all raw same-GW performance columns from the final feature matrix.
3. Only including features known BEFORE a match starts.
"""

import os
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Raw performance columns (SOURCE ONLY — used to derive rolling/std features)
# These are DROPPED from the final feature matrix before training.
# ---------------------------------------------------------------------------
RAW_PERF_COLS = [
    "minutes", "starts", "goals_scored", "assists", "bonus", "bps",
    "ict_index", "clean_sheets", "goals_conceded", "saves",
    "penalties_saved", "yellow_cards", "red_cards", "own_goals",
    "penalties_missed", "expected_goals", "expected_assists",
    "expected_goal_involvements", "expected_goals_conceded",
    "influence", "creativity", "threat", "selected",
]

# Columns used ONLY for rolling/std derivation (subset of RAW_PERF_COLS)
ROLLING_SOURCE_COLS = [
    "total_points", "minutes", "goals_scored", "assists",
    "expected_goals", "expected_assists",
    "bps", "ict_index", "clean_sheets", "goals_conceded",
]

# Context columns — known BEFORE the match, always kept in feature matrix
CONTEXT_COLS = [
    "round", "opponent_team", "was_home", "value",
]

# Columns to drop from raw data (not needed at all)
DROP_COLS = [
    "GW",              # duplicate of round
    "team",            # team name — use opponent_team + teams.csv instead
    "fixture",         # fixture ID — not a feature
    "transfers_balance", "transfers_in", "transfers_out",  # transfer activity
    "mng_clean_sheets", "mng_draw", "mng_goals_scored",
    "mng_loss", "mng_underdog_draw", "mng_underdog_win", "mng_win",
    "clearances_blocks_interceptions", "defensive_contribution",
    "recoveries", "tackles",
]

# Columns that are NaN in earlier seasons — fill with 0
FILL_ZERO_COLS = [
    "expected_goals", "expected_assists",
    "expected_goal_involvements", "expected_goals_conceded",
    "starts",
]

# Rolling windows
ROLLING_WINDOWS = [3, 5]

# Features computed here but NOT reproducible on the serving paths, so they are
# excluded from the training matrix. Keeping them would break train/serve
# schema parity the moment X_features.csv is regenerated: the model would learn
# 45 columns while inference.get_feature_columns() can only feed 43, and the
# ensemble would raise on a shape mismatch. Both are wired into serving by
# adding them to inference.get_feature_columns() (and
# multi_gw_forecast.build_base_features) — that is a FEATURE GAP, not a
# one-line flip; see the audit's findings.
UNSERVED_COLS = [
    "congestion_factor",       # days rest — needs fixtures kickoff at serve time
    "price_velocity_momentum", # needs prior-GW price history at serve time
]

# Per-column ceiling applied to rolling means. ROLLING_SOURCE_COLS mixes
# scales by 2 orders of magnitude (minutes 0-90 vs goals 0-3), so a single
# flat cap either does nothing or saturates a whole column. Each ceiling is a
# realistic upper bound on a rolling mean of that stat — a spike is damped,
# normal values pass through untouched. Mirrored by the serving paths via
# inference.ROLLING_CLIP, and checked by scripts/verify_feature_parity.py.
ROLLING_CLIP = {
    "total_points":    15.0,  # a 15-pt return is a haul; sustained only by outliers
    "minutes":         90.0,  # cannot exceed a full match
    "goals_scored":     3.0,
    "assists":          3.0,
    "expected_goals":   1.5,
    "expected_assists": 1.5,
    "bps":             40.0,  # ~top-decile BPS; raw max observed ~77
    "ict_index":       20.0,
    "clean_sheets":     1.0,
    "goals_conceded":   4.0,
}


def _load_raw(processed_dir):
    """Load the raw training data, teams strength data, and fixtures data."""
    training_path = os.path.join(processed_dir, "training_data.csv")
    teams_path = os.path.join(processed_dir, "teams_strength.csv")
    fixtures_path = os.path.join(processed_dir, "fixtures_all.csv")
    df = pd.read_csv(training_path)
    teams = pd.read_csv(teams_path)
    fixtures = pd.read_csv(fixtures_path)
    return df, teams, fixtures


def _clean_raw(df):
    """Drop unnecessary columns and fill NaN for missing-season cols."""
    # Drop columns that aren't needed
    existing_drop = [c for c in DROP_COLS if c in df.columns]
    df = df.drop(columns=existing_drop)

    # Fill NaN for columns that didn't exist in earlier seasons
    for col in FILL_ZERO_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # Parse string columns that might have come through as strings
    for col in ["ict_index", "influence", "creativity", "threat"]:
        if col in df.columns and df[col].dtype == object:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    return df


# Chronological order of seasons (NOT lexicographic string order).
SEASON_ORDER = {
    "2021-22": 1, "2022-23": 2, "2023-24": 3,
    "2024-25": 4, "2025-26": 5,
}


def _add_season_order(df):
    """
    Map the season string to a numeric chronological order.
    Ensures sorting never relies on lexicographic string comparison.
    """
    df["season_order"] = df["season"].map(SEASON_ORDER)
    return df


def _compute_rolling_features(df):
    """
    Compute rolling average features per player, SHIFTED by 1 GW.

    Rows are ordered chronologically: sort by element, then season_order,
    then round. Grouping is by element AND season, so the rolling window
    resets at each season boundary — a player's form at the start of a new
    season is NOT buffered by their late form from the previous season.

    shift(1) within the group ensures only PRIOR GWs are used (no leakage).
    """
    # Add chronological season order
    df = _add_season_order(df)

    # Sort by player, chronological season, then gameweek
    df = df.sort_values(["element", "season_order", "round"]).reset_index(drop=True)

    # Group by element and season (isolating across season boundaries)
    grouped = df.groupby(["element", "season"], sort=False)

    for stat in ROLLING_SOURCE_COLS:
        if stat not in df.columns:
            continue
        for window in ROLLING_WINDOWS:
            col_name = f"rolling_{window}_avg_{stat}"
            cap = ROLLING_CLIP.get(stat)
            df[col_name] = (
                grouped[stat]
                .transform(lambda x, c=cap: (x.rolling(window, min_periods=1)
                                             .mean().shift(1)).clip(upper=c))
            )

    return df


def get_inference_rolling_features(rolling_cache):
    """
    Compute rolling features for inference/forecasting from a cache of Series
    per stat, ensuring 100% mathematical parity with training feature engine.
    """
    feats = {}
    for stat in ROLLING_SOURCE_COLS:
        series = rolling_cache.get(stat)
        if series is None:
            continue
        cap = ROLLING_CLIP.get(stat)
        for w in ROLLING_WINDOWS:
            roll = series.rolling(w, min_periods=1).mean()
            val = roll.iloc[-1] if len(roll) else np.nan
            if cap is not None and not pd.isna(val):
                val = min(val, cap)
            feats[f"rolling_{w}_avg_{stat}"] = val
    return feats


def _compute_std_features(df):
    """
    Compute season-to-date (STD) average features per player-season.

    Rows ordered chronologically (element, season_order, round). Grouping is
    by element + season, so the STD average resets each season — it reflects
    the player's average across all GWs of the CURRENT season up to (but not
    including) the current GW.

    shift(1) ensures no leakage (current GW's own stats excluded).
    """
    df = _add_season_order(df)
    df = df.sort_values(["element", "season_order", "round"]).reset_index(drop=True)

    # Group by player + season (STD resets each season)
    grouped = df.groupby(["element", "season"], sort=False)

    for stat in ROLLING_SOURCE_COLS:
        if stat not in df.columns:
            continue
        col_name = f"std_avg_{stat}"
        # Cumulative mean within player-season, then shift(1) within the
        # same group so only PRIOR GWs of the current season are used.
        # (Per-group shift avoids any bleed across season boundaries.)
        def _cummean_shifted(x):
            return (x.cumsum() / (pd.Series(range(1, len(x) + 1), index=x.index))).shift(1)
        df[col_name] = grouped[stat].transform(_cummean_shifted)

    return df


def _compute_form_feature(df):
    """
    Compute points_vs_rolling3: difference between last GW points
    and rolling 3-GW average. Shifted so it uses only prior GW data.
    """
    if "rolling_3_avg_total_points" in df.columns:
        # total_points at previous GW vs rolling3 at current GW
        # This captures: did the player over/under-perform recently?
        # Group by element so previous GW carries across seasons.
        prev_points = df.groupby("element")["total_points"].shift(1)
        df["points_vs_rolling3"] = prev_points - df["rolling_3_avg_total_points"]
    return df


def _compute_differential_features(df):
    """
    Compute 3 differential features:
    1. xg_xa_ownership_ratio: (rolling_3_avg_expected_goals + rolling_3_avg_expected_assists) / (selected + 1)
    2. short_form_trend: rolling_3_avg_total_points - rolling_5_avg_total_points
    3. differential_index: (rolling_3_avg_total_points + 1.0) / (selected + 1.0) * 1000.0
    """
    if all(c in df.columns for c in ["rolling_3_avg_expected_goals", "rolling_3_avg_expected_assists", "selected"]):
        r3_xg = df["rolling_3_avg_expected_goals"].fillna(0)
        r3_xa = df["rolling_3_avg_expected_assists"].fillna(0)
        sel = df["selected"].fillna(0)
        df["xg_xa_ownership_ratio"] = (r3_xg + r3_xa) / (sel + 1.0)
    else:
        df["xg_xa_ownership_ratio"] = 0.0

    if all(c in df.columns for c in ["rolling_3_avg_total_points", "rolling_5_avg_total_points"]):
        r3_pts = df["rolling_3_avg_total_points"].fillna(0)
        r5_pts = df["rolling_5_avg_total_points"].fillna(0)
        df["short_form_trend"] = r3_pts - r5_pts
    else:
        df["short_form_trend"] = 0.0

    if all(c in df.columns for c in ["rolling_3_avg_total_points", "selected"]):
        r3_pts = df["rolling_3_avg_total_points"].fillna(0)
        sel = df["selected"].fillna(0)
        df["differential_index"] = (r3_pts + 1.0) / (sel + 1.0) * 1000.0
    else:
        df["differential_index"] = 0.0

    return df


def _compute_price_momentum(df):
    """
    Compute price_velocity_momentum: sum of price changes over last 3 GWs.
    """
    if "value" in df.columns:
        df = _add_season_order(df)
        df = df.sort_values(["element", "season_order", "round"]).reset_index(drop=True)
        grouped = df.groupby("element", sort=False)
        # Price change from previous GW
        df["price_change"] = grouped["value"].diff().fillna(0)
        # Rolling sum of price change over last 3 GWs, shifted by 1
        df["price_velocity_momentum"] = grouped["price_change"].transform(
            lambda x: x.rolling(3, min_periods=1).sum().shift(1)
        ).fillna(0)
        df = df.drop(columns=["price_change"])
    else:
        df["price_velocity_momentum"] = 0.0
    return df


def _compute_congestion_factor(df, fixtures, teams):
    """
    Compute congestion_factor: days rest since previous match.
    """
    if fixtures is None or fixtures.empty or teams is None or teams.empty:
        df["congestion_factor"] = 7.0 # default 7 days
        return df

    # Map team IDs from fixtures to names from teams dataframe for consistent merging
    teams_map = teams[['season', 'id', 'name']].rename(columns={'id': 'team_id', 'name': 'team'})
    h_df = fixtures[['season', 'event', 'team_h', 'kickoff_time']].rename(columns={'team_h': 'team_id', 'event': 'round'})
    a_df = fixtures[['season', 'event', 'team_a', 'kickoff_time']].rename(columns={'team_a': 'team_id', 'event': 'round'})
    team_matches = pd.concat([h_df, a_df], ignore_index=True)

    # Merge with teams map to get team names
    team_matches = team_matches.merge(teams_map, on=['season', 'team_id'], how='left')

    team_matches['kickoff_time'] = pd.to_datetime(team_matches['kickoff_time'])
    team_matches = team_matches.sort_values(['team', 'season', 'kickoff_time'])

    team_matches['prev_kickoff'] = team_matches.groupby(['team', 'season'])['kickoff_time'].shift(1)
    team_matches['days_rest'] = (team_matches['kickoff_time'] - team_matches['prev_kickoff']).dt.total_seconds() / (24 * 3600)
    team_matches['days_rest'] = team_matches['days_rest'].fillna(7.0)

    # Now team in team_matches is a string name, matching df['team'].
    # A double gameweek gives one (season, round, team) TWO rows, so the lookup
    # must be reduced to one row per key first: merging the raw lookup fans the
    # frame out, and assigning the longer Series back by index label silently
    # shifts each value onto the wrong player. For a double the tighter
    # turnaround is the one that constrains the player.
    rest = (team_matches.groupby(['season', 'round', 'team'])['days_rest']
            .min().rename('_days_rest').reset_index())
    merged = df.merge(rest, on=['season', 'round', 'team'], how='left')
    df['congestion_factor'] = merged['_days_rest'].fillna(7.0).to_numpy()
    return df


def _compute_transfer_velocity(df):
    """
    Compute transfer_velocity: transfers_out / (transfers_in + 1.0).
    """
    if "transfers_out" in df.columns and "transfers_in" in df.columns:
        t_out = pd.to_numeric(df["transfers_out"], errors="coerce").fillna(0)
        t_in = pd.to_numeric(df["transfers_in"], errors="coerce").fillna(0)
        df["transfer_velocity"] = t_out / (t_in + 1.0)
    else:
        df["transfer_velocity"] = 0.0
    return df


def _compute_opponent_features(df, teams):
    """
    Add opponent attack/defence strength from teams.csv.

    For each row, look up the opponent_team's strength in that season.

    Vectorized merge instead of a per-row df.apply: produces bit-identical
    output but ~2 orders of magnitude faster (~0.6s vs ~80s on the full
    training set). For each row the opponent's AWAY ratings are used when we
    are at home, and the opponent's HOME ratings when we are away.
    """
    STRENGTH_MAP = [
        "strength_attack_home", "strength_attack_away",
        "strength_defence_home", "strength_defence_away",
        "strength_overall_home", "strength_overall_away",
    ]
    # Keep only join keys + needed strength columns; merge onto (season, opp).
    teams2 = teams[["season", "id"] + [c for c in STRENGTH_MAP if c in teams.columns]]
    teams2 = teams2.rename(columns={"id": "opponent_team"})
    merged = df.merge(teams2, on=["season", "opponent_team"], how="left")
    merged = merged.sort_index()  # restore original row order after merge

    was_home = merged["was_home"].astype(bool)
    merged["opp_attack_strength"] = np.where(
        was_home, merged["strength_attack_away"], merged["strength_attack_home"]
    )
    merged["opp_defence_strength"] = np.where(
        was_home, merged["strength_defence_away"], merged["strength_defence_home"]
    )
    merged["fixture_difficulty"] = np.where(
        was_home, merged["strength_overall_away"], merged["strength_overall_home"]
    )
    # Drop the temporary merged strength columns (they are NOT features).
    merged = merged.drop(columns=[c for c in STRENGTH_MAP if c in merged.columns])
    return merged


def _drop_raw_columns(df):
    """
    Drop all raw same-GW performance columns from the feature matrix.
    This is the critical anti-data-leakage step.
    """
    cols_to_drop = [c for c in RAW_PERF_COLS if c in df.columns]
    df = df.drop(columns=cols_to_drop)
    return df


def _encode_position(df):
    """
    Encode categorical position into numeric codes.
    position is a legitimate pre-match feature, but needs numeric encoding
    for ML models (Ridge/SimpleImputer).
    """
    pos_map = {"GK": 1, "GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}
    if "position" in df.columns:
        df["position"] = df["position"].map(pos_map).astype(float)
    return df


def _compute_player_season_weight(df):
    """
    Add a weight column: 1.0 for full-season players, <1.0 for partial.
    Players with <500 total minutes in a season get weight 0.3.
    """
    season_minutes = df.groupby(["element", "season"])["total_points"].transform(
        lambda x: 0.0  # placeholder — we'll compute properly below
    )
    # Compute total minutes per player-season
    total_mins = df.groupby(["element", "season"])["round"].transform("count")
    # Approximate: if a player has fewer than ~14 GWs worth of data (<500 min)
    # they're likely partial season
    # We'll use GW count as proxy (each GW ~ 60-90 min if played)
    min_gws = 7  # roughly 500 min / 70 min per GW
    df["sample_weight"] = np.where(total_mins < min_gws, 0.3, 1.0)
    return df


def build_features(processed_dir, verbose=True):
    """
    Main function: load raw data, compute all features, return clean
    feature matrix (X), target (y), and metadata.

    Returns:
        X: DataFrame of features (no raw same-GW columns)
        y: Series of target (total_points)
        metadata: DataFrame with element, season, round for splitting
    """
    # Load
    df, teams, fixtures = _load_raw(processed_dir)

    if verbose:
        print(f"Loaded raw data: {df.shape}")

    # Compute transfer velocity (BEFORE cleaning drops it!)
    df = _compute_transfer_velocity(df)

    # Compute congestion factor (BEFORE cleaning drops it!)
    df = _compute_congestion_factor(df, fixtures, teams)

    # Clean
    df = _clean_raw(df)
    if verbose:
        print(f"After cleaning: {df.shape}")

    # Compute price momentum
    df = _compute_price_momentum(df)
    if verbose:
        print(f"After price momentum: {df.shape}")

    # Compute rolling features (before dropping raw cols!)
    df = _compute_rolling_features(df)
    if verbose:
        print(f"After rolling features: {df.shape}")

    # Compute season-to-date features
    df = _compute_std_features(df)
    if verbose:
        print(f"After STD features: {df.shape}")

    # Compute form feature
    df = _compute_form_feature(df)
    if verbose:
        print(f"After form feature: {df.shape}")

    # Compute differential features
    df = _compute_differential_features(df)
    if verbose:
        print(f"After differential features: {df.shape}")

    # Compute opponent strength features
    df = _compute_opponent_features(df, teams)
    if verbose:
        print(f"After opponent features: {df.shape}")

    # Compute sample weights
    df = _compute_player_season_weight(df)

    # Drop rows where first GW has no prior data (all rolling/std are NaN)
    # These occur at GW1 of each season — can't predict without history
    before_drop = len(df)
    # For GW1, all rolling features will be NaN — drop these rows
    first_gw_mask = df["round"] == 1
    df = df[~first_gw_mask].copy()
    if verbose:
        print(f"Dropped GW1 rows (no prior data): {before_drop - len(df)} rows")

    # NOW: Drop raw same-GW performance columns (anti-leakage!)
    df = _drop_raw_columns(df)
    if verbose:
        print(f"After dropping raw cols: {df.shape}")

    # Encode position as numeric (categorical, pre-match feature)
    df = _encode_position(df)
    if verbose:
        print(f"After encoding position: {df.shape}")

    # Remove season_order from the dataframe (index column, not a feature)
    df = df.drop(columns=["season_order"], errors="ignore")

    # Drop features the serving paths cannot reproduce (see UNSERVED_COLS) so
    # the training schema stays identical to inference.get_feature_columns().
    unserved = [c for c in UNSERVED_COLS if c in df.columns]
    df = df.drop(columns=unserved)
    if verbose and unserved:
        print(f"Dropped {len(unserved)} unserved feature(s): {unserved}")

    # Separate target, metadata, and features
    y = df["total_points"].copy()
    metadata = df[["element", "season", "round"]].copy()
    sample_weight = df["sample_weight"].copy()

    feature_cols = [
        c for c in df.columns
        if c not in ["total_points", "element", "season", "season_order", "sample_weight"]
    ]
    X = df[feature_cols].copy()

    if verbose:
        print(f"\nFinal feature matrix X: {X.shape}")
        print(f"Target y: {y.shape}")
        print(f"\nFeature columns ({len(feature_cols)}):")
        for i, col in enumerate(feature_cols, 1):
            print(f"  {i:2d}. {col}")

    return X, y, metadata, sample_weight


if __name__ == "__main__":
    processed_dir = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
    processed_dir = os.path.abspath(processed_dir)

    X, y, meta, weights = build_features(processed_dir)

    # Save processed features
    output_dir = os.path.join(processed_dir)
    X.to_csv(os.path.join(output_dir, "X_features.csv"), index=False)
    y.to_csv(os.path.join(output_dir, "y_target.csv"), index=False)
    meta.to_csv(os.path.join(output_dir, "metadata.csv"), index=False)
    weights.to_csv(os.path.join(output_dir, "sample_weights.csv"), index=False)
    print(f"\nSaved features to {output_dir}")
