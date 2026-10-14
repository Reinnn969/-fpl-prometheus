"""
data_loader.py — Download and load historical FPL data from vaastav repo.

Downloads merged_gw.csv, teams.csv, and fixtures.csv for each season
from the raw GitHub URLs. Combines all seasons into a single training
DataFrame and saves to data/processed/training_data.csv.
"""

import os
import io
import pandas as pd
import requests

# Raw base URL for the vaastav repo
RAW_BASE = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"

# Seasons to use for training (skip 2026-27 — too early in the season)
TRAINING_SEASONS = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]

# Files to download per season
SEASON_FILES = {
    "merged_gw": "gws/merged_gw.csv",
    "teams": "teams.csv",
    "fixtures": "fixtures.csv",
}


def download_file(url, save_path):
    """Download a single file from URL and save locally."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    if os.path.exists(save_path):
        print(f"  [cached] {save_path}")
        return True
    print(f"  Downloading {url} ...")
    resp = requests.get(url, timeout=60)
    if resp.status_code != 200:
        print(f"  [WARN] Failed to download {url} (status {resp.status_code})")
        return False
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(resp.text)
    print(f"  Saved to {save_path}")
    return True


def download_season(season, raw_dir):
    """Download all required files for one season."""
    season_dir = os.path.join(raw_dir, season)
    urls = {
        name: f"{RAW_BASE}/{season}/{path}"
        for name, path in SEASON_FILES.items()
    }
    results = {}
    for name, url in urls.items():
        save_path = os.path.join(season_dir, f"{name}.csv")
        results[name] = download_file(url, save_path)
    return results


def load_merged_gw(season, raw_dir):
    """Load merged_gw.csv for a season. Returns DataFrame or None."""
    path = os.path.join(raw_dir, season, "merged_gw.csv")
    if not os.path.exists(path):
        print(f"  [SKIP] {path} not found")
        return None
    df = pd.read_csv(path)
    df["season"] = season
    return df


def load_teams(season, raw_dir):
    """Load teams.csv for a season. Returns DataFrame or None."""
    path = os.path.join(raw_dir, season, "teams.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def load_fixtures(season, raw_dir):
    """Load fixtures.csv for a season. Returns DataFrame or None."""
    path = os.path.join(raw_dir, season, "fixtures.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


# Columns to drop from merged_gw.csv (not needed for training)
DROP_COLS = [
    "name",           # player name — not a feature
    "xP",             # lookahead bias — scraped after GW ends
    "modified",       # internal flag
    "kickoff_time",   # used for sorting only, not a feature
    "team_h_score",   # result — known only after match
    "team_a_score",   # result — known only after match
]

# String columns that need float parsing
STRING_TO_FLOAT_COLS = [
    "ict_index", "influence", "creativity", "threat",
    "expected_goals", "expected_assists",
    "expected_goal_involvements", "expected_goals_conceded",
]


def clean_merged_gw(df, season):
    """Clean a single season's merged_gw.csv."""
    # Drop unnecessary columns (ignore if missing)
    existing_drop = [c for c in DROP_COLS if c in df.columns]
    df = df.drop(columns=existing_drop)

    # Drop rows where player did not play (minutes == 0)
    df = df[df["minutes"] > 0].copy()

    # Parse string columns to float
    for col in STRING_TO_FLOAT_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Add season column (already done in load_merged_gw, but safety)
    df["season"] = season

    return df


def build_team_strength(raw_dir, seasons):
    """
    Build team strength lookup from teams.csv across seasons.
    Returns dict: {season: DataFrame with team strengths}.
    """
    team_data = {}
    for season in seasons:
        teams = load_teams(season, raw_dir)
        if teams is not None:
            team_data[season] = teams
    return team_data


def build_fixture_data(raw_dir, seasons):
    """
    Build fixture lookup from fixtures.csv across seasons.
    Returns dict: {season: DataFrame with fixtures}.
    """
    fixture_data = {}
    for season in seasons:
        fixtures = load_fixtures(season, raw_dir)
        if fixtures is not None:
            fixture_data[season] = fixtures
    return fixture_data


def build_training_dataset(seasons=None, raw_dir=None, processed_dir=None):
    """
    Main function: download data, clean, combine, and save.
    Returns the combined training DataFrame.
    """
    if seasons is None:
        seasons = TRAINING_SEASONS
    if raw_dir is None:
        raw_dir = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
    if processed_dir is None:
        processed_dir = os.path.join(os.path.dirname(__file__), "..", "data", "processed")

    raw_dir = os.path.abspath(raw_dir)
    processed_dir = os.path.abspath(processed_dir)

    # Step 1: Download
    print("=" * 60)
    print("STEP 1: Downloading historical data")
    print("=" * 60)
    for season in seasons:
        print(f"\nSeason {season}:")
        download_season(season, raw_dir)

    # Step 2: Load and clean merged_gw for each season
    print("\n" + "=" * 60)
    print("STEP 2: Loading and cleaning merged_gw.csv per season")
    print("=" * 60)
    all_dfs = []
    for season in seasons:
        df = load_merged_gw(season, raw_dir)
        if df is not None:
            df = clean_merged_gw(df, season)
            print(f"  {season}: {len(df):,} rows, {df['element'].nunique()} unique players")
            all_dfs.append(df)

    if not all_dfs:
        raise RuntimeError("No data loaded for any season!")

    # Step 3: Combine all seasons
    print("\n" + "=" * 60)
    print("STEP 3: Combining all seasons")
    print("=" * 60)
    combined = pd.concat(all_dfs, ignore_index=True)
    print(f"  Total rows: {len(combined):,}")
    print(f"  Total unique players: {combined['element'].nunique()}")
    print(f"  Seasons: {sorted(combined['season'].unique())}")
    print(f"  Columns ({len(combined.columns)}): {list(combined.columns)}")

    # Step 4: Save
    print("\n" + "=" * 60)
    print("STEP 4: Saving to processed directory")
    print("=" * 60)
    os.makedirs(processed_dir, exist_ok=True)
    save_path = os.path.join(processed_dir, "training_data.csv")
    combined.to_csv(save_path, index=False)
    print(f"  Saved to {save_path}")
    print(f"  Shape: {combined.shape}")

    # Also save team & fixture data for feature engineering
    team_data = build_team_strength(raw_dir, seasons)
    fixture_data = build_fixture_data(raw_dir, seasons)

    # Save team strengths as a single CSV with season column
    team_frames = []
    for season, tdf in team_data.items():
        tdf = tdf.copy()
        tdf["season"] = season
        team_frames.append(tdf)
    if team_frames:
        teams_all = pd.concat(team_frames, ignore_index=True)
        teams_path = os.path.join(processed_dir, "teams_strength.csv")
        teams_all.to_csv(teams_path, index=False)
        print(f"  Saved team strengths to {teams_path}")

    # Save fixtures as a single CSV with season column
    fixture_frames = []
    for season, fdf in fixture_data.items():
        fdf = fdf.copy()
        fdf["season"] = season
        fixture_frames.append(fdf)
    if fixture_frames:
        fixtures_all = pd.concat(fixture_frames, ignore_index=True)
        fixtures_path = os.path.join(processed_dir, "fixtures_all.csv")
        fixtures_all.to_csv(fixtures_path, index=False)
        print(f"  Saved fixtures to {fixtures_path}")

    print("\n" + "=" * 60)
    print("DONE! Training data ready.")
    print("=" * 60)
    return combined


if __name__ == "__main__":
    build_training_dataset()
