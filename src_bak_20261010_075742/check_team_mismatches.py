"""
check_team_mismatches.py — Systematic audit: compare "team" in every output
file against bootstrap-static as ground truth.

Finds all players whose team label differs between outputs and the live API.

Two verdict classes:
  * INFERENCE outputs (predictions_*.csv, forecast_*_to_*.csv)  -> HARD FAIL.
    A wrong team label here means the whole recommendation pipeline is built
    on stale/misjoined data — weekly_report.py aborts before recommending.
  * TRAINING data -> informational only. The training CSV carries each
    player's HISTORICAL team, so players who transferred clubs legitimately
    differ from today's bootstrap (marked as expected).

Programmatic API (used by weekly_report.py's pre-flight):

    ok, hard, soft = run_team_check(bootstrap_teams=None, files=None)

Running this script directly prints the full human audit.
"""

import os
import sys
import glob

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from inference import _project_root, FPL_API, fetch_json


def load_bootstrap_teams():
    """Return {element_id: (team_id, team_name)} from live bootstrap-static."""
    data = fetch_json(f"{FPL_API}/bootstrap-static/")
    teams = {t["id"]: t["name"] for t in data["teams"]}
    return {e["id"]: (e["team"], teams.get(e["team"], f"?#{e['team']}"))
            for e in data["elements"]}


def bootstrap_teams_from_bootstrap(bootstrap):
    """Build the same {element_id: (team_id, team_name)} map from an already-
    fetched bootstrap dict (so callers don't hit the network twice)."""
    teams = {t["id"]: t["name"] for t in bootstrap.get("teams", [])}
    return {e["id"]: (e["team"], teams.get(e["team"], f"?#{e['team']}"))
            for e in bootstrap.get("elements", [])}


def check_csv(path, bootstrap_teams, label):
    """Compare 'team' column in a CSV against bootstrap ground truth."""
    if not os.path.exists(path):
        return []
    df = pd.read_csv(path)
    if "team" not in df.columns or "element_id" not in df.columns:
        return []

    mismatches = []
    for _, row in df.iterrows():
        eid = int(row["element_id"])
        if eid not in bootstrap_teams:
            continue
        bs_team_id, bs_team_name = bootstrap_teams[eid]
        csv_team = str(row["team"]).strip()
        if csv_team != bs_team_name:
            mismatches.append({
                "file": label,
                "element_id": eid,
                "name": row.get("name", "?"),
                "csv_team": csv_team,
                "bootstrap_team": bs_team_name,
            })
    return mismatches


def inference_files():
    """All persisted inference-output CSVs carrying a 'team' column."""
    processed_dir = os.path.join(_project_root(), "data", "processed")
    return [
        f for f in glob.glob(os.path.join(processed_dir, "predictions_gw*.csv"))
        if "BEFORE" not in f and "WITH_TC" not in f
    ] + [
        f for f in glob.glob(os.path.join(processed_dir, "forecast_gw*_to_gw*.csv"))
        if "BEFORE" not in f and "WITH_TC" not in f
    ]


def check_training_data(bootstrap_teams):
    """Check training_data.csv team column — expected to be historical (may differ)."""
    path = os.path.join(_project_root(), "data", "processed", "training_data.csv")
    if not os.path.exists(path):
        return []
    df = pd.read_csv(path)
    if "team" not in df.columns or "element" not in df.columns:
        return []

    # Only check the LATEST season (2025-26)
    if "season" in df.columns:
        latest = df["season"].max()
        df = df[df["season"] == latest]

    mismatches = []
    checked = set()
    for _, row in df.iterrows():
        eid = int(row["element"])
        if eid in checked or eid not in bootstrap_teams:
            continue
        checked.add(eid)
        bs_team_id, bs_team_name = bootstrap_teams[eid]
        csv_team = str(row["team"]).strip()
        if csv_team != bs_team_name:
            mismatches.append({
                "file": "training_data (latest season)",
                "element_id": eid,
                "name": row.get("web_name", row.get("name", "?")),
                "csv_team": csv_team,
                "bootstrap_team": bs_team_name,
            })
    return mismatches


def run_team_check(bootstrap_teams=None, files=None, verbose=True):
    """
    Return (ok, hard_mismatches, soft_mismatches).

    ok = False iff any INFERENCE output (predictions/forecast CSVs) contains a
    team label that disagrees with bootstrap-static. Training-data differences
    are reported as soft (historical-team artifact) and never fail the check.

    `files` overrides which CSVs are scanned (default: all current
    predictions_*.csv + forecast_*_to_*.csv).
    """
    if bootstrap_teams is None:
        if verbose:
            print("Loading bootstrap-static (ground truth)...")
        bootstrap_teams = load_bootstrap_teams()
    if verbose:
        print(f"Loaded {len(bootstrap_teams)} players.\n")

    hard = []
    soft = check_training_data(bootstrap_teams)

    if files is None:
        files = inference_files()
    for f in files:
        hard.extend(check_csv(f, bootstrap_teams, os.path.basename(f)))

    ok = len(hard) == 0
    if verbose:
        print(f"Scanned {len(files)} inference output file(s) (-BEFORE / "
              "-WITH_TC snapshots excluded).")
        print(f"Inference mismatches: {len(hard)}  (hard fail: "
              f"{'NO' if ok else 'YES'})")
        print(f"Training-data differences (historical, expected): {len(soft)}")
    return ok, hard, soft


def main():
    print("=== TEAM MISMATCH AUDIT ===\n")
    ok, hard, soft = run_team_check()

    if soft:
        print(f"--- TRAINING DATA (latest season) — {len(soft)} differences ---")
        print("  (Expected: reflects historical team, not current)")
        for m in soft[:20]:
            print(f"  {m['name']:<18} csv={m['csv_team']:<16} bootstrap={m['bootstrap_team']}")
        if len(soft) > 20:
            print(f"  ... and {len(soft) - 20} more")
        print()

    if hard:
        print(f"--- INFERENCE OUTPUTS — {len(hard)} mismatches ---")
        unique_players = sorted(set((m["element_id"], m["name"]) for m in hard),
                                key=lambda x: x[1])
        for eid, name in unique_players:
            rows = [m for m in hard if m["element_id"] == eid]
            files = [m["file"] for m in rows]
            print(f"  {name:<18} {rows[0]['csv_team']:<16} != "
                  f"{rows[0]['bootstrap_team']:<16} ({', '.join(files)})")
        print(f"TOTAL: {len(hard)} mismatch(es), {len(unique_players)} "
              f"unique player(s).")
    else:
        print("NO MISMATCHES in inference outputs. All correct.")

    # 5. Note about rolling features
    print("\n--- NOTE ---")
    print("Rolling features (rolling_3_avg, rolling_5_avg) carry across season")
    print("boundaries grouped by element_id only. If a player transferred, their")
    print("rolling features still reflect the OLD team's performance context.")
    print("This affects prediction ACCURACY (model 'hallucination') even if the")
    print("'team' label in output CSVs is correct.")
    print("A 'team_changed' flag was TRIED but REMOVED: the FPL element-summary")
    print("API does NOT expose per-GW team, so it was always 0 at inference")
    print("(train/serve skew). Removing it had no material effect (see audit).")

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()