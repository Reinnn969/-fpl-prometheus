"""
opta_snapshots.py — pair each Opta snapshot with the outcome it predicted.

`opta_feed.snapshot(gw=N)` captures the tactical state BEFORE gameweek N is
played. Because the feed is season-to-date, that snapshot describes only
GW1..N-1 — which makes it a genuine OUT-OF-SAMPLE forecast of the goals scored
IN gameweek N. Nothing recorded that outcome, so OPTA_WEIGHT could never be
judged: 0.25 was a guess. This module closes the loop. It reads the snapshots
already on disk, finds the gameweeks they preceded that have since finished,
and writes the actual goals-for/against beside the Opta rates they were
predicted from.

Idempotent: a (gw, team_key) pair already recorded is never rewritten, so this
can run every week and simply picks up whatever has since finished.

WHAT THIS DOES AND DOES NOT SETTLE
---------------------------------
The inputs are read from the snapshot FILE and the outcomes from the fixture
results, so a row is a clean pre-deadline-state -> post-GW-result pair. (The
bootstrap is used only to map `team_id -> name`, which does not change over a
season, so nothing contemporaneous leaks into the inputs.)

That answers the question OPTA_WEIGHT depends on: do the Opta rates carry
signal about the goals a club is about to score and concede? It does NOT
compare the blend against the historical ratings — judging the weight needs
forecasts made under both and scored on the same GWs. Necessary, not
sufficient.

Two more limits worth holding onto when reading the numbers. n is 20 per GW,
and goals over a single GW are close to a coin flip, so one GW's rho is mostly
noise; the sign of an average over several GWs is the usable signal. And a
club's GF/GA in one GW is heavily its OPPONENT's doing — that is exactly the
fixture-difficulty signal the blend exists to capture, so it should not be
read as a defect.
"""

import os
import re
import glob
import json
import argparse
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import opta_feed
import opta_strength
from utils import FPL_API, fetch_json

# Raw feed fields kept per club, also stored as per-match rates (the feed is
# cumulative, and a mid-season record is only comparable as a rate).
OPTA_FIELDS = ["opta_xg", "opta_tch_in_box", "opta_xg_against",
               "opta_opp_tch_in_box", "opta_ppda", "opta_high_turnovers"]

RATE_COLS = [f + "_per_match" for f in OPTA_FIELDS]

COLUMNS = (["gw", "team_key", "team", "games_played_before"] + RATE_COLS +
           ["attack_z", "defence_z", "gf", "ga", "league_points",
            "n_fixtures", "recorded_at"])


def _outcomes_path(raw_dir=None):
    """data/raw/opta/outcomes.csv, beside the snapshots it is derived from.

    Kept under the raw opta dir, not data/processed, because every row is a
    citation of a specific snapshot file: the two must move together.
    """
    return os.path.join(opta_feed._opta_dir(raw_dir), "outcomes.csv")


def _snap_dir(raw_dir=None):
    return os.path.join(opta_feed._opta_dir(raw_dir), "snapshots")


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _rates(payload):
    """Per-club per-match rates for the raw Opta fields, keyed by team_key."""
    df = opta_feed.team_metrics(payload)
    if df.empty:
        return df
    games = df["opta_played"].replace(0, np.nan)
    for field in OPTA_FIELDS:
        df[field + "_per_match"] = df[field] / games
    return df


def latest_snapshots(raw_dir=None):
    """{gw: path} for every GW-labelled snapshot on disk.

    Earliest file per GW wins: a GW snapshot is write-once, so a duplicate
    would mean the search glob caught an unlabelled file or a stray copy.
    """
    found = {}
    for path in sorted(glob.glob(os.path.join(_snap_dir(raw_dir),
                                              "tournamentstats_gw*.json"))):
        m = re.search(r"_gw(\d+)_", os.path.basename(path))
        if m:
            found.setdefault(int(m.group(1)), path)
    return found


def outcomes(fixtures, gw, bootstrap):
    """Actual results of one gameweek, keyed by team_key.

    Only FINISHED fixtures count: a gameweek still in progress would otherwise
    record a partial score as if it were final.
    """
    names = {t["id"]: t["name"] for t in bootstrap.get("teams", [])}
    agg = {}
    for f in fixtures:
        if f.get("event") != gw or not f.get("finished"):
            continue
        hs, as_ = f.get("team_h_score"), f.get("team_a_score")
        if hs is None or as_ is None:
            continue
        for tid, gf, ga in ((f["team_h"], hs, as_), (f["team_a"], as_, hs)):
            nm = names.get(tid)
            if not nm:
                continue
            r = agg.setdefault(opta_feed.team_key(nm),
                               {"team": nm, "gf": 0, "ga": 0,
                                "league_points": 0, "n_fixtures": 0})
            r["gf"] += gf
            r["ga"] += ga
            r["league_points"] += 3 if gf > ga else (1 if gf == ga else 0)
            r["n_fixtures"] += 1
    return agg


def pairs_for_gw(gw, snapshot_path, fixtures, bootstrap):
    """One row per club: what the snapshot said, and what GW `gw` actually did.

    Clubs with no finished fixture in `gw` (a postponed game) drop out, since
    there is no outcome to score them against.
    """
    payload = _read_json(snapshot_path)
    df = _rates(payload)
    if df.empty:
        return pd.DataFrame(columns=COLUMNS)
    rating = opta_strength.opta_ratings(payload)
    if rating.empty:
        return pd.DataFrame(columns=COLUMNS)
    df = df.merge(rating[["team_key", "games", "attack_z", "defence_z"]],
                  on="team_key", how="left")

    res = outcomes(fixtures, gw, bootstrap)
    if not res:
        return pd.DataFrame(columns=COLUMNS)
    odf = pd.DataFrame([{"team_key": k, **v} for k, v in res.items()])

    merged = df.merge(odf, on="team_key", how="inner")
    if merged.empty:
        return pd.DataFrame(columns=COLUMNS)
    merged = merged.rename(columns={"games": "games_played_before"})
    merged["gw"] = gw
    merged["recorded_at"] = _now()
    return merged.reindex(columns=COLUMNS)


def load_pairs(raw_dir=None):
    """The accumulated snapshot/outcome table (empty frame if none yet)."""
    path = _outcomes_path(raw_dir)
    if not os.path.exists(path):
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path)


def record_outcomes(gws=None, raw_dir=None, bootstrap=None, fixtures=None):
    """Append the finished-gameweek outcomes matching each snapshot on disk.

    Idempotent. Returns the full table.
    """
    snapshots = latest_snapshots(raw_dir)
    if gws is not None:
        snapshots = {g: p for g, p in snapshots.items() if g in set(gws)}
    if not snapshots:
        print("  [OPTA] no GW-labelled snapshots on disk yet")
        return load_pairs(raw_dir)

    bootstrap = bootstrap or fetch_json(f"{FPL_API}/bootstrap-static/")
    fixtures = fixtures or fetch_json(f"{FPL_API}/fixtures/")

    table = load_pairs(raw_dir)
    seen = set()
    if not table.empty:
        seen = set(zip(table["gw"].astype(int), table["team_key"]))

    fresh = []
    for gw in sorted(snapshots):
        df = pairs_for_gw(gw, snapshots[gw], fixtures, bootstrap)
        if df.empty:
            print(f"  [OPTA] GW{gw}: snapshot present, GW not finished yet")
            continue
        df = df[[(int(g), k) not in seen for g, k in zip(df["gw"], df["team_key"])]]
        if df.empty:
            print(f"  [OPTA] GW{gw}: outcomes already recorded")
            continue
        fresh.append(df)
        print(f"  [OPTA] recorded GW{gw} outcomes for {len(df)} clubs")

    if not fresh:
        return table
    out = pd.concat([table] + fresh, ignore_index=True)
    os.makedirs(os.path.dirname(_outcomes_path(raw_dir)), exist_ok=True)
    out.to_csv(_outcomes_path(raw_dir), index=False)
    print(f"  [OPTA] outcome table -> {_outcomes_path(raw_dir)} ({len(out)} rows)")
    return out


# Expectation: the sign each Opta input should show against the outcome it
# ought to explain. A metric whose measured sign disagrees is either
# misconceived or pointed the wrong way in _ATTACK_INPUTS/_DEFENCE_INPUTS.
_CHECKS = [
    ("opta_xg_per_match", "gf_per_match", +1,
     "open-play xG -> goals scored"),
    ("opta_tch_in_box_per_match", "gf_per_match", +1,
     "box touches -> goals scored"),
    ("opta_xg_against_per_match", "ga_per_match", +1,
     "xG conceded -> goals conceded"),
    ("opta_opp_tch_in_box_per_match", "ga_per_match", +1,
     "opp box touches -> goals conceded"),
    ("opta_ppda_per_match", "ga_per_match", +1,
     "ppda (less pressing) -> goals conceded"),
    ("attack_z", "gf_per_match", +1, "composite attack -> goals scored"),
    ("defence_z", "ga_per_match", -1, "composite defence -> goals conceded"),
    ("attack_z", "league_points_per_match", +1, "attack -> league points"),
    ("defence_z", "league_points_per_match", +1, "defence -> league points"),
]


def evaluate(pairs=None, min_rows=5, raw_dir=None):
    """Spearman-check each Opta input against the outcome it should explain.

    Rows are pooled across GWs, so a club's strength recurs once per recorded
    GW while its outcome varies — i.e. this compares "strength vs the goals that
    followed" over as many club-gameweeks as exist. A club missing from a GW
    contributes fewer rows, which is correct, not a gap.

    Read the SIGN, not any single rho: one GW is 20 rows and goals in one match
    are near-random, so a lone rho is mostly noise. n grows 20 per GW.
    Read it as a direction check on the composite, not a fitted weight.
    """
    from scipy.stats import spearmanr

    if pairs is None:
        pairs = load_pairs(raw_dir)
    if pairs.empty:
        print("No snapshot/outcome pairs recorded yet — run the weekly report "
              "each GW (it snapshots and records automatically).")
        return {}

    # A (gw, team_key) pair is unique, so pooling cannot double-count a club
    # within a GW; a DGW is already summed into one row by `outcomes`.
    dupes = pairs.duplicated(["gw", "team_key"]).sum()
    if dupes:
        print(f"  [WARN] {dupes} duplicate (gw, team_key) rows — dropping; "
              f"the table was written by more than one writer")
        pairs = pairs.drop_duplicates(["gw", "team_key"], keep="first")

    d = pairs.copy()
    d["gf_per_match"] = d["gf"] / d["n_fixtures"]
    d["ga_per_match"] = d["ga"] / d["n_fixtures"]
    d["league_points_per_match"] = d["league_points"] / d["n_fixtures"]

    gw_list = sorted(d["gw"].unique())
    print(f"Snapshot/outcome pairs: {len(d)} rows over GW {gw_list} "
          f"({len(d['team_key'].unique())} clubs)")
    print("NOTE: this tests whether the Opta rates track real strength. It does "
          "NOT test the blend against the historical ratings — that needs "
          "forecasts made under both, scored on the same GWs.")
    print()

    out, ok = {}, 0
    for x, y, want, label in _CHECKS:
        sub = d[[x, y]].dropna()
        if len(sub) < min_rows or sub[x].nunique() < 3:
            continue
        rho, p = spearmanr(sub[x], sub[y])
        agree = "ok " if np.sign(rho) == want else "!! "
        ok += np.sign(rho) == want
        out[label] = (float(rho), float(p), len(sub))
        print(f"  {agree}{label:<44} rho={rho:+.3f}  p={p:.3f}  n={len(sub)}")
    print(f"\n  {ok}/{len(out)} checks point the expected way"
          if out else "  not enough rows for any check yet")
    return out


def main():
    ap = argparse.ArgumentParser(
        description="Record and evaluate Opta snapshot outcomes")
    ap.add_argument("--record", action="store_true",
                    help="record outcomes for finished snapshot GWs")
    ap.add_argument("--evaluate", action="store_true",
                    help="Spearman-check Opta inputs against outcomes")
    ap.add_argument("--gw", type=int, nargs="*", default=None,
                    help="restrict --record to these gameweeks")
    args = ap.parse_args()

    if args.record or not args.evaluate:
        record_outcomes(gws=args.gw)
    if args.evaluate:
        print()
        evaluate()


if __name__ == "__main__":
    main()
