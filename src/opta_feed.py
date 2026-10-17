"""
opta_feed.py — ingest Opta / Stats Perform tactical metrics from The Analyst.

The Analyst is a Stats Perform ("Opta") front-end. It is NOT scraped here: it
is backed by a WordPress REST API whose `soccerdata` routes are anonymous
(the plugin source says the old session gate is gone). One call returns the
entire competition, season-to-date, grouped report -> section:

    /wp-json/sdapi/v1/soccerdata/tournamentstats?tmcl=<tournament-calendar-uuid>

`tmcl` is a tournament-CALENDAR uuid that turns over every season, so it is
discovered from the competition page rather than hard-coded (see discover_tmcl).

WHAT THIS FEED IS NOT
---------------------
It is CURRENT-SEASON-TO-DATE ONLY. There is no history to be had:

  * no per-match route exists (matches/matchstats/playerstats/fixtures/squads
    all return rest_no_route);
  * past-season URLs 404 and unknown `season=` params are ignored;
  * player `apps` restarts at 0 each August (max 6 at time of writing).

That is why NOTHING here feeds the training matrix. The 43-column schema must
be computable for 2021-22..2025-26, and these metrics cannot be. Everything
this module produces is for inference-time enrichment (opta_strength.py) plus
weekly snapshots under data/raw/opta/snapshots/, which accumulate the history
needed to train on this feed from ~2027.

Of the ~150 fields returned, most duplicate columns already in the FPL data
(xg, shots, saves, goals_conceded...). TEAM_METRICS below deliberately keeps
only the ones FPL does NOT expose.
"""

import os
import re
import sys
import json
import time
import glob
import argparse
import unicodedata
from datetime import datetime, timezone

import pandas as pd
import requests

# Premier League 2026/27 tournament calendar. Overridable because the uuid
# changes every season; discover_tmcl() recovers the new one automatically.
DEFAULT_TMCL = "6pdwluctev9iebv00r4qqukno"

API_BASE = "https://theanalyst.com/wp-json/sdapi/v1/soccerdata"
CLUB_PAGE = "https://theanalyst.com/competition/premier-league/stats"

CACHE_TTL_SECONDS = 6 * 3600
_HEADERS = {"User-Agent": "Mozilla/5.0"}


def _project_root():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _opta_dir(raw_dir=None):
    if raw_dir is None:
        raw_dir = os.path.join(_project_root(), "data", "raw")
    return os.path.join(raw_dir, "opta")


# --------------------------------------------------------------------------
# Metric map: only fields the FPL API does not already provide.
# name -> (report, section, field)
# --------------------------------------------------------------------------
TEAM_METRICS = {
    # attacking intent
    "opta_xg":                        ("attack",     "overall",   "xg"),
    "opta_xg_per_shot":               ("attack",     "overall",   "xg_per_shot"),
    "opta_shots_in_box_perc":         ("attack",     "overall",   "shots_in_box_perc"),
    "opta_tch_in_box":                ("attack",     "misc",      "tch_in_box"),
    # defensive / system
    "opta_xg_against":                ("defending",  "overall",   "xg_against"),
    "opta_shots_in_box_perc_against": ("defending",  "overall",   "shots_in_box_perc_against"),
    "opta_opp_tch_in_box":            ("defending",  "misc",      "opp_tch_in_box"),
    # pressing / sequences  (the genuinely novel Opta layer)
    "opta_ppda":                      ("sequences",  "overall",   "ppda"),
    "opta_high_turnovers":            ("sequences",  "overall",   "high_turnovers"),
    "opta_shot_ending_high_turnovers": ("sequences", "overall",   "shot_ending_high_turnovers"),
    "opta_pressed_sequences":         ("sequences",  "overall",   "pressed_sequences"),
    "opta_defensive_actions":         ("sequences",  "overall",   "defensive_actions"),
    # set-piece split
    "opta_sp_xg":                     ("attack",     "set_piece", "team_sp_xG"),
    "opta_sp_xg_against":             ("defending",  "set_piece", "team_sp_xG_against"),
    # regression deltas (actual minus expected; +/- = over/under-performance)
    "opta_goals_vs_xg":               ("attack",     "overall",   "goals_vs_xg"),
    "opta_goals_vs_xg_conceded":      ("defending",  "overall",   "goals_vs_xg_conceded"),
    # territory
    "opta_pos_perc":                  ("possession", "overall",   "pos_perc"),
    "opta_final_third_passes":        ("possession", "overall",   "final_third_passes"),
    # sample size, so consumers can discount early-season noise
    "opta_played":                    ("attack",     "overall",   "played"),
}

FEED_TEAM_NAME_FIELD = "contestantClubName"


# --------------------------------------------------------------------------
# Name / team normalisation and matching
# --------------------------------------------------------------------------
def norm_name(name):
    """Fold a display name to a comparable key.

    Strips accents and punctuation, so the feed's "Nott'm Forest" and FPL's
    "Nott'm Forest" agree, and "João Pedro" == "Joao Pedro".
    """
    s = unicodedata.normalize("NFKD", str(name))
    s = s.encode("ascii", "ignore").decode()
    s = s.lower().replace("&", " and ").replace("'", "")  # Nott'm -> nottm
    s = re.sub(r"[^a-z ]", " ", s)  # hyphens, dots, remaining punctuation
    return re.sub(r"\s+", " ", s).strip()


# Long Opta club names -> the short forms the FPL bootstrap uses. Only the
# pairs that genuinely differ need an entry; the rest already agree.
TEAM_ALIASES = {
    "brighton and hove albion": "brighton",
    "tottenham hotspur": "spurs",
    "manchester united": "man utd",
    "manchester city": "man city",
    "newcastle united": "newcastle",
    "nottingham forest": "nottm forest",
    "wolverhampton wanderers": "wolves",
    "west ham united": "west ham",
    "afc bournemouth": "bournemouth",
    "leeds united": "leeds",
}


def team_key(name):
    """Canonical team key, so feed and FPL names compare equal.

    Keys are the WORDS not the id: FPL re-ids teams on promotion/relegation,
    which is the bug `build_live_strength_lookup` already documents.
    """
    n = norm_name(name)
    return TEAM_ALIASES.get(n, n)


def player_tokens(name):
    """Sorted significant tokens of a player name (drops 1-char initials)."""
    return sorted(t for t in norm_name(name).split() if len(t) > 1)


def match_players(feed_players, bootstrap):
    """Join feed players to FPL squad members.

    FPL stores LEGAL names ("Gabriel dos Santos Magalhaes") where Opta stores
    short ones ("Gabriel Magalhaes"), so exact matching only covers about half
    the league. Strategy, in order:
      1. exact normalised name within the same team;
      2. token-subset within the same team: every feed token appears in the
         FPL name. "gabriel magalhaes" is a subset of
         "gabriel dos santos magalhaes" -> match.

    Ambiguous matches (several candidates) are dropped rather than guessed:
    a wrong id silently attributes another player's stats.

    Returns a DataFrame of (fpl_id, opta_player_id, match_type) for matched
    pairs only; feed players with `apps == 0` are skipped.
    """
    def fpl_team_name(e):
        tid = e.get("team")
        for t in bootstrap.get("teams", []):
            if t["id"] == tid:
                return t["name"]
        return ""

    fpl = [
        {
            "fpl_id": e["id"],
            "team": team_key(fpl_team_name(e)),
            "tokens": set(player_tokens(f"{e.get('first_name','')} {e.get('second_name','')}")),
            "norm": norm_name(f"{e.get('first_name','')} {e.get('second_name','')}"),
        }
        for e in bootstrap.get("elements", [])
    ]

    by_team = {}
    for p in feed_players:
        if not p.get("apps"):
            continue
        by_team.setdefault(team_key(p.get(FEED_TEAM_NAME_FIELD, "")), []).append(p)

    rows = []
    for cand in fpl:
        pool = by_team.get(cand["team"], [])
        exact = [p for p in pool if norm_name(p.get("player", "")) == cand["norm"]]
        if len(exact) == 1:
            rows.append({"fpl_id": cand["fpl_id"],
                         "opta_player_id": exact[0]["player_id"],
                         "match_type": "exact"})
            continue
        if exact:
            continue  # ambiguous
        subset = [p for p in pool
                  if player_tokens(p.get("player", ""))
                  and set(player_tokens(p.get("player", ""))) <= cand["tokens"]]
        if len(subset) == 1:
            rows.append({"fpl_id": cand["fpl_id"],
                         "opta_player_id": subset[0]["player_id"],
                         "match_type": "token_subset"})
    return pd.DataFrame(rows, columns=["fpl_id", "opta_player_id", "match_type"])


# --------------------------------------------------------------------------
# Fetch / cache
# --------------------------------------------------------------------------
def _cache_path(tmcl, raw_dir=None):
    return os.path.join(_opta_dir(raw_dir), f"tournamentstats_{tmcl}.json")


def discover_tmcl(raw_dir=None):
    """Recover the current season's `tmcl` from the competition page.

    The tournaments/standings routes both REQUIRE a tmcl, so the only place to
    find a new one is the stats-page block attributes, which are server-
    rendered:
        <script class="attributes" ...>{"feed_resource":"soccerdata","tmcl":"..."}
    Raises RuntimeError if the attribute is absent (page structure changed).
    """
    resp = requests.get(CLUB_PAGE, timeout=60, headers=_HEADERS)
    resp.raise_for_status()
    m = re.search(r'"feed_resource"\s*:\s*"soccerdata"\s*,\s*"tmcl"\s*:\s*"([a-z0-9]+)"',
                  resp.text)
    if not m:
        raise RuntimeError(
            "could not find feed_resource/tmcl in the stats-page attributes — "
            "The Analyst page structure may have changed"
        )
    return m.group(1)


def fetch_tournament_stats(tmcl=None, raw_dir=None, max_age=CACHE_TTL_SECONDS):
    """Return the competition payload as a dict, cached on disk.

    Cache lives at data/raw/opta/tournamentstats_<tmcl>.json and is reused
    while younger than `max_age` (0 forces a refetch). On a fetch failure a
    stale cache is still preferred over no data. This mirrors the
    existence-gated idiom in data_loader.download_file, with the freshness
    check data_loader lacks.
    """
    tmcl = tmcl or os.environ.get("FPL_OPTA_TMCL") or DEFAULT_TMCL
    path = _cache_path(tmcl, raw_dir)

    if os.path.exists(path) and max_age is not None:
        age = time.time() - os.path.getmtime(path)
        if age < max_age:
            with open(path, encoding="utf-8") as f:
                return json.load(f)

    url = f"{API_BASE}/tournamentstats"
    try:
        resp = requests.get(url, params={"tmcl": tmcl}, timeout=60, headers=_HEADERS)
        if resp.status_code != 200:
            # A season rollover invalidates the hard-coded uuid: recover it.
            tmcl = discover_tmcl(raw_dir)
            path = _cache_path(tmcl, raw_dir)
            resp = requests.get(url, params={"tmcl": tmcl}, timeout=60, headers=_HEADERS)
        resp.raise_for_status()
        payload = resp.json()
    except (requests.RequestException, ValueError, RuntimeError) as e:
        if os.path.exists(path):
            print(f"  [WARN] opta fetch failed ({e}); using stale cache", file=sys.stderr)
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        raise

    if not isinstance(payload, dict) or "team" not in payload:
        raise ValueError(f"unexpected tournamentstats payload for tmcl={tmcl}")

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    return payload


def snapshot(tmcl=None, raw_dir=None, gw=None):
    """Append a timestamped raw copy under data/raw/opta/snapshots/.

    This is the ONLY route to ever having Opta history, since the feed carries
    none. Pass `gw` to label the file with the gameweek it preceded.

    A GW-labelled snapshot is written at most ONCE: the first run before GW N
    keeps its file, and a later re-run (or a post-deadline replay of GW N)
    returns that same path rather than overwriting it. The feed is
    season-to-date, so a second write would replace the pre-deadline state
    with data from matches the original snapshot was meant to predict — that
    is leakage, not history. Unlabelled snapshots stay purely append-only.
    """
    snap_dir = os.path.join(_opta_dir(raw_dir), "snapshots")
    if gw:
        existing = sorted(glob.glob(os.path.join(snap_dir, f"tournamentstats_gw{gw:02d}_*.json")))
        if existing:
            return existing[0]

    payload = fetch_tournament_stats(tmcl, raw_dir=raw_dir, max_age=0)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    label = f"gw{gw:02d}_" if gw else ""
    os.makedirs(snap_dir, exist_ok=True)
    path = os.path.join(snap_dir, f"tournamentstats_{label}{stamp}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    return path


# --------------------------------------------------------------------------
# Parse to tidy frames
# --------------------------------------------------------------------------
def team_metrics(payload):
    """Tidy one row per club, keyed by `team_key`.

    A metric missing from the payload becomes NaN rather than an error: the
    feed's section set has changed before and a new field must not crash an
    inference run.
    """
    team = payload.get("team") or {}
    club_names = []
    for (report, section, _field) in TEAM_METRICS.values():
        rows = team.get(report, {}).get(section) or []
        if rows:
            club_names = [r.get(FEED_TEAM_NAME_FIELD, "") for r in rows]
            break
    if not club_names:
        return pd.DataFrame(columns=["team_key"] + list(TEAM_METRICS))

    index = {}
    for key, (report, section, field) in TEAM_METRICS.items():
        rows = team.get(report, {}).get(section) or []
        index[key] = {r.get(FEED_TEAM_NAME_FIELD, ""): r.get(field) for r in rows}

    out = []
    for club in club_names:
        row = {"team_key": team_key(club), "opta_team": club}
        for key in TEAM_METRICS:
            val = index[key].get(club)
            row[key] = float(val) if isinstance(val, (int, float)) else float("nan")
        out.append(row)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description="Ingest Opta metrics from The Analyst")
    ap.add_argument("--snapshot", action="store_true",
                    help="write a timestamped raw copy and exit")
    ap.add_argument("--gw", type=int, default=None,
                    help="gameweek label for the snapshot filename")
    ap.add_argument("--force", action="store_true", help="ignore the cache")
    args = ap.parse_args()

    if args.snapshot:
        path = snapshot(gw=args.gw)
        print(f"snapshot -> {path}")
        return

    payload = fetch_tournament_stats(max_age=0 if args.force else CACHE_TTL_SECONDS)
    df = team_metrics(payload)
    print(f"Opta team metrics: {len(df)} clubs, "
          f"{df['opta_played'].max():.0f} GWs played, "
          f"feed lastUpdated={payload.get('lastUpdated')}")
    cols = ["team_key", "opta_played", "opta_xg", "opta_xg_against", "opta_ppda",
            "opta_high_turnovers", "opta_opp_tch_in_box"]
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
