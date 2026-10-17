"""
opta_strength.py — live Opta tactical metrics on the model's strength scale.

`build_live_strength_lookup` produces `opp_attack_strength`,
`opp_defence_strength` and `fixture_difficulty` from the HISTORICAL
teams.csv — i.e. last season's ratings, re-used for the whole live season.
That is the point of failure: a team that has changed manager, shape or
personnel since May is rated as it was.

This module re-rates the clubs that Opta's season-to-date tactical feed can
actually say something about, and ONLY those — after 6 gameweeks the feed is
thin, so the historical rating stays the anchor and Opta is a nudge.

SCALE (the reason this file exists)
-----------------------------------
The three columns are on a 4-digit FPL scale (attack ~910-1400,
defence ~990-1400, overall ~975-1370) and the model was trained on it.
Substituting raw Opta numbers (e.g. ppda ~8-22) would put inference outside
the training range — the train/serve skew verify_feature_parity.py exists to
catch. So Opta inputs are z-scored across the league and mapped onto the
mean/std of the EXISTING lookup, then blended with it. Output scale is
unchanged by construction; only the ordering moves.

DIRECTIONS (verified against the feed, 6 GWs played)
----------------------------------------------------
  attack  = +xg + touches-in-box            (more = stronger attack)
  defence = -xg_against -opp_tch_in_box -ppda
            (fewer conceded / fewer box touches allowed / lower ppda,
             i.e. more aggressive pressing, all = stronger defence)
Larger strength = harder opponent, matching the historical convention.
"""

import sys

import numpy as np

import opta_feed

# How much of the rating comes from Opta. Low on purpose: 6 gameweeks is a
# small sample and the historical rating is a full season. Raise as snapshots
# accumulate (data/raw/opta/snapshots/).
OPTA_WEIGHT = 0.25

# Below this many games the per-match rates are noise; the club keeps its
# historical rating untouched.
MIN_GAMES = 4

_ATTACK_INPUTS = [("opta_xg", 1.0), ("opta_tch_in_box", 1.0)]
_DEFENCE_INPUTS = [("opta_xg_against", -1.0), ("opta_opp_tch_in_box", -1.0),
                   ("opta_ppda", -1.0)]


def _zscore(series):
    """Z-score, or all-zeros when the league has no spread yet.

    Accepts anything array-like (Series or ndarray) so composites of
    already-z-scored inputs can be passed straight back in. NaN (a club with
    no games played, whose per-match rate is undefined) is treated as neutral
    rather than allowed to poison the league statistics.
    """
    vals = np.asarray(series, dtype=float)
    sd = np.nanstd(vals)
    if not np.isfinite(sd) or sd == 0:
        return np.zeros(len(vals))
    return np.nan_to_num((vals - np.nanmean(vals)) / sd)


def opta_ratings(payload):
    """Per-team composite z-scores from the live feed.

    Returns a DataFrame of (team_key, games, attack_z, defence_z). `games` is
    carried so callers can apply MIN_GAMES.
    """
    df = opta_feed.team_metrics(payload)
    if df.empty:
        return df
    games = df["opta_played"].fillna(0)

    # Per-match rates: the feed is cumulative, and clubs differ in games played
    # only when a fixture is postponed — but dividing costs nothing and makes
    # the comparison fair when that happens.
    def rate(col):
        return df[col] / games.replace(0, np.nan)

    # z-score EACH input before combining. Summing raw rates first does not
    # work: touches-in-box has an sd of ~5.5 per match while xg has ~0.3, so
    # the raw sum is ~99.7% touches-in-box and ppda/xg_against contribute
    # ~1% between them. Z-scoring per input gives each metric the same voice.
    def composite(inputs):
        zs = [_zscore(rate(col)) * sign for col, sign in inputs]
        return sum(zs) / len(inputs)

    attack_z = _zscore(composite(_ATTACK_INPUTS))
    defence_z = _zscore(composite(_DEFENCE_INPUTS))

    return df.assign(games=games, attack_z=attack_z, defence_z=defence_z)[
        ["team_key", "games", "attack_z", "defence_z"]]


def adjust_strength_lookup(base_lookup, bootstrap, payload=None,
                           weight=OPTA_WEIGHT, raw_dir=None):
    """Blend live Opta ratings into a 4-digit strength lookup, in place-safe.

    `base_lookup` is {live_team_id: {col: value}} from
    build_live_strength_lookup. Each team's attack/defence/overall rating is
    pulled toward an Opta-implied rating on the SAME scale, by `weight`.

    Overall difficulty moves with the average of the two sides, so a club
    that got better at one end and worse at the other keeps its overall.

    Any failure (feed unreachable, shape change, no cache) returns
    `base_lookup` unchanged: this is an enrichment, and inference must never
    depend on a third-party site being up.
    """
    if not base_lookup:
        return base_lookup
    try:
        if payload is None:
            payload = opta_feed.fetch_tournament_stats(raw_dir=raw_dir)
        ratings = opta_ratings(payload)
        if ratings.empty:
            return base_lookup

        by_key = ratings.set_index("team_key")

        # Reference distribution built PER SIDE. The lookup's away columns sit
        # uniformly ~64 points above its home columns, so a single home-derived
        # reference would drag every away rating ~16 points low at weight 0.25.
        # Opta's feed is team-level (no home/away split), so the club's z is
        # mapped onto each side's OWN distribution: it keeps its home/away
        # character and only moves within each distribution.
        ref = {}
        for col in ("strength_attack", "strength_defence", "strength_overall"):
            for side in ("home", "away"):
                vals = [r[f"{col}_{side}"] for r in base_lookup.values()
                        if np.isfinite(r.get(f"{col}_{side}", np.nan))]
                ref[(col, side)] = (float(np.mean(vals)), float(np.std(vals))) \
                    if len(vals) > 2 else None

        teams = {t["id"]: t for t in bootstrap.get("teams", [])}
        adjusted = []
        out = {}
        for tid, rec in base_lookup.items():
            rec = dict(rec)
            info = teams.get(tid)
            key = opta_feed.team_key(info["name"]) if info else None
            games, a_z, d_z = np.nan, np.nan, np.nan
            if key is not None and key in by_key.index:
                row = by_key.loc[key]
                games, a_z, d_z = row["games"], row["attack_z"], row["defence_z"]
            if not np.isfinite(games) or games < MIN_GAMES:
                out[tid] = rec
                continue

            sides = {"strength_attack": a_z, "strength_defence": d_z,
                     "strength_overall": (a_z + d_z) / 2}
            for col, z in sides.items():
                if not np.isfinite(z):
                    continue
                for side in ("home", "away"):
                    stat = ref[(col, side)]
                    if stat is None:
                        continue
                    field = f"{col}_{side}"
                    if field not in rec or not np.isfinite(rec[field]):
                        continue
                    implied = stat[0] + float(z) * stat[1]
                    rec[field] = (1 - weight) * rec[field] + weight * implied
            out[tid] = rec
            adjusted.append((info["name"], a_z, d_z))
    except Exception as e:  # noqa: BLE001 — enrichment must never break inference
        print(f"  [WARN] Opta strength adjustment skipped: {e}", file=sys.stderr)
        return base_lookup

    if adjusted:
        print(f"  [OPTA] {len(adjusted)} clubs re-rated from live tactical "
              f"metrics (weight={weight}, min {MIN_GAMES} games):")
        for nm, az, dz in sorted(adjusted, key=lambda r: -r[1]):
            print(f"    {nm:<16} attack_z={az:+.2f}  defence_z={dz:+.2f}")
    return out
