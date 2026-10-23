"""bench_order.py — FPL bench ordering and autosub resolution.

WHY THIS EXISTS
---------------
The transfer planner and lineup optimizer both emitted the bench sorted by
`(position, -pred)`:

    bench_list = sorted(rows, key=lambda r: (POS_NUM_ORDER.index(r["pos"]),
                                             -r["pred"]))

That puts every defender ahead of every midfielder ahead of every forward,
regardless of whether they were ever going to play. Bench order is not a
display detail in FPL — it is the substitution priority. If a starter is ruled
out, the FIRST eligible bench player comes on, so a defender who never plays
sitting in Sub 1 blocks a forward who would have scored.

The correct order is by probability of playing (the stage-1 classifier already
computes it), with predicted points as the tie-break. The bench goalkeeper is
NOT part of that sort: he occupies the fixed "Sub GK" slot and can only ever
replace the starting goalkeeper.

AUTOSUB
-------
FPL only makes a substitution if the resulting XI is a legal formation:
1 GK and outfield counts of 3-5 DEF, 2-5 MID, 1-3 FWD (11 total). A bench
forward replacing a defender in a 3-4-3 would leave 3-3-4, which is illegal, so
the game skips him and tries the next bench player. Anything that reports a
lineup without checking this reports a lineup that will never be fielded.
"""

GKP, DEF, MID, FWD = "GKP", "DEF", "MID", "FWD"

# FPL formation limits, per position, for a starting XI.
MIN_COUNT = {DEF: 3, MID: 2, FWD: 1}
MAX_COUNT = {DEF: 5, MID: 5, FWD: 3}
OUTFIELD = (DEF, MID, FWD)
MAX_OUTFIELD_SUBS = 3


def _p_play(row):
    """Playing probability for sorting; missing -> fall back to pred."""
    v = row.get("p_play")
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _pred(row):
    try:
        return float(row.get("pred") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def order_bench(bench):
    """Order a 4-man bench for FPL: Sub GK first, then outfield by P(plays).

    `bench` is a list of dicts carrying at least `pos` (GKP/DEF/MID/FWD), plus
    `pred` and optionally `p_play`. The input list is not mutated.

    Outfield subs are sorted by playing probability DESC, then predicted points
    DESC. When `p_play` is absent on every row (older call sites), the order
    degrades to predicted points alone rather than failing.
    """
    if not bench:
        return []

    gks = [r for r in bench if r.get("pos") == GKP]
    outfield = [r for r in bench if r.get("pos") != GKP]

    has_p = any(_p_play(r) is not None for r in outfield)
    if has_p:
        # A row missing p_play sorts as "unknown", i.e. behind a known
        # probability but still ahead of nothing — pred breaks the tie.
        outfield = sorted(
            outfield,
            key=lambda r: (-(_p_play(r) if _p_play(r) is not None else -1.0),
                           -_pred(r)))
    else:
        outfield = sorted(outfield, key=lambda r: -_pred(r))

    # Only one bench GK exists in a legal 15; if data is malformed keep the
    # first and treat the rest as outfield so nobody silently disappears.
    head = gks[:1]
    return head + gks[1:] + outfield if len(gks) > 1 else head + outfield


def _counts(rows):
    c = {GKP: 0, DEF: 0, MID: 0, FWD: 0}
    for r in rows:
        p = r.get("pos")
        if p in c:
            c[p] += 1
    return c


def is_valid_xi(counts):
    """True iff `counts` is a legal FPL starting XI."""
    if counts.get(GKP, 0) != 1:
        return False
    if sum(counts.get(p, 0) for p in OUTFIELD) != 10:
        return False
    for p in OUTFIELD:
        n = counts.get(p, 0)
        if n < MIN_COUNT[p] or n > MAX_COUNT[p]:
            return False
    return True


def resolve_autosubs(xi, bench, playing_ids):
    """Apply FPL autosubs to `xi`, returning (final_xi, substituted_ids).

    `playing_ids` is the set of element ids that actually played. Starters not
    in it are treated as ruled out. Substitutions are tried in bench order, one
    per missing starter, and a candidate is only used if the resulting XI stays
    legal — exactly the rule the game applies.

    The bench goalkeeper replaces ONLY the starting goalkeeper. Outfield subs
    are capped at three, and each bench player comes on at most once.
    """
    final = list(xi)
    subs = []
    used = set()

    out_gk = [r for r in final if r.get("pos") == GKP
              and r.get("id") not in playing_ids]
    out_field = [r for r in final if r.get("pos") != GKP
                 and r.get("id") not in playing_ids]

    bench_gk = next((r for r in bench if r.get("pos") == GKP), None)
    bench_out = [r for r in bench if r.get("pos") != GKP]

    # --- goalkeeper first: only the bench GK can cover this slot ---
    if out_gk and bench_gk is not None:
        for gk in out_gk:
            final.remove(gk)
            final.append(bench_gk)
            subs.append(bench_gk["id"])
            used.add(bench_gk["id"])
            break

    # --- outfield ---
    # ALL ruled-out outfielders leave the XI first. Removing them one at a time
    # while filling would leave the remaining injured starters in the lineup,
    # so a trial XI could look legal only because a second crocked player was
    # still counted.
    for r in out_field:
        final.remove(r)

    n_outfield_subs = 0
    for _missing in out_field:
        if n_outfield_subs >= MAX_OUTFIELD_SUBS:
            break
        for cand in bench_out:
            if cand.get("id") in used:
                continue
            trial = final + [cand]
            if not is_valid_xi(_counts(trial)):
                continue
            final = trial
            subs.append(cand["id"])
            used.add(cand["id"])
            n_outfield_subs += 1
            break

    return final, subs
