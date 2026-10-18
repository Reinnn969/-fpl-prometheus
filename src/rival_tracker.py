"""Rival tracker: template vs differential ownership inside the mini-league.

Pulls the classic-standings pages of a league, then the 15-player picks of
the top-N managers at the last completed gameweek, and computes:

  - ownership_pct  : % of tracked managers with the player in their squad
  - eo_pct         : Effective Ownership = avg captain multiplier (a captain
                     counts double, TC triple, bench zero unless BB)
  - template       : ownership_pct > 50  (spec: "dimiliki >50% manajer")
  - differential   : ownership_pct < 10, ranked by our model's forecast
                     points for the next GW (aggressive option)

League-size caveat: Geromball 26/27 has ~5000 managers and the classic
standings endpoint pages 50 at a time via `?page_standings=N` (a plain
`?page=N` is ignored and always returns rank 1). Crawling every manager's
squad would be ~5000 requests, so ownership is computed over the top
--top-n managers — the population a Top-3 race is actually fought
against. The crawl depth (--pages) only affects where our own rank is
found.

NON-FATAL by design: any FPL API failure (down, rate-limited, wrong league
or team id) prints a warning and returns partial/empty results — never a
crash. Unit tests mock the API entirely.
"""
import argparse
import os
import sys
import time

import pandas as pd

from utils import FPL_API, fetch_json, load_bootstrap, detect_next_gw, find_forecast

TEMPLATE_PCT = 50.0     # >50% of managers own it -> must-have
DIFFERENTIAL_PCT = 10.0  # <10% own it -> differential
PICK_SLEEP = 0.05       # politeness between picks requests


def _safe_fetch(url):
    """fetch_json but never raises: warns and returns None (non-fatal)."""
    try:
        return fetch_json(url)
    except Exception as e:  # noqa: BLE001 - any API failure is a warning here
        print(f"⚠️  FPL API gagal ({url}): {e} — lanjut tanpa data ini (non-fatal).")
        return None


def fetch_league_managers(league_id, max_pages=40, max_managers=None,
                          team_id=None):
    """Crawl standings pages -> ordered [{entry, entry_name, player_name,
    rank, total}]. Stops at max_pages, at max_managers (once team_id has
    been located, if given), when has_next dies, or when a page repeats.

    NOTE the query param: this endpoint ignores `?page=N` and returns rank 1
    every time; `?page_standings=N` is the one that actually pages. Never
    raises."""
    managers, seen = [], set()
    found_team = team_id is None
    for page in range(1, max_pages + 1):
        d = _safe_fetch(f"{FPL_API}/leagues-classic/{league_id}/standings/"
                        f"?page_standings={page}")
        if d is None:
            break
        results = (d.get("standings") or {}).get("results") or []
        if not results:
            break
        new = 0
        for r in results:
            eid = r.get("entry")
            if eid in seen:
                continue
            seen.add(eid)
            new += 1
            managers.append({"entry": eid, "entry_name": r.get("entry_name"),
                             "player_name": r.get("player_name"),
                             "rank": r.get("rank"), "total": r.get("total")})
            if eid == team_id:
                found_team = True
        if new == 0:  # page repeated -> endpoint wrapped
            break
        if (max_managers and len(managers) >= max_managers and found_team):
            break
        if not (d.get("standings") or {}).get("has_next"):
            break
        time.sleep(PICK_SLEEP)
    return managers


def fetch_squads(entry_ids, gw):
    """Fetch the 15-player picks for each entry at completed gameweek `gw`.
    Returns {entry_id: picks}; entries that fail are silently skipped
    (non-fatal — one bad manager never kills the analysis)."""
    squads = {}
    for eid in entry_ids:
        d = _safe_fetch(f"{FPL_API}/entry/{eid}/event/{gw}/picks/")
        if d and d.get("picks"):
            squads[eid] = d["picks"]
        time.sleep(PICK_SLEEP)
    return squads


def compute_ownership(squads):
    """Pure: {entry: picks} -> DataFrame[element_id, name-less] with
    owned_by, ownership_pct, eff_owned, eo_pct. 1 manager = 100/n %."""
    n = max(len(squads), 1)
    owned, eff = {}, {}
    for picks in squads.values():
        ids_in_squad = set()
        for p in picks:
            el = p.get("element")
            mult = p.get("multiplier") or 0
            ids_in_squad.add(el)
            eff[el] = eff.get(el, 0) + mult
        for el in ids_in_squad:
            owned[el] = owned.get(el, 0) + 1
    rows = [{"element_id": el,
             "owned_by": owned.get(el, 0),
             "ownership_pct": 100.0 * owned.get(el, 0) / n,
             "eff_owned": eff.get(el, 0),
             "eo_pct": 100.0 * eff.get(el, 0) / n}
            for el in sorted(eff)]
    return pd.DataFrame(rows)


def classify(ownership, n_managers):
    """Pure: tag template (>50% owned) and differential (<10% owned)."""
    df = ownership.copy()
    df["template"] = df["ownership_pct"] > TEMPLATE_PCT
    df["differential"] = df["ownership_pct"] < DIFFERENTIAL_PCT
    df["n_managers"] = n_managers
    return df


def rank_differentials(ownership, forecast_df, gw):
    """Pure: attach forecast points for `gw` to differential rows, best
    first. forecast_df=None -> unranked (non-fatal fallback)."""
    diffs = ownership[ownership["differential"]].copy()
    if forecast_df is None or diffs.empty:
        return diffs
    col = f"gw{gw}"
    if col not in forecast_df.columns or "element_id" not in forecast_df.columns:
        return diffs
    pts = forecast_df[["element_id", col]].rename(columns={col: "fc_pts"})
    diffs = diffs.merge(pts, on="element_id", how="left")
    return diffs.sort_values("fc_pts", ascending=False, na_position="last")


def my_rank(managers, team_id):
    """(rank, total) of team_id within crawled managers, or (None, None)."""
    for m in managers:
        if m["entry"] == team_id:
            return m["rank"], m["total"]
    return None, None


def name_map(bootstrap):
    """Pure: bootstrap-static -> {element_id: (web_name, pos_letter)}."""
    pos = {1: "G", 2: "D", 3: "M", 4: "F"}
    return {e["id"]: (e.get("web_name") or str(e["id"]),
                      pos.get(e.get("element_type"), "?"))
            for e in (bootstrap or {}).get("elements", [])}


def run(league_id, team_id, top_n=100, pages=40, gw=None, out_dir=None):
    """Full pipeline; every stage degrades gracefully. Returns the
    ownership DataFrame (possibly empty).

    `pages` is the crawl depth for FINDING our rank (Geromball needs ~17
    pages of 50 to reach rank #835); `top_n` caps how many of the
    top-ranked managers get their squads pulled for the ownership math."""
    bootstrap = _safe_fetch(f"{FPL_API}/bootstrap-static/")
    if bootstrap is None:
        return pd.DataFrame()
    names = name_map(bootstrap)

    next_gw = gw + 1 if gw else None
    if next_gw is None:
        try:
            next_gw = detect_next_gw(bootstrap)
        except Exception as e:  # noqa: BLE001 - non-fatal: malformed bootstrap
            print(f"⚠️  Gagal deteksi GW berikutnya ({e}) — pakai GW8 default.")
            next_gw = None
    gw = gw or (max(next_gw - 1, 1) if next_gw else 8)  # picks exist only for completed GWs
    print(f"League {league_id} | membedah picks GW{gw} (GW terakhir selesai)")

    # Crawl deep enough to find us; the ownership sample is the top_n of
    # what we found. Non-fatal: crawl failure costs only the ranking.
    managers = fetch_league_managers(league_id, max_pages=pages,
                                     team_id=team_id)
    if not managers:
        print("⚠️  Tidak ada data standings — liga salah ID atau API down.")
        return pd.DataFrame()
    tracked = managers[:top_n]
    print(f"Manajer ter-crawl: {len(managers)} | sampel ownership: "
          f"top-{len(tracked)}")

    rank, total = my_rank(managers, team_id)
    podium = {m["rank"]: m for m in managers if m["rank"] in (1, 2, 3)}
    if rank:
        print(f"\n📊 PERINGKAT KAMU: #{rank} ({total} pts)")
        for r in (1, 2, 3):
            m = podium.get(r)
            if m and r < rank:
                print(f"   #{r} {m['entry_name']} — {m['total']} pts "
                      f"(gap {m['total'] - total:+d})")
    else:
        print(f"⚠️  Tim {team_id} tidak ketemu dalam {len(managers)} manajer "
              f"— perbesar --pages.")

    squads = fetch_squads([m["entry"] for m in tracked], gw)
    if not squads:
        print("⚠️  Tidak ada picks yang bisa diambil — analisis dilewati.")
        return pd.DataFrame()
    print(f"Squad terambil: {len(squads)}/{len(managers)} manajer")

    ownership = classify(compute_ownership(squads), len(squads))
    ownership["name"] = ownership["element_id"].map(
        lambda el: names.get(el, (str(el), "?"))[0])
    ownership["pos"] = ownership["element_id"].map(
        lambda el: names.get(el, ("", "?"))[1])

    # Differential quality from OUR model's forecast (non-fatal).
    fc_df, fc_path = None, None
    try:
        fc_df, fc_path = find_forecast(os.path.join(_data_dir(), "processed"),
                                       gw + 1, 1)
    except Exception as e:  # noqa: BLE001
        print(f"⚠️  Forecast tidak tersedia ({e}) — differential tanpa ranking.")
    diffs = rank_differentials(ownership, fc_df, gw + 1)

    templates = ownership[ownership["template"]].sort_values(
        "eo_pct", ascending=False)
    print(f"\n🔒 TEMPLATE (>50% dimiliki) — {len(templates)} pemain "
          f"{'(wajib di XI biar tidak ketinggalan gelombang)' if len(templates) else ''}")
    for _, r in templates.head(15).iterrows():
        print(f"   {r['pos']} {r['name']:<18} own {r['ownership_pct']:5.1f}% "
              f"| EO {r['eo_pct']:6.1f}%")

    print(f"\n🎯 DIFFERENTIAL (<10% dimiliki, ranked by forecast GW{gw + 1})"
          f" — {len(diffs)} kandidat"
          f"{'' if fc_df is None else f'  [forecast: {os.path.basename(fc_path)}]'}")
    for _, r in diffs.head(15).iterrows():
        pts = f"{r['fc_pts']:.2f}" if "fc_pts" in r and pd.notna(r.get("fc_pts")) else "  n/a"
        print(f"   {r['pos']} {r['name']:<18} own {r['ownership_pct']:5.1f}% "
              f"| EO {r['eo_pct']:5.1f}% | fc {pts}")

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, f"rival_ownership_gw{gw}.csv")
        ownership.sort_values("eo_pct", ascending=False).to_csv(out, index=False)
        print(f"\n💾 Full table: {out}")
    return ownership


def _data_dir():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--league-id", type=int, default=1348874,
                    help="Geromball league id")
    ap.add_argument("--team-id", type=int, default=8089312,
                    help="our FPL entry id")
    ap.add_argument("--top-n", type=int, default=100,
                    help="how many top-of-table managers to sample for ownership")
    ap.add_argument("--pages", type=int, default=40,
                    help="max standings pages to crawl for the ranking "
                         "(50 managers/page; Geromball needs ~17 to reach #835)")
    ap.add_argument("--gw", type=int, default=None,
                    help="completed gameweek to analyse (default: last done)")
    ap.add_argument("--no-save", action="store_true",
                    help="skip the CSV under data/experimental/")
    args = ap.parse_args()
    run(args.league_id, args.team_id, top_n=args.top_n, pages=args.pages,
        gw=args.gw,
        out_dir=None if args.no_save
        else os.path.join(_data_dir(), "experimental"))


if __name__ == "__main__":
    main()
