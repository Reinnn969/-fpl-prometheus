"""
utils.py — Helper functions for evaluation, visualization, and shared
squad/API fetching reused across scripts.
"""

import os
import sys
import re
import glob
import shutil
import requests
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error

FPL_API = "https://fantasy.premierleague.com/api"

# Numeric element_type -> labels
POS_FULL = {1: "GOALKEEPER", 2: "DEFENDER", 3: "MIDFIELDER", 4: "FORWARD"}
POS_SHORT = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
POS_NUM = {"GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}


def fetch_json(url, retries=3):
    """Fetch and parse a JSON response from the FPL API, with retries."""
    last_err = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError) as e:
            last_err = e
            if attempt < retries - 1:
                import time
                time.sleep(1 * (attempt + 1))
    raise last_err


def detect_ft_from_api(team_id: int = 8089312) -> int:
    """Detect free transfers available for next GW from public API.

    Uses `entry/<id>/history` -> `current[]` (`event_transfers` per GW)
    + `chips[]` (chip gameweeks).

    Roll rules (verified against official FPL app showing 2 FT for GW6):
      - normal GW: avail(n) = min(5, rem(n-1) + 1)
      - wildcard GW: FT RESET to 1 for next GW
      - freehit GW: FT restored to pre-FH value, NO roll that week
    Returns int 0-5, defaults to 1 on any failure.
    """
    import json
    import urllib.request
    try:
        with urllib.request.urlopen(
            f"https://fantasy.premierleague.com/api/entry/{team_id}/history/",
            timeout=15,
        ) as r:
            hist = json.load(r)
        cur = sorted(hist.get("current", []), key=lambda g: g["event"])
        if not cur:
            return 1
        chips = {int(c.get("event", -1)): c.get("name", "")
                 for c in hist.get("chips", [])}
        avail = 1
        for gw in cur:
            used = int(gw.get("event_transfers", 0) or 0)
            chip = chips.get(int(gw["event"]), "")
            if chip == "wildcard":
                avail = 1                      # reset
            elif chip == "freehit":
                pass                           # restore, no roll
            else:
                avail = min(5, max(0, avail - used) + 1)
        return int(avail)
    except Exception:
        return 1


def load_bootstrap():
    """Fetch and cache-ready bootstrap-static dataset."""
    return fetch_json(FPL_API + "/bootstrap-static/")


def season_end_gw(bootstrap):
    """Highest gameweek id in the season, or 38 when it cannot be derived.

    Everything that turns a horizon into a list of `gwN` columns must stop
    here: `range(next_gw, next_gw + horizon)` runs past the end of the season
    when the caller is near GW38, and a phantom `gw39` column does not exist in
    the fixtures feed. `build_forecast_rows` then takes its "no fixtures this
    GW" branch, which returns a frame with only 9 of the 43 model columns —
    and because that frame is not empty, `generate_forecast` proceeds to
    `rows_df[get_feature_columns()]` and dies with a KeyError.
    """
    ids = [int(e["id"]) for e in bootstrap.get("events") or []
           if e.get("id") is not None]
    return max(ids) if ids else 38


def detect_next_gw(bootstrap):
    """Return the id of the next (upcoming) gameweek."""
    events = bootstrap["events"]
    last = season_end_gw(bootstrap)
    nxt = [e for e in events if e.get("is_next")]
    if nxt:
        return nxt[0]["id"]
    cur = [e for e in events if e.get("is_current")]
    if cur:
        # After the GW38 deadline `is_next` is empty and this fallback would
        # otherwise hand callers gw39, which has no fixtures and no forecast
        # column. Clamp to the last real gameweek instead.
        return min(cur[0]["id"] + 1, last)
    import datetime
    now = datetime.datetime.now(datetime.timezone.utc)
    for e in events:
        dl = e.get("deadline_time")
        if dl:
            dl_dt = datetime.datetime.fromisoformat(dl.replace("Z", "+00:00"))
            if dl_dt > now:
                return e["id"]
    return None


# ---------------------------------------------------------------------------
# Storage: centralized copy-to-internal-storage (Termux /sdcard)
# ---------------------------------------------------------------------------

# Filename pattern -> category folder (matches the folders users maintain
# under ~/storage/shared/fpl/). Read left-to-right, first match wins.
_CATEGORY_RULES = [
    (re.compile(r"^dashboard_gw\d+\.html$", re.I), "dashboard"),
    (re.compile(r"^predictions_gw\d+\.csv$", re.I), "predictions"),
    (re.compile(r"^top_picks_gw\d+\.csv$", re.I), "top picks"),
    (re.compile(r"^weekly_report_gw\d+\.html$", re.I), "weekly report"),
    (re.compile(r"^fpl_export_gw\d+\.json$", re.I), "json"),
    (re.compile(r"^fpl-predictor_backup_.*\.zip$", re.I), "zip"),
]
# Files that deliberately stay at the fpl root (not per-gameweek output).
_ROOT_FILES = {"README.md", "README"}


def storage_fpl_root():
    """Locate the internal-storage fpl root folder; None if not set up.

    Termux exposes internal storage at ~/storage/shared (created by
    `termux-setup-storage`); some setups expose /sdcard directly. Returns
    the writable root, or None (callers print a warning, never raise).
    """
    shared = os.path.expanduser("~/storage/shared")
    if os.path.isdir(shared) and os.access(shared, os.W_OK):
        return os.path.join(shared, "fpl")
    if os.path.isdir("/sdcard") and os.access("/sdcard", os.W_OK):
        return "/sdcard/fpl"
    return None


def _derive_category(filename):
    """Map a filename to its target folder.

    Returns (category, kind) where category is the folder name under the fpl
    root (None = keep at root) and kind is one of 'mapped' / 'root' /
    'derived'. Unknown/new file types are derived from the filename: drop the
    _gwN suffix and extension, turn underscores into spaces (e.g.
    squad_rating_gw4.json -> 'squad rating').
    """
    for rx, cat in _CATEGORY_RULES:
        if rx.match(filename):
            return cat, "mapped"
    if filename in _ROOT_FILES:
        return None, "root"
    stem = os.path.splitext(filename)[0]
    stem = re.sub(r"_gw\d+$", "", stem)
    folder = stem.replace("_", " ").strip()
    if not folder:
        folder = "others"
    return folder, "derived"


def copy_to_storage(local_path, category=None, move=False):
    """
    Copy (or cut) one file into the internal-storage fpl folder, routing it to
    the right subfolder.

    categories:
      - dashboard_gwN.html  -> "dashboard"
      - predictions_gwN.csv -> "predictions"
      - top_picks_gwN.csv   -> "top picks"
      - weekly_report_gwN.html -> "weekly report"
      - fpl_export_gwN.json    -> "json"
      - fpl-predictor_backup_*.zip -> "zip" (use move=True to cut, not copy)
      - README.md           -> stays at the fpl root
      - anything else       -> folder derived from the filename (created
        automatically, with a notice to double-check the naming)

    If `category` is given explicitly it wins over the mappings. When the
    fpl/<...>/ folder does not exist yet it is created (os.makedirs,
    exist_ok=True). If storage was never set up (no ~/storage/shared and no
    /sdcard) a warning is printed and the file is left in place — this never
    raises.

    Returns the destination path on success, else None.
    """
    root = storage_fpl_root()
    if root is None:
        print("\nGagal salin ke internal storage — jalankan "
              "'termux-setup-storage' dulu di Termux, lalu izinkan akses "
              "storage saat diminta.")
        print(f"File tetap tersimpan normal di: "
              f"{os.path.dirname(os.path.abspath(local_path))}")
        return None

    filename = os.path.basename(local_path)
    if category is None or category == "":
        category, kind = _derive_category(filename)
    else:
        kind = "explicit"

    if category is None:  # root-level file (e.g. README.md)
        dest_dir = root
    else:
        dest_dir = os.path.join(root, category)

    try:
        created = not os.path.isdir(dest_dir)
        os.makedirs(dest_dir, exist_ok=True)
        if created:
            if kind == "derived":
                print(f"Folder baru dibuat untuk tipe file baru: {category}/ "
                      f"— cek apakah penamaan ini sudah sesuai keinginan.")
            else:
                print(f"Folder baru dibuat: {category}/")

        dst = os.path.join(dest_dir, filename)
        if move:
            shutil.move(local_path, dst)
            action = "Dipindahkan (cut) ke"
        else:
            shutil.copy2(local_path, dst)
            action = "Disalin ke"
        print(f"{action}: {dst}")
        return dst
    except Exception as e:
        print(f"\nGagal menyalin ke internal storage: {e}")
        return None


def find_forecast(processed_dir, gw_start, horizon):
    """
    Locate and load forecast_gwN_to_gwM.csv covering the full horizon.

    Canonical forecast-file loader shared by transfer_planner.py,
    wildcard_optimizer.py and chip_planner.py (single source of truth so the
    three consumers can never drift apart). Exits with a clear error if no
    CSV covers the requested range.

    Selection: an exact forecast_gw{start}_to_gw{end} file wins; otherwise the
    covering file that STARTS AT gw_start (i.e. the forecast generated most
    recently for this exact next_gw) is preferred over older forecasts whose
    range merely includes it, so stale files from previous weeks are never
    silently used.
    """
    gw_end = gw_start + horizon - 1
    path = os.path.join(processed_dir, f"forecast_gw{gw_start}_to_gw{gw_end}.csv")
    if os.path.exists(path):
        return pd.read_csv(path), path
    best, best_key = None, None
    for p in glob.glob(os.path.join(processed_dir, "forecast_gw*_to_gw*.csv")):
        m = re.search(r"forecast_gw(\d+)_to_gw(\d+)\.csv$", os.path.basename(p))
        if not m:
            continue  # ignore *_BEFORE / *_WITH_TC backups
        f_start, f_end = int(m.group(1)), int(m.group(2))
        if f_start <= gw_start and f_end >= gw_end:
            key = (0 if f_start == gw_start else 1,
                   gw_start - f_start,          # latest start still covering
                   -(f_end - f_start))          # then longest coverage
            if best_key is None or key < best_key:
                best_key, best = key, p
    if best is None:
        print(f"ERROR: no forecast CSV covering GW{gw_start}-GW{gw_end}. "
              f"Run multi_gw_forecast.py first.", file=sys.stderr)
        sys.exit(1)
    return pd.read_csv(best), best


def find_latest_predictions(processed_dir):
    """Return (path, gw_number) of the most recent predictions_gwN.csv."""
    pattern = os.path.join(processed_dir, "predictions_gw*.csv")
    matches = glob.glob(pattern)
    if not matches:
        print("ERROR: no predictions_gw*.csv found. Run inference.py first.",
              file=sys.stderr)
        sys.exit(1)

    def _gw_of(path):
        m = re.search(r"predictions_gw(\d+)\.csv$", path)
        return int(m.group(1)) if m else -1

    best = max(matches, key=_gw_of)
    return best, _gw_of(best)


def load_manual_squad(json_path, bootstrap, pred_by_id=None,
                      name_by_id=None, price_by_id=None, sell_prices=None,
                      team_id=None):
    """
    Build a squad_df + meta from a manual squad JSON (instead of the FPL API
    picks endpoint). The returned structure is EXACTLY the same format as
    fetch_squad(), so all downstream logic (starting XI, captain, budget, ...)
    works unchanged.

    JSON schema (see data/manual_squad_gw3.json):
        {
          "gw": 3,
          "bank": 0.4,                       # bank £m
          "captain": "Haaland",              # name OR element_id
          "vice_captain": "B.Fernandes",
          "starting_xi": ["Raya", ...],      # 11 starters (name or id)
          "bench": ["Button", ...]           # 4 bench (name or id)
        }

    Player names are matched against bootstrap-static web_name (exact match).
    If a name is not found (or is ambiguous between several players) the
    function stops with a clear error asking you to use the numeric
    element_id for that player instead.

    `sell_prices`: optional {element_id: sell_price_m} (see build_sell_prices);
    when provided it also drives meta["value_total"] (= selling power).
    `team_id`: alternative to `sell_prices` — when given (and sell_prices is
    not), the real sell prices are looked up from the FPL API. Pass one of the
    two, or the budget falls back to current prices and OVERSTATES what the
    squad can raise (1.20m on team 8089312).
    """
    import json as _json

    with open(json_path, "r", encoding="utf-8") as f:
        cfg = _json.load(f)

    elem_meta = {e["id"]: e for e in bootstrap["elements"]}
    # web_name -> element_id (web_name is unique per element)
    web_to_id = {}
    for e in bootstrap["elements"]:
        w = e.get("web_name")
        if w:
            web_to_id.setdefault(w, []).append(e["id"])
    web_to_id = {k: v[0] for k, v in web_to_id.items() if len(v) == 1}

    def resolve(val, field):
        """Return element_id for a name or int id; stop on any ambiguity."""
        if isinstance(val, (int,)) or (isinstance(val, str) and val.strip().isdigit()):
            eid = int(val)
            if eid not in elem_meta:
                print(f"ERROR [manual squad]: {field} = {val!r} -> element_id "
                      f"{eid} tidak ada di bootstrap-static.", file=sys.stderr)
                sys.exit(1)
            return eid, elem_meta[eid].get("web_name", str(eid))
        s = str(val).strip()
        if s in web_to_id:
            eid = web_to_id[s]
            return eid, s
        # exact web_name not found; guess if unambiguous case-insensitive/fuzzy
        cand = [eid for w, eid in web_to_id.items() if w.lower() == s.lower()]
        if len(cand) == 1:
            eid = cand[0]
            return eid, web_name_of(elem_meta[eid])
        if len(cand) > 1:
            print(f"ERROR [manual squad]: nama {val!r} ambigu (cocok dengan "
                  f"beberapa pemain: {[web_name_of(elem_meta[i]) for i in cand]}). "
                  f"Pakai element_id manual untuk pemain ini.", file=sys.stderr)
            sys.exit(1)
        print(f"ERROR [manual squad]: pemain {val!r} tidak ditemukan di "
              f"bootstrap-static (web_name). Pakai element_id manual sebagai "
              f"ganti nama untuk pemain ini.", file=sys.stderr)
        sys.exit(1)

    def web_name_of(e):
        return e.get("web_name", "?")

    # Resolve all players
    xi_ids = []
    for name in cfg["starting_xi"]:
        eid, nm = resolve(name, f"starting_xi[{name}]")
        xi_ids.append((eid, nm))
    bench_ids = []
    for name in cfg["bench"]:
        eid, nm = resolve(name, f"bench[{name}]")
        bench_ids.append((eid, nm))

    captain_name = cfg.get("captain", "")
    vice_name = cfg.get("vice_captain", "")
    cap_id, _ = resolve(captain_name, "captain") if captain_name else (None, None)
    vc_id, _ = resolve(vice_name, "vice_captain") if vice_name else (None, None)

    # Sanity: 11 starters + 4 bench = 15, no duplicates, captain in XI
    all_ids = [i for i, _ in xi_ids] + [i for i, _ in bench_ids]
    if len(xi_ids) != 11 or len(bench_ids) != 4:
        print(f"ERROR [manual squad]: starting_xi harus 11 & bench harus 4 "
              f"(dapat {len(xi_ids)}/{len(bench_ids)}).", file=sys.stderr)
        sys.exit(1)
    if len(set(all_ids)) != len(all_ids):
        print("ERROR [manual squad]: ada pemain yang dobel di starting_xi/bench.",
              file=sys.stderr)
        sys.exit(1)
    if cap_id is not None and cap_id not in [i for i, _ in xi_ids]:
        print("ERROR [manual squad]: captain harus ada di starting_xi.",
              file=sys.stderr)
        sys.exit(1)

    rows = []
    for i, (eid, nm) in enumerate(xi_ids):
        info = elem_meta[eid]
        pos_num = info.get("element_type", 0)
        mult = 2 if eid == cap_id else 1
        rows.append({
            "element_id": eid,
            "name": (name_by_id or {}).get(eid, nm),
            "position": POS_SHORT.get(pos_num, "???"),
            "pos_num": pos_num,
            "multiplier": mult,
            "is_captain": eid == cap_id,
            "is_vice_captain": eid == vc_id,
            "pred": (pred_by_id or {}).get(eid, np.nan),
            "price_m": (price_by_id or {}).get(eid, info.get("now_cost", np.nan) / 10.0),
            "team_id": info.get("team"),
        })
    for i, (eid, nm) in enumerate(bench_ids):
        info = elem_meta[eid]
        pos_num = info.get("element_type", 0)
        rows.append({
            "element_id": eid,
            "name": (name_by_id or {}).get(eid, nm),
            "position": POS_SHORT.get(pos_num, "???"),
            "pos_num": pos_num,
            "multiplier": 0,
            "is_captain": False,
            "is_vice_captain": eid == vc_id,
            "pred": (pred_by_id or {}).get(eid, np.nan),
            "price_m": (price_by_id or {}).get(eid, info.get("now_cost", np.nan) / 10.0),
            "team_id": info.get("team"),
        })
    squad_df = pd.DataFrame(rows)

    # Sell-price column. A price pinned in the JSON wins for that player
    # (most specific statement); the rest come from the `sell_prices` argument
    # or, failing that, a team_id lookup. Only when no source at all is
    # available does the current price get used — and that OVERSTATES selling
    # power, so callers that can reach the API should pass team_id.
    # The JSON pin exists because a transfer confirmed in the app may not be
    # visible in entry/{id}/transfers/ yet; the JSON is then the only record
    # of what the new player cost, and he sells at that price this week.
    pinned = {}
    for val, price in (cfg.get("sell_prices") or {}).items():
        eid, _ = resolve(val, f"sell_prices[{val}]")
        pinned[eid] = float(price)
    if not sell_prices and team_id:
        try:
            sell_prices = build_sell_prices(
                bootstrap, squad_df["element_id"].tolist(), team_id=team_id)
        except Exception as e:
            print(f"  (load_manual_squad: harga jual tak dapat dihitung "
                  f"({e}) — fallback ke harga sekarang.)")
    if sell_prices or pinned:
        merged = dict(sell_prices or {})
        merged.update(pinned)
        squad_df["sell_price_m"] = squad_df["element_id"].map(merged)
        # Any player with no price at all falls back to the current price.
        squad_df["sell_price_m"] = squad_df["sell_price_m"].fillna(
            squad_df["price_m"])
    else:
        squad_df["sell_price_m"] = squad_df["price_m"]

    value_total = float(squad_df["sell_price_m"].sum())
    meta = {
        "bank": float(cfg.get("bank", 0)),
        "value_total": value_total,
        "event_transfers_cost": 0,
        "manager_name": "MANUAL OVERRIDE",
        "team_name": "MANUAL OVERRIDE",
        "overall_rank": None,
    }
    return squad_df, meta


# In-process cache so fetch_squad (called by several modules in one run)
# does not re-download the same transfers/element-summaries each time.
_TRANSFERS_CACHE = {}
_ELEMENT_SUMMARY_CACHE = {}


def build_sell_prices(bootstrap, element_ids, team_id=None):
    """
    Reconstruct each player's FPL SELL price — what you actually bank when you
    sell them (only HALF of a price rise since you bought the player counts).
    Public FPL API only, no login needed. Returns {element_id: sell_price_m}.

    Buy-price source (per player):
      - transferred IN via entry/{team_id}/transfers/ -> the LAST
        element_in_cost (exact price FPL charged, tenths of £m).
      - GW1-held (no transfer-in this season) -> element-summary/{id}/ round-1
        'value' (price when the initial squad was picked).
      - fallback (rare: player added manually outside the API trail) ->
        current now_cost.

    Sell rule (in tenths of £m):
      now <= paid  -> sell = now
      now > paid   -> sell = paid + floor((now - paid) / 2)

    Verified against the element_out_cost FPL actually recorded on 13/14 real
    transfers (the lone mismatch was a same-window price-change timing edge),
    and reproduces the reported team value within ±0.1m.
    """
    element_ids = list(dict.fromkeys(element_ids))
    id_set = set(element_ids)
    now_cost = {e["id"]: int(e["now_cost"]) for e in bootstrap["elements"]
                if e["id"] in id_set}

    def _transfers():
        payload = _TRANSFERS_CACHE.get(team_id)
        if payload is None:
            payload = fetch_json(f"{FPL_API}/entry/{team_id}/transfers/")
            _TRANSFERS_CACHE[team_id] = payload
        return payload

    def _round1_price(eid):
        hist = _ELEMENT_SUMMARY_CACHE.get(eid)
        if hist is None:
            hist = fetch_json(f"{FPL_API}/element-summary/{eid}/")["history"]
            _ELEMENT_SUMMARY_CACHE[eid] = hist
        return next((x.get("value") for x in hist if x.get("round") == 1), None)

    buy_price = {}
    if team_id:
        try:
            # entry/transfers are newest-first; iterate reversed so an element
            # bought twice keeps its LAST (most recent) buy price.
            for t in reversed(_transfers()):
                buy_price[int(t["element_in"])] = int(t["element_in_cost"])
        except Exception as e:
            print(f"  (build_sell_prices: riwayat transfer tak dapat dibaca "
                  f"({e}) — fallback ke now_cost untuk harga jual.)")

    sell = {}
    for eid in element_ids:
        paid = buy_price.get(eid)
        if paid is None:
            try:
                r1 = _round1_price(eid)
                paid = int(r1) if r1 is not None else None
            except Exception:
                paid = None
        now = now_cost.get(eid)
        if paid is None or now is None:
            sell[eid] = (now_cost.get(eid) or 0) / 10.0
        elif now <= paid:
            sell[eid] = now / 10.0
        else:
            sell[eid] = (paid + (now - paid) // 2) / 10.0
    return sell


def fetch_squad(team_id, current_gw, bootstrap, pred_by_id=None,
                name_by_id=None, price_by_id=None):
    """
    Fetch the locked squad for `current_gw` (last gameweek whose deadline
    passed) and return (squad_df, meta).

    squad_df columns: element_id, name, position (GKP/DEF/MID/FWD),
    pos_num, multiplier, is_captain, is_vice_captain, pred, price_m,
    sell_price_m (FPL sell value — what you actually bank on a sale).
    meta dict: bank, value_total (= sum of sell_price_m, i.e. real selling
    power; budget = value_total + bank), event_transfers_cost, manager_name,
    team_name, overall_rank.
    """
    entry = fetch_json(f"{FPL_API}/entry/{team_id}/")
    picks_data = fetch_json(f"{FPL_API}/entry/{team_id}/event/{current_gw}/picks/")

    # Anti-Free-Hit guard: when `current_gw` was a Free Hit, event/{current_gw}
    # /picks/ returns the temporary Free Hit lineup. FPL reverts the real squad
    # automatically after that deadline, so walk back event-by-event until we
    # find an event whose active_chip is NOT "freehit". That event's lineup is
    # the squad the team actually owns going forward (wildcard stays valid).
    while picks_data.get("active_chip") == "freehit" and current_gw > 1:
        current_gw -= 1
        picks_data = fetch_json(
            f"{FPL_API}/entry/{team_id}/event/{current_gw}/picks/")

    entry_history = picks_data.get("entry_history", {}) or {}
    bank = entry_history.get("bank", 0) / 10.0
    event_transfers_cost = entry_history.get("event_transfers_cost", 0)

    elem_meta = {e["id"]: e for e in bootstrap["elements"]}

    rows = []
    for p in picks_data["picks"]:
        el = p["element"]
        info = elem_meta.get(el, {})
        pos_num = info.get("element_type", 0)
        rows.append({
            "element_id": el,
            "name": (name_by_id or {}).get(el, info.get("web_name", "?")),
            "position": POS_SHORT.get(pos_num, "???"),
            "pos_num": pos_num,
            "multiplier": p.get("multiplier", 0),     # 2=captain,1=start,0=bench
            "is_captain": p.get("is_captain", False),
            "is_vice_captain": p.get("is_vice_captain", False),
            "pred": (pred_by_id or {}).get(el, np.nan),
            "price_m": (price_by_id or {}).get(el, info.get("now_cost", np.nan) / 10.0),
            "team_id": info.get("team"),
        })
    squad_df = pd.DataFrame(rows)

    # Accurate per-player sell prices (FPL banks only half of a price rise).
    # meta["value_total"] then becomes true selling power, so
    # budget = value_total + bank is exactly what transfers can spend.
    sell_prices = build_sell_prices(bootstrap, list(squad_df["element_id"]),
                                    team_id=team_id)
    squad_df["sell_price_m"] = squad_df["element_id"].map(sell_prices)
    value_total = float(squad_df["sell_price_m"].sum())
    bank = float(bank)

    meta = {
        "bank": bank,
        "value_total": value_total,
        "event_transfers_cost": event_transfers_cost,
        "manager_name": (entry.get("player_first_name", "")
                         + " " + entry.get("player_last_name", "")).strip(),
        "team_name": entry.get("name", ""),
        "overall_rank": entry.get("summary_overall_rank"),
    }
    return squad_df, meta


def evaluate_model(y_true, y_pred, model_name="model", top_k=20, rounds=None):
    """
    Print MAE, RMSE, and per-gameweek ranking metrics.

    The team-selection use case cares about RANKING within a gameweek (you
    pick your XI/captain each week), not global ranking across all weeks.
    So when `rounds` is provided:
      - Spearman rho and precision@top_k are computed PER GAMEWEEK and
        averaged, which is the meaningful squad-selection signal.
      - An overall (all-rows) Spearman is also reported for reference.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    overall_rho, _ = spearmanr(y_true, y_pred)

    print(f"\n{model_name} Performance:")
    print(f"  MAE:                {mae:.4f}")
    print(f"  RMSE:               {rmse:.4f}")
    print(f"  Spearman rho (overall rows): {overall_rho:.4f}")

    if rounds is not None:
        df = pd.DataFrame({"y": y_true, "p": y_pred, "round": np.asarray(rounds)})
        rho_per_gw, p20_per_gw = [], []
        for _, grp in df.groupby("round"):
            if len(grp) < 2:
                continue
            rho_gw, _ = spearmanr(grp["y"], grp["p"])
            rho_per_gw.append(rho_gw)
            p20_per_gw.append(precision_at_k(grp["y"].values, grp["p"].values, k=top_k))
        avg_rho = (np.mean(rho_per_gw) if rho_per_gw else float("nan"))
        avg_p20 = (np.mean(p20_per_gw) if p20_per_gw else float("nan"))
        print(f"  Spearman rho (per-GW mean):   {avg_rho:.4f}")
        print(f"  Precision@{top_k} (per-GW mean): {avg_p20:.4f}")
    else:
        avg_rho = float("nan")
        avg_p20 = precision_at_k(y_true, y_pred, k=top_k)
        print(f"  Precision@{top_k} (overall rows): {avg_p20:.4f}")

    return {
        "model": model_name,
        "mae": mae,
        "rmse": rmse,
        "spearman_overall": overall_rho,
        "spearman_per_gw": avg_rho,
        f"precision@{top_k}_per_gw": avg_p20,
    }


def precision_at_k(y_true, y_pred, k=20):
    """
    Precision@k: of the k players predicted to score highest (within one
    gameweek), what fraction actually rank in the true top-k by points.
    """
    n = len(y_true)
    if n == 0:
        return float("nan")
    k = min(k, n)
    true_topk = set(np.argsort(y_true)[-k:])
    pred_topk = set(np.argsort(y_pred)[-k:])
    return len(true_topk & pred_topk) / k


def print_feature_importance(importance_dict, top_n=25):
    """Print top_n features by importance from a dict {feature: importance}."""
    sorted_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
    print(f"\nTop {top_n} Features by Importance:")
    print("-" * 45)
    for rank, (feat, imp) in enumerate(sorted_features[:top_n], 1):
        print(f"  {rank:2d}. {feat:<40s} {imp:.4f}")
