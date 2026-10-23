"""
weekly_report.py — One-command weekly FPL workflow.

Bundles the whole week's pipeline into a single entry point, reusing the
already-existing functions in inference.py / squad_analysis.py /
transfer_planner.py / chip_planner.py / wildcard_optimizer.py / utils.py
(no duplicated logic).

ALUR:
  1. Fetch live data + predict all players (inference.run_prediction), saving
     predictions_gw<GW>.csv and top picks per position.
  2. INTERACTIVE prompt (right after next_gw is detected):
       a) free transfers available now?  (only question — no chip question)
     The wildcard/freehit interactive branches were REMOVED: run those scenarios
     manually via wildcard_optimizer.py or chip_planner.py (run_free_hit) instead.
  2b. Multi-GW forecast is ALWAYS regenerated fresh from the latest data
      (multi_gw_forecast.generate_forecast) — never a cached/stale forecast
      file. One snapshot drives squad analysis, transfer plan AND chip timing,
      so a single report can never mix different-age prediction bases.
  3. Always the normal flow: squad_analysis + transfer_planner + chip_planner.
  4. AUTO CHIP CALLOUT at the very top (terminal + HTML): after chip_planner
     evaluates, if the GW being predicted equals the best GW of a still-available
     chip (Bench Boost / Triple Captain / Free Hit / Wildcard), show a prominent
     "⭐ REKOMENDASI CHIP ... SEKARANG" note; otherwise a short "no chip this GW,
     next best is ..." line. The full chip-timing table stays below as detail.
     This is a recommendation only — the decision stays with the user.
  5. --squad-override is threaded into every squad-based step.

OUTPUT:
  a) Short terminal ringkasan (top 5 overall, squad rating + pts, main
     recommendation, chip timing when relevant). No 651-player dump.
  b) Single-page offline mobile-friendly HTML dashboard (data/processed/
     weekly_report_gw<GW>.html) with clear sections, then copied to the
     phone's internal storage (reusing inference's storage logic).

Usage:
    python3 src/weekly_report.py --team-id 8089312 [--squad-override path] [--horizon 4]
"""

import os
import sys
import argparse

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from inference import (_project_root, FPL_API, fetch_json, run_prediction,
                       copy_to_storage as sync_gw_to_storage, audit_overrides)
from utils import load_bootstrap, detect_next_gw, copy_to_storage, detect_ft_from_api
from squad_analysis import analyze_squad
from transfer_planner import run_plan
from chip_planner import run_chip_planner
from press_conference_parser import fetch_fpl_news, parse_text_with_llm, update_overrides
import multi_gw_forecast  # fetch_all_summaries / load_team_strengths
import check_team_mismatches as teamck
import verify_feature_parity as parity
from dashboard_style import DASHBOARD_CSS, svg_pitch, svg_plan_bars, svg_chip_bars

POS_SHORT = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
POS_FULL = {1: "Goalkeeper", 2: "Defender", 3: "Midfielder", 4: "Forward"}

# Chip planner: internal chip key -> (display name, best-eval key, gain metric)
CHIP_DISPLAY = {"bench_boost": "Bench Boost", "triple_captain": "Triple Captain",
                "free_hit": "Free Hit", "wildcard": "Wildcard"}
CHIP_BEST_KEY = {"bench_boost": "bench_best", "triple_captain": "tc_best",
                 "free_hit": "fh_best", "wildcard": "wc_best"}
CHIP_METRIC = {"bench_boost": "bench_pts", "triple_captain": "captain_pts",
               "free_hit": "gain", "wildcard": "gain"}


def _fmt_gw(g):
    """Normalize a GW key ('gw3' or 3) to int for display."""
    if g is None:
        return ""
    s = str(g)
    if s.startswith("gw"):
        s = s[2:]
    try:
        return int(s)
    except ValueError:
        return g


# ---------------------------------------------------------------------------
# Ownership / differential layer (informasi tambahan — BUKAN optimasi baru)
# ---------------------------------------------------------------------------

# Ownership tier thresholds (FPL selected_by_percent) live in `_ownership_tier`
# below. Differentials matter for OVERALL RANK, not raw points: a captain the
# whole template owns is low risk but low upside; a true differential can jump
# you far up the ranks.
_TIER_RANK = {"template": 4, "popular": 3, "differential": 2, "punt": 1}


def _ownership_tier(pct):
    """Classify an ownership % into template/popular/differential/punt."""
    if pct is None or (isinstance(pct, float) and pd.isna(pct)):
        return "unknown"
    p = float(pct)
    if p > 40.0:
        return "template"
    if p >= 15.0:
        return "popular"
    if p >= 5.0:
        return "differential"
    return "punt"


def _ownership_by_id(bootstrap):
    """Map element_id -> selected_by_percent (%) from the live bootstrap."""
    return {e["id"]: float(e.get("selected_by_percent") or 0)
            for e in (bootstrap.get("elements") or [])
            if e.get("id") is not None}


def _differential_alts(eid, fc_df, own_by_id, next_gw, owned_eids,
                       pos=None, price=None, pred=None,
                       radius=0.10, price_band=1.0, n=2):
    """
    Cari pemain 'differential setara' utk sebuah transfer-in (PURE INFO):
    posisi SAMA, harga dalam ±price_band (juta), prediksi GW{next_gw} dalam
    radius ±radius terhadap pemain tsb, TAPI tier ownership STRICTLY lebih
    rendah (lebih jarang dimiliki). Tidak menyentuh solver/objective — hanya
    opsi tambahan utk user yang mau ambil risiko demi overall rank.
    """
    try:
        base = fc_df[fc_df["element_id"] == eid].iloc[0]
    except (IndexError, KeyError):
        return []
    base_pos = pos if pos is not None else base["position"]
    base_price = price if price is not None else float(base.get("value", 0)) / 10.0
    base_pred = pred if pred is not None else float(base.get(f"gw{next_gw}") or 0)
    if base_pred is None or base_pred <= 0:
        return []
    own = own_by_id.get(eid, 0.0)
    in_tier = _ownership_tier(own)
    in_rank = _TIER_RANK.get(in_tier, 0)
    col = f"gw{next_gw}"
    cands = []
    for _, r in fc_df.iterrows():
        ceid = r["element_id"]
        if ceid == eid or ceid in owned_eids:
            continue
        if r.get("position") != base_pos:
            continue
        cprice = float(r.get("value", 0)) / 10.0
        if abs(cprice - base_price) > price_band:
            continue
        cpred = float(r.get(col) or 0)
        if cpred < base_pred * (1 - radius) or cpred > base_pred * (1 + radius):
            continue
        cpct = own_by_id.get(ceid, 0.0)
        ctier = _ownership_tier(cpct)
        if _TIER_RANK.get(ctier, 0) >= in_rank:
            continue
        cands.append({"element_id": int(ceid), "name": r["name"],
                      "team": r.get("team", "?"), "price_m": cprice,
                      "position": POS_SHORT.get(int(r.get("position") or 0), "?"),
                      "predicted_points": cpred, "ownership_pct": cpct,
                      "ownership_tier": ctier})
    cands.sort(key=lambda d: d["predicted_points"], reverse=True)
    return cands[:n]


# ---------------------------------------------------------------------------
# Pre-flight guardrails
# ---------------------------------------------------------------------------

def _preflight(bootstrap, fixtures_df, next_gw, summaries):
    """
    Run the feature-parity regression + team-label audit BEFORE anything is
    recommended. Any indication of train/serve skew (the bug class that has
    already hit FOUR times: team field, opp_strength=0, team_changed,
    position/GKP encoding) aborts the run with a clear error.
    """
    print("\n=== PRE-FLIGHT CHECKS (fail-fast guardrails) ===")

    # 1. Feature parity — ALL players (~650), REAL data, shared summaries.
    print("\n[1/3] Feature parity (feature_engine / inference / multi_gw_forecast)...")
    ok_p, fails_p, notes_p = parity.run_parity(
        bootstrap=bootstrap, fixtures_df=fixtures_df, summaries=summaries,
        strength=None, target_gw=next_gw, fast=True, verbose=False)
    if not ok_p:
        print("FEATURE PARITY: FAILED — refusing to recommend on a skew.",
              file=sys.stderr)
        for msg in fails_p:
            print("  - " + msg, file=sys.stderr)
        print("\n(Abort: parity must pass before any transfer/wildcard/chip "
              "recommendation is produced.)", file=sys.stderr)
        sys.exit(1)
    for n in notes_p:
        if "VALUE parity" in n or "Cohort" in n:
            print("  " + n)

    # 2. Stale overrides — a hand-maintained xM=0 entry silently zeroes every
    #    prediction for a player the API says is available and starting. The
    #    parser can never clear one (it only merges, and only sees players
    #    that still have `news`), so check the file against the live API here.
    print("\n[2/3] Override freshness (data/overrides.json vs live API)...")
    stale_ovr = audit_overrides(bootstrap)
    if stale_ovr:
        for s in stale_ovr:
            print(f"  STALE OVERRIDE {s['name']}: {s['reason']}",
                  file=sys.stderr)
        print("OVERRIDE AUDIT: FAILED — fix data/overrides.json before "
              "recommending.", file=sys.stderr)
        sys.exit(1)
    print("  OK.")

    # 3. Team labels in every persisted inference output MUST match the live API.
    print("\n[3/3] Team-label audit (all predictions/forecast CSVs vs bootstrap)...")
    bootstrap_teams = teamck.bootstrap_teams_from_bootstrap(bootstrap)
    ok_t, hard_t, _ = teamck.run_team_check(bootstrap_teams=bootstrap_teams,
                                            verbose=False)
    for m in hard_t[:10]:
        print(f"  MISMATCH {m['name']:<18} csv={m['csv_team']:<16} "
              f"!= bootstrap={m['bootstrap_team']}  ({m['file']})")
    if not ok_t:
        print(f"TEAM-LABEL AUDIT: FAILED ({len(hard_t)} mismatches in "
              "inference outputs) — see above.", file=sys.stderr)
        sys.exit(1)
    print("  OK.")


def _check_fresh_predictions(save_path, bootstrap):
    """Re-check the freshly written predictions CSV before recommending."""
    if save_path is None:
        return
    bootstrap_teams = teamck.bootstrap_teams_from_bootstrap(bootstrap)
    bad = teamck.check_csv(save_path, bootstrap_teams, "predictions_fresh")
    if bad:
        for m in bad[:10]:
            print(f"  MISMATCH {m['name']:<18} csv={m['csv_team']:<16} "
                  f"!= bootstrap={m['bootstrap_team']}", file=sys.stderr)
        print(f"FRESH predictions team labels wrong ({len(bad)}) — aborting.",
              file=sys.stderr)
        sys.exit(1)


# ---------------------------------------------------------------------------
# Interactive prompt
# ---------------------------------------------------------------------------

def ask_free_transfers():
    """Ask how many free transfers the user has right now.

    Non-interactive safe: catches EOFError (cron/pipe) and auto-detects
    from the FPL API transfers endpoint, falling back to 1.
    """
    try:
        while True:
            raw = input("Berapa free transfer yang kamu punya sekarang? ").strip()
            try:
                v = int(raw)
                if v < 0:
                    raise ValueError
                return v
            except ValueError:
                print("  (jawab dengan angka >= 0, misal: 1)")
    except EOFError:
        # Non-interactive (cron job): auto-detect from API
        print("  (non-interactive: auto-detect FT dari API...)")
        ft = detect_ft_from_api()
        print(f"  -> auto FT = {ft}")
        return ft


def _chip_callout(chip, next_gw):
    """
    AUTO recommendation callout for the GW being predicted (next_gw), based on
    the still-available chips evaluated by chip_planner. Report-only: the
    decision whether to actually play the chip stays with the user.

    Returns a dict:
      {"type": "recommend"|"next"|"none", "chip": str|None, "gw": int|None,
       "gain": float|None, "text": str}
    - "recommend": next_gw IS the best GW of an available chip.
    - "next":      no available chip is best this GW; shows the next-best one.
    - "none":      no usable evaluation data at all.
    """
    if not chip or "avail" not in chip or not chip.get("avail"):
        return {"type": "none", "text": "Tidak ada chip yang direkomendasikan "
                "untuk GW ini (tidak ada chip tersisa / evaluasi gagal)."}
    ev = chip.get("evals") or {}
    best_of = {}   # chip_key -> (best_gw_int, gain_float)
    for c in chip["avail"]:
        b = ev.get(CHIP_BEST_KEY.get(c))
        m = CHIP_METRIC.get(c)
        if b is None or b.get("gw") is None or pd.isna(b.get(m)):
            continue
        best_of[c] = (int(_fmt_gw(b["gw"])), float(b[m]))
    if not best_of:
        return {"type": "none", "text": "Tidak ada chip yang direkomendasikan "
                "untuk GW ini (belum ada perkiraan gain untuk chip tersisa)."}
    now = GW = _fmt_gw(next_gw)
    hits = {c: g for c, (g, _) in best_of.items() if g == now}
    if hits:
        pick = max(hits, key=lambda c: best_of[c][1])
        gw, gain = best_of[pick]
        text = (f"⭐ REKOMENDASI CHIP: Model menyarankan pakai "
                f"{CHIP_DISPLAY[pick]} SEKARANG (GW{gw}) — estimasi gain "
                f"+{gain:.2f} poin.")
        return {"type": "recommend", "chip": CHIP_DISPLAY[pick], "gw": gw,
                "gain": gain, "text": text,
                # Kept apart from `text` so both renderers (console and HTML)
                # show it exactly once without re-deriving it from the wording.
                "disclaimer": "Ini rekomendasi, keputusan pakai/tidak tetap di "
                              "tangan kamu."}
    pick = max(best_of, key=lambda c: best_of[c][1])
    gw, gain = best_of[pick]
    text = (f"Tidak ada chip yang direkomendasikan untuk GW ini. Chip terbaik "
            f"berikutnya: {CHIP_DISPLAY[pick]} di GW{gw} (+{gain:.2f} poin).")
    return {"type": "next", "chip": CHIP_DISPLAY[pick], "gw": gw,
            "gain": gain, "text": text,
            "disclaimer": "Evaluasi chip otomatis — detail chip timing di bawah."}


# ---------------------------------------------------------------------------
# Data prep helpers
# ---------------------------------------------------------------------------

def _norm_preds(out):
    """Predictions come out already sorted with numeric 'position'."""
    return out


def _squad_markup(sqa, own_by_id=None, bootstrap=None, fixtures=None, gw=None):
    """Build (xi_rows, bench_rows) lists of dicts for the dashboard.
    When own_by_id (element_id -> ownership %) is given, each row carries
    ownership_pct + ownership_tier so the report can flag differential picks.
    Rows carry the same display fields as _lineup_rows (team + opponent), so
    the fallback path renders identically to the solved one.
    """
    own_by_id = own_by_id or {}
    team_short = {t["id"]: t.get("short_name", "")
                  for t in (bootstrap or {}).get("teams") or []}

    def _row(r, flag=""):
        eid = r.get("element_id")
        has = eid not in (None, "") and not pd.isna(eid)
        eid = int(eid) if has else None
        opct = own_by_id.get(eid, 0.0)
        tid = int(r["team_id"]) if has and not pd.isna(r.get("team_id")) else None
        return {
            "pos": r["position"], "name": r["name"], "pred": (None if pd.isna(r["pred"]) else round(float(r["pred"]), 2)),
            "flag": flag,
            "ownership_pct": round(opct, 1),
            "ownership_tier": _ownership_tier(opct),
            "team": team_short.get(tid, ""),
            "opponent": _opp_for(tid, bootstrap, fixtures, gw),
            "element_id": eid}

    xi = [_row(r, "[C]" if r["is_captain"] else ("[VC]" if r["is_vice_captain"] else ""))
          for _, r in sqa["starting"].iterrows()]
    bench = [_row(r) for _, r in sqa["bench"].iterrows()]
    return xi, bench


def _top_by_pos(out, top_n=10):
    """Return ordered dict pos_int -> list of {name, team, pred} (top_n per pos)."""
    res = {}
    for pos in [1, 2, 3, 4]:
        sub = out[out["position"] == pos].head(top_n)
        res[pos] = [{"name": r["name"], "team": r["team"],
                     "pred": round(float(r["predicted_points"]), 2)} for _, r in sub.iterrows()]
    return res


def _pnum(v):
    """Position may arrive as int (1-4) or short string ('GKP'/'GK'/...)."""
    if v is None:
        return 0
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
        return int(v)
    s = str(v).upper()
    return {"GKP": 1, "GK": 1, "DEF": 2, "MID": 3, "FWD": 4}.get(s, 0)


def _opp_for(team_id, bootstrap, fixtures, gw):
    """Derive formatted opponent fixture string e.g. 'vs MCI (H)' or 'at MUN (A)'."""
    if team_id is None or fixtures is None or bootstrap is None:
        return ""
    gw_int = _fmt_gw(gw)
    team_short = {}
    if isinstance(bootstrap, dict):
        for t in bootstrap.get("teams") or []:
            if t.get("id") is not None:
                team_short[t["id"]] = t.get("short_name", f"T{t['id']}")

    # Search fixtures for team_id at GW
    fix_list = fixtures if isinstance(fixtures, list) else (
        fixtures.to_dict("records") if hasattr(fixtures, "to_dict") else [])

    for f in fix_list:
        event = f.get("event") or f.get("gw")
        if _fmt_gw(event) != gw_int:
            continue
        th = f.get("team_h")
        ta = f.get("team_a")
        if th == team_id:
            opp_name = team_short.get(ta, f"T{ta}")
            return f"vs {opp_name} (H)"
        if ta == team_id:
            opp_name = team_short.get(th, f"T{th}")
            return f"at {opp_name} (A)"
    return ""


def _lineup_rows(plan_dict, gw, own_by_id=None, bootstrap=None, fixtures=None):
    """Dashboard-format (xi, bench) rows from a standalone plan dict or optimizer result."""
    own_by_id = own_by_id or {}

    # Map element id to team name from bootstrap
    team_by_id = {}
    if bootstrap and isinstance(bootstrap, dict):
        for e in bootstrap.get("elements") or []:
            tid = e.get("team")
            if tid is not None:
                team_by_id[e["id"]] = tid
        team_short_map = {t["id"]: t.get("short_name", "") for t in bootstrap.get("teams") or []}
    else:
        team_short_map = {}

    def _build_row(r):
        eid = r.get("id") or r.get("element_id")
        if eid is None:
            return None
        eid = int(eid)
        pos = r.get("pos") or r.get("position")
        name = r.get("name", "")
        pred = (None if (r.get("pred") is None or pd.isna(r.get("pred")))
                else round(float(r["pred"]), 2))
        flag = "[C]" if r.get("captain") else ("[VC]" if r.get("vice_captain") else "")
        opct = own_by_id.get(eid, 0.0)

        # Club id (bootstrap is authoritative); fall back to a plain short name.
        tid = team_by_id.get(eid)
        team_str = team_short_map.get(tid) or str(r.get("team") or "")

        opp_str = _opp_for(tid, bootstrap, fixtures, gw)

        return {
            "element_id": eid,
            "id": eid,
            "pos": pos,
            "name": name,
            "pred": pred,
            "flag": flag,
            "team": team_str,
            "opponent": opp_str,
            "ownership_pct": round(float(opct), 1),
            "ownership_tier": _ownership_tier(opct),
        }

    opt_xi = []
    for r in plan_dict.get("xi_list", []):
        row = _build_row(r)
        if row:
            opt_xi.append(row)

    opt_bench = []
    for r in plan_dict.get("bench_list", []):
        row = _build_row(r)
        if row:
            opt_bench.append(row)

    return opt_xi, opt_bench


# ---------------------------------------------------------------------------
# Terminal ringkasan
# ---------------------------------------------------------------------------

def _print_ringkasan(next_gw, current_gw, out, branch_result):
    gw = next_gw
    summary = branch_result["summary"]

    callout = summary.get("chip_callout")
    if callout and callout.get("text"):
        print("\n" + "=" * 72)
        print(callout["text"])
        if callout.get("disclaimer"):
            print(callout["disclaimer"])
        print("=" * 72 + "\n")

    print("=" * 72)
    print(f"WEEKLY REPORT — GW{gw}  (current/locked: GW{current_gw})")
    print("=" * 72)

    print("\n--- TOP 5 OVERALL (GW{}) ---".format(gw))
    for _, r in out.head(5).iterrows():
        print(f"  {r['name']:<18}{r['team']:<12}{r['predicted_points']:>7.2f}")

    if summary.get("squad_rating") is not None:
        print("\n--- SQUAD RATING (GW{}) ---".format(current_gw))
        print(f"  Rating: {summary['squad_rating']}/100"
              f"  |  XI pts (captain x2): {summary['squad_xi_pts']:.2f}"
              f"  |  XI base: {summary['squad_xi_base']:.2f}")
        print(f"  Squad value: {summary['budget']:.1f}m")

    print("\n--- REKOMENDASI ---")
    for line in summary.get("recommendation", ["(no recommendation)"]):
        print("  " + line)

    if summary.get("chip_timing"):
        print("\n--- CHIP TIMING (best GW / est gain) ---")
        for name, gws, gain in summary["chip_timing"]:
            gw_s = f"GW{_fmt_gw(gws)}" if gws is not None else "-"
            gain_s = f"{gain:.2f}" if isinstance(gain, (int, float, np.floating)) else "-"
            print(f"  {name:<16} {gw_s:<6}  est +{gain_s} pts")

    print("\n--- MILLSTONES / NOTES ---")
    for line in summary.get("notes", []):
        print("  " + line)

    # Squad post-transfer or fallback
    sq = branch_result.get("squad") or {}
    xi = sq.get("xi", [])
    bench = sq.get("bench", [])

    if branch_result.get("post_transfer"):
        pt = branch_result["post_transfer"]
        print(f"\n--- SQUAD POST-TRANSFER ({pt['gw']}, {pt['formation']}) ---")
        print(f"  Captain: {pt['captain']} | VC: {pt['vice_captain']}")
    else:
        print("\n--- SQUAD SAAT INI ---")

    def _pos(r):
        return POS_SHORT.get(_pnum(r.get("pos")), str(r.get("pos") or "?"))

    for r in xi:
        opp = f" ({r['opponent']})" if r.get("opponent") else ""
        print(f"  {_pos(r):<4} {r['name']:<18} {r.get('flag', ''):<5}{opp}")

    print("\n--- BENCH SUB ORDER ---")
    for i, r in enumerate(bench):
        p = _pos(r)
        # FPL bench order: GK first ("Sub GK"), then outfield subs 1..3.
        lbl = "Sub GK" if (i == 0 and p == "GK") else f"Sub {i}"
        print(f"  {lbl:<8} {_pos(r):<4} {r['name']:<18} {r.get('flag', ''):<5}")

    print("=" * 72)


# ---------------------------------------------------------------------------
# Branch runners — each returns a dict with .summary used by both print & html
# ---------------------------------------------------------------------------

def _run_tidak(next_gw, current_gw, team_id, horizon, ft, squad_override, bootstrap, out,
               fc=None, fixtures=None, hold_names=(), time_limit=None,
               max_hit_per_gw=None):
    print("\n## SQUAD ANALYSIS ##")
    # ONE forecast basis: the squad analysis consumes the FRESH forecast's
    # next-GW column (not the single-GW serve), so transfer plan, chip timing
    # and squad analysis all read the same snapshot.
    fc_df, fc_path = fc
    squad_preds = pd.DataFrame({
        "element_id": fc_df["element_id"],
        "name": fc_df["name"],
        "position": fc_df["position"],
        "team": fc_df["team"],
        "price_m": fc_df["value"] / 10.0,
        "predicted_points": fc_df[f"gw{next_gw}"],
    })
    sqa = analyze_squad(team_id, current_gw, bootstrap,
                        os.path.join(_project_root(), "data", "processed"),
                        squad_override=squad_override, preds_df=squad_preds)
    rating = sqa["rating"]
    xi_pts = sqa["starting_total"]
    xi_base = sqa["base_starting_total"]
    budget = sqa["value_total"] + sqa["bank"]
    own_by_id = _ownership_by_id(bootstrap)
    xi_rows, bench_rows = _squad_markup(sqa, own_by_id, bootstrap, fixtures,
                                        next_gw)
    squad_eids = set(sqa["squad"]["element_id"].astype(int))

    print("\n## TRANSFER PLAN (MILP, horizon {}) ##".format(horizon))
    # Manager-locked players (--hold): block the sell in every GW. Resolve by
    # web_name so a decision survives price/format churn; unknown names are
    # reported rather than silently ignored.
    hold_ids = []
    if hold_names:
        by_name = {el["web_name"].lower(): el["id"] for el in bootstrap["elements"]}
        for n in hold_names:
            eid = by_name.get(n.lower())
            if eid is None:
                print(f"  ⚠️  --hold '{n}' tidak ketemu di bootstrap — diabaikan.")
            else:
                hold_ids.append(eid)
        if hold_ids:
            print(f"  🔒 Ditahan (tidak dijual): "
                  + ", ".join(f"{n} (id {i})" for n, i in zip(hold_names, hold_ids)))
    # Only forward when set, so each callee keeps its own default (120; the
    # big-horizon path raises it to 300 via max()).
    solver_kw = {"time_limit": time_limit} if time_limit else {}
    # No manager-imposed cap by default: the MILP decides how many hits the
    # horizon actually pays for (objective already charges -4 per hit).
    print("  Hit policy: "
          + ("BEBAS — solver memutuskan berapa hit yang layak dibayar."
             if max_hit_per_gw is None else
             f"dibatasi manual max {max_hit_per_gw} extra transfer/GW."))
    pl = run_plan(team_id, ft, horizon, max_hit_per_gw, next_gw, squad_override,
                  forecast_override=fc, no_sell_ids=hold_ids, **solver_kw)
    rec_lines = []

    post_transfer = None

    if pl["status"] not in ("Optimal", "Feasible"):
        rec_lines.append(f"Solver: {pl['status']} — batas waktu habis tanpa "
                         f"solusi layak (horizon {horizon} terlalu besar untuk "
                         f"time limit {pl['time_limit_used']}s).")
        rec_lines.append("Saran: pakai horizon lebih pendek (4-6), atau naikkan "
                         "--time-limit untuk horizon besar.")

        # Standalone fallback: MILP ga punya solusi -> lineup optimal tetap
        # dihitung ulang DARI SQUAD SAAT INI (tanpa transfer), jadi laporan
        # selalu punya STARTING XI + BENCH + captain + VC.
        from lineup_optimizer import optimize_lineup_for_gw
        gw_col = f"gw{next_gw}"
        pos_by_id = dict(zip(pl["squad"]["element_id"], pl["squad"]["pos_num"]))
        nm_by_id = dict(zip(pl["squad"]["element_id"], pl["squad"]["name"]))
        pr_by_id = dict(zip(pl["squad"]["element_id"], pl["squad"]["price_m"]))
        lopt = optimize_lineup_for_gw(pl["squad_ids"], pl["fc_map"], gw_col,
                                      squad_pos_by_id=pos_by_id,
                                      squad_name_by_id=nm_by_id,
                                      squad_price_by_id=pr_by_id)
        if lopt.get("formation"):
            post_transfer = {
                "formation": lopt.get("formation"),
                "gw": f"gw{next_gw}",
                "captain": lopt.get("captain"),
                "vice_captain": lopt.get("vice_captain"),
            }
            xi_rows, bench_rows = _lineup_rows(lopt, next_gw, own_by_id, bootstrap, fixtures)
            rec_lines.append(
                f"LINEUP FALLBACK GW{_fmt_gw(next_gw)} ({lopt['formation']}): "
                f"XI {lopt['base_total']:.2f} → captain x2 "
                f"{lopt['capt_total']:.2f}. Captain: {lopt['captain']} "
                f"({lopt['captain_pts']:.2f}); VC: {lopt['vice_captain']} "
                f"({lopt['vice_captain_pts']:.2f}).")
            rec_lines.append(lopt["reason"])
        rec_lines.append("⚠️ Lineup di bawah dihitung ulang dari squad SAAT INI "
                         "(tanpa transfer) karena transfer plan GAGAL solve — "
                         "BUKAN hasil setelah transfer.")
    else:
        r0 = pl["results"][0]
        post_transfer = {
            "formation": r0.get("formation"),
            "gw": r0.get("gw"),
            "captain": r0.get("captain"),
            "vice_captain": r0.get("vice_captain"),
        }
        xi_rows, bench_rows = _lineup_rows(r0, next_gw, own_by_id, bootstrap, fixtures)

        gw_map = {r["gw"]: r for r in pl["results"]}
        # Differential layer: per-GW captain ownership note + 1-2 'setara'
        # alternatif yg kurang dimiliki utk tiap transfer-in. PURE INFO.
        for r in pl["results"]:
            ins = ", ".join(n for _, n in r["transfers_in"])
            outs = ", ".join(n for _, n in r["transfers_out"])
            if ins or outs:
                ft_txt = f"{r['ft_available']:.0f}"
                hit_txt = f"-{r['hit_cost']:.0f}" if r["hit_cost"] else "0"
                rec_lines.append(f"GW{_fmt_gw(r['gw'])}  OUT: {outs or '-'}  IN: {ins or '-'}"
                                 f"  (captain {r['captain']})  "
                                 f"[{r['n_transfers']:.0f} tr / FT {ft_txt} / hit {hit_txt}]")
            cap_id = r.get("captain_id")
            cap_pct = own_by_id.get(cap_id)
            if cap_pct is not None:
                cap_tier = _ownership_tier(cap_pct)
                rec_lines.append(f"  • Captain GW{_fmt_gw(r['gw'])}: "
                                 f"{r['captain']} — {cap_tier} "
                                 f"({cap_pct:.1f}% manager lain pegang dia)")
            for tx_in, nm in (r.get("transfers_in") or []):
                alts = _differential_alts(tx_in, fc_df, own_by_id, next_gw,
                                          squad_eids)
                if not alts:
                    continue
                alt_s = "; ".join(
                    f"{a['name']} ({a['team']}, {a['price_m']:.1f}m "
                    f"{a['predicted_points']:.2f}pts, {a['ownership_tier']} "
                    f"{a['ownership_pct']:.1f}%)" for a in alts)
                rec_lines.append(f"  ⚡ Alternatif differential utk IN {nm}: "
                                 f"{alt_s}")
        total = sum(r["xi_capt"] for r in pl["results"])
        chip_pts = sum(r.get("chip_pts", 0.0) for r in pl["results"])
        base = sum(pl["baseline_capt"].values())
        hit_total = sum(r["hit_cost"] for r in pl["results"])
        gross = total + chip_pts - base
        net = gross - hit_total
        rec_lines.append(f"Plan total XI (x2): {total:.2f} vs baseline {base:.2f} "
                         f"(gross {gross:+.2f}; hits -{hit_total:.0f} "
                         f"-> net {net:+.2f} pts, {pl['status']})")
        if chip_pts:
            played = ", ".join(f"GW{r['gw']} {r['chip']} +{r.get('chip_pts', 0):.1f}"
                               for r in pl["results"] if r.get("chip"))
            rec_lines.append(f"Chip di-ko-optimasi: +{chip_pts:.2f} pts ({played}).")
        rec_lines.append("Budget memakai harga jual per pemain yang AKURAT "
                         "(FPL membayar setengah kenaikan harga sejak dibeli). "
                         "Sisanya hanya selisih karena pergerakan harga antara "
                         "laporan dibuat dan eksekusi transfer di app.")
        if pl["status"] == "Feasible":
            rec_lines.append(f"STATUS SOLVER: FEASIBLE — belum terbukti optimal "
                             f"global (gap terbuka, {pl['solve_time']:.0f}s / "
                             f"limit {pl['time_limit_used']}s).")
            if pl.get("pool_top_n") == 25:
                rec_lines.append(f"(AUTO mitigasi horizon>=10: pool dipersempit "
                                 f"ke top-25 per posisi.)")
            # The solution HAS a per-GW XI; the dashboard XI below is from the
            # CURRENT squad (pre-transfer). State that explicitly.
            rec_lines.append("ℹ️ Lineup di bawah adalah squad SAAT INI (sebelum "
                             "transfer); hasil XI setelan transfer ada di baris "
                             "TRANSFER PLAN di atas. Jalankan ulang laporan "
                             "setelah eksekusi transfer untuk lineup hasilnya.")
        elif pl["status"] == "Optimal":
            rec_lines.append("STATUS SOLVER: OPTIMAL — terbukti optimal global.")

    print("\n## CHIP TIMING ##")
    chip = run_chip_planner(team_id, ft, horizon,
                            max_hit_per_gw, next_gw, squad_override, print_out=True,
                            forecast_override=fc, no_sell_ids=hold_ids,
                            **solver_kw)

    chip_timing = []
    if chip:
        ev = chip.get("evals", {})
        avail = set(chip.get("avail") or ())
        # BURNED CHIPS MUST NOT APPEAR. print_summary already gates on `avail`,
        # but this list read the evals unconditionally and so re-offered the
        # spent TC/FH in the summary and the dashboard.
        spec = [("Bench Boost", "bench_boost", ev.get("bench_best"), "bench_pts"),
                ("Triple Captain", "triple_captain", ev.get("tc_best"), "captain_pts"),
                ("Free Hit", "free_hit", ev.get("fh_best"), "gain"),
                ("Wildcard", "wildcard", ev.get("wc_best"), "gain")]
        for n, key, b, metric in spec:
            if key not in avail or b is None or pd.isna(b.get(metric)):
                chip_timing.append((n, None, None))
                continue
            chip_timing.append((n, b["gw"], b[metric]))

    chip_notes = ["Chip timing = each evaluated independently (max 1 active/GW).",
                      "Re-run after the deadline passes if lineups change."]
    if chip and chip.get("plan_status") == "Feasible":
        chip_notes.insert(0, "⚠️ Chip timing dihitung dari TRANSFER PLAN FEASIBLE "
                             "(belum terbukti optimal global — gap terbuka). "
                             "Angka chip berbasis solusi terbaik yang ditemukan "
                             "solver, bukan jaminan optimal.")

    return {
        "type": "tidak",
        "summary": {
            "squad_rating": rating, "squad_xi_pts": xi_pts, "squad_xi_base": xi_base,
            "budget": budget, "recommendation": rec_lines, "chip_timing": chip_timing,
            "chip_callout": _chip_callout(chip, next_gw),
            "notes": chip_notes,
        },
        "post_transfer": post_transfer,
        "squad": {"xi": xi_rows, "bench": bench_rows, "value": budget},
        "plan": pl, "chip": chip,
        "next_gw": next_gw, "current_gw": current_gw, "team_id": team_id,
    }
def branch_ft(label):
    raise RuntimeError("branch_ft removed — use ft parameter instead.")


# ---------------------------------------------------------------------------
# HTML dashboard
# ---------------------------------------------------------------------------

def _esc(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    s = str(v).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return s.replace('"', "&quot;").replace("'", "&#39;")


def _table_html(fields, rows, max_rows=None):
    """fields: list of (key, header). rows: list of dicts."""
    head = "".join(f"<th>{h}</th>" for _, h in fields)
    body = []
    for r in rows[:max_rows] if max_rows else rows:
        td = "".join(f"<td>{_esc(r.get(k)) if r.get(k) is not None else '-'}</td>"
                     for k, _ in fields)
        body.append(f"<tr>{td}</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def _slot(name, title, html):
    return f"<section class='card'><h2>{title}</h2>{html}</section>"


def generate_weekly_dashboard(branch, out, processed_dir):
    gw = branch["next_gw"]
    sm = branch["summary"]
    type_ = branch["type"]
    team_id = branch.get("team_id")

    # ---- Squad: metric strip + pitch visual + bench ----
    squad_html = ""
    if branch.get("squad") and branch["squad"].get("xi"):
        sq = branch["squad"]
        pitch_rows = []
        for r in sq["xi"]:
            flag = r.get("flag") or ""
            pitch_rows.append({
                "name": r.get("name", ""), "pos": _pnum(r.get("pos")),
                "pts": r.get("pred"),
                "opponent": r.get("opponent"),
                "cap": "VC" not in flag and "C" in flag,
                "vc": "VC" in flag,
                "ownership_pct": r.get("ownership_pct"),
                "ownership_tier": r.get("ownership_tier")})
        bench_html = ""
        if sq.get("bench"):
            cards = []
            for i, r in enumerate(sq["bench"]):
                lbl = POS_SHORT.get(_pnum(r.get("pos")), "?")
                sub_label = "Sub GK" if (i == 0 and lbl == "GK") else f"Sub {i}"
                pts_txt = "-" if r.get("pred") is None else f'{r["pred"]:.2f}'
                tier = r.get("ownership_tier")
                tier_txt = f'<span class="pill tier">{_esc(tier)}</span>' if tier else ""
                cards.append(f'<div class="bcard"><strong>{sub_label}</strong><span class="pill {lbl}">{lbl}</span>'
                             f'<b>{_esc(r.get("name", ""))}</b>'
                             f'<span class="pts">{pts_txt}</span>{tier_txt}</div>')
            bench_html = ('<h3 class="bench-head">Bench</h3>'
                          '<div class="pbench">' + "".join(cards) + "</div>")
        metric = ""
        if sm.get("squad_rating") is not None or sm.get("budget") is not None:
            stats = []
            if sm.get("squad_rating") is not None:
                stats.append(f'<div class="stat">Rating <b>{sm["squad_rating"]}/100</b></div>')
            if sm.get("squad_xi_pts") is not None:
                stats.append(f'<div class="stat">XI pts (captain ×2) '
                             f'<b>{sm["squad_xi_pts"]:.2f}</b></div>')
            if sm.get("budget") is not None:
                stats.append(f'<div class="stat">Squad value <b>{sm["budget"]:.1f}m</b></div>')
            metric = '<div class="metric">' + "".join(stats) + "</div>"
        squad_html = _slot("squad", "Ringkasan Squad",
                           metric + '<div class="pitch-wrap">' + svg_pitch(pitch_rows)
                           + "</div>" + bench_html)
    elif sm.get("squad_xi_pts") is not None or sm.get("budget") is not None:
        stats = []
        if sm.get("squad_xi_pts") is not None:
            stats.append(f'<div class="stat">Optimized XI pts (captain ×2) '
                         f'<b>{sm["squad_xi_pts"]:.2f}</b></div>')
        if sm.get("budget") is not None:
            stats.append(f'<div class="stat">Squad value <b>{sm["budget"]:.1f}m</b></div>')
        squad_html = _slot("squad", "Ringkasan Squad",
                           '<div class="metric">' + "".join(stats) + "</div>")

    # ---- Top picks per position: responsive grid of cards ----
    by_pos = _top_by_pos(out, 10)
    top_cards = []
    for pos in [1, 2, 3, 4]:
        rows = [{"rank": i + 1, **r} for i, r in enumerate(by_pos.get(pos, []))]
        top_cards.append(_slot(f"pos{pos}", f"Top 10 {POS_FULL[pos]}",
                               _table_html([("rank", "#"), ("name", "Player"),
                                            ("team", "Team"), ("pred", "Pred pts")], rows)))
    top_html = '<div class="grid">' + "".join(top_cards) + "</div>"

    # ---- Recommendation: list + SVG before/after bar chart per GW ----
    rec_html = "<ul>" + "".join(f"<li>{_esc(l)}</li>" for l in sm["recommendation"]) + "</ul>"
    plan = branch.get("plan")
    if plan and plan.get("results") and plan.get("baseline_capt"):
        base_map = plan["baseline_capt"]
        bar_rows = [{"gw": f"GW{_fmt_gw(r['gw'])}",
                     "before": float(base_map.get(r["gw"], 0) or 0),
                     "after": float(r["xi_capt"])}
                    for r in plan["results"]]
        rec_html += ('<div class="legend">'
                     '<span><i style="background:var(--bar-before)"></i>XI sebelum</span>'
                     '<span><i style="background:var(--bar-after)"></i>XI sesudah (plan)</span>'
                     "</div>" + svg_plan_bars(bar_rows))
    if type_ == "tidak":
        plan_gws = [r["gw"] for r in plan["results"]] if (plan and plan.get("results")) else [gw]
        first_g, last_g = _fmt_gw(min(plan_gws, key=lambda g: _fmt_gw(g))), \
                          _fmt_gw(max(plan_gws, key=lambda g: _fmt_gw(g)))
        rec_title = f"Rekomendasi Transfer (plan {first_g}..{last_g})"
    else:
        rec_title = f"Rekomendasi — {type_.upper()} GW{gw}"
    rec_slot = _slot("recommendation", rec_title, rec_html)

    # ---- Chip timing: SVG gain bar chart (sorted) + summary table ----
    chip_html = ""
    if sm["chip_timing"]:
        chips = []
        rows = []
        for c, g, gain in sm["chip_timing"]:
            gain_f = gain if isinstance(gain, (int, float, np.floating)) else None
            gw_s = f"GW{_fmt_gw(g)}" if g is not None else "-"
            gain_s = f"{gain_f:.2f}" if gain_f is not None else "-"
            chips.append({"name": c, "gw": gw_s if g is not None else None, "gain": gain_f})
            rows.append({"chip": c, "best_gw": gw_s, "gain": gain_s})
        display = (sorted([ch for ch in chips if ch["gain"] is not None],
                          key=lambda ch: ch["gain"], reverse=True)
                   + [ch for ch in chips if ch["gain"] is None])
        chip_html = _slot(
            "chip", "Chip Timing (best GW / est gain)",
            '<div class="legend"><span><i style="background:var(--accent)"></i>'
            'est gain (pts)</span></div>' + svg_chip_bars(display)
            + _table_html([("chip", "Chip"), ("best_gw", "Best GW"),
                           ("gain", "Est gain pts")], rows))

    # ---- Notes & limitations ----
    notes_html = "<ul>" + "".join(f"<li>{_esc(l)}</li>" for l in sm["notes"]) + "</ul>"
    notes_html += ("<p>Detail lengkap opdatering & metode — baca "
                   "<code>README.md</code>.</p>")
    notes_slot = _slot("notes", "Catatan & Limitation", notes_html)

    # ---- Auto chip callout (top of page, recommendation only) ----
    callout_html = ""
    cc = sm.get("chip_callout")
    if cc and cc.get("text"):
        kind = "recommend" if cc.get("type") == "recommend" else "next"
        sub = cc.get("disclaimer") or ""
        callout_html = (f'<section class="card chip-callout {kind}">'
                        f'{_esc(cc["text"])}'
                        + (f'<span class="sub">{_esc(sub)}</span>' if sub else "")
                        + '</section>')

    body = (callout_html
            + f"<header><h1>FPL Weekly Report — Gameweek {gw}</h1>"
            f"<div class='sub'>Team {team_id} &middot; chip: <b>{type_}</b> &middot; "
            "Generated offline from local model</div></header>")

    head = ("<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1'>"
            "<title>FPL Weekly Report </title><style>" + DASHBOARD_CSS
            + "</style></head><body>")
    html = (head + body
            + squad_html + "<div id='positions'>" + top_html + "</div>"
            + rec_slot + chip_html + notes_slot
            + "</body></html>")
    html = html.replace("<title>FPL Weekly Report </title>",
                        f"<title>FPL Weekly Report GW{gw}</title>")

    path = os.path.join(processed_dir, f"weekly_report_gw{gw}.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"\nWeekly HTML dashboard: {path}")
    return path


def copy_report_to_storage(path):
    """Route the weekly report into the 'weekly report' storage folder."""
    return copy_to_storage(path) is not None


# ---------------------------------------------------------------------------
# JSON export — dump MURNI dari hasil TER-SOLVE di memori (NO re-solve,
# NO API, NO solver spawn). Setiap run weekly SELALU menulis artefak
# data/processed/fpl_export_gw{N}.json (indent 2) berisi SEMUA informasi
# relevan utk analisis manual di luar sistem.
# ---------------------------------------------------------------------------

POS_PILL_EXP = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}


def write_export_json(branch, out, fc_df, fixtures_raw, bootstrap,
                      next_gw, horizon, team_id, ft, processed_dir,
                      api_free_transfers=None, ft_source=None):
    """Tulis data/processed/fpl_export_gw{next_gw}.json (indent=2).

    SEMUA data dibaca dari objek yang SUDAH ada di memori hasil solve
    (branch/squad/plan/summary + fc_df multi-GW + fixtures_raw + bootstrap).
    TIDAK menjalankan solver/perkiraan lagi. Dijamin deterministik & cepat.
    """
    import json as _json

    def _team_short(tid):
        for t in bootstrap.get("teams") or []:
            if t.get("id") == tid:
                return t.get("short_name") or t.get("name") or f"t{tid}"
        return f"t{tid}"

    def _posname(v):
        return POS_PILL_EXP.get(_pnum(v), str(v))  # module _pnum: int or "GKP"/"GK"

    # ---- squad 15 pemain: harga beli (value) + pred per-GW utk horizon ----
    # XI + bench rows sdh SOLVED (branch["squad"]); harga + team dari FC_DF
    # lookup; name/position/value semuanya dijamin ada di bootstrap.
    name_by_id = dict(zip(fc_df["element_id"], fc_df["name"]))
    team_by_id = {e["id"]: e["team"] for e in bootstrap.get("elements") or []}
    team_name_by_id = {t["id"]: t["name"] for t in bootstrap.get("teams") or []}
    pos_by_id = {e["id"]: e["element_type"] for e in bootstrap.get("elements") or []}
    price_by_id = {e["id"]: e["now_cost"] for e in bootstrap.get("elements") or []}
    own_by_id = _ownership_by_id(bootstrap)
    gw_cols = [f"gw{g}" for g in range(next_gw, next_gw + horizon)]
    gw_cols = [c for c in gw_cols if c in fc_df.columns]

    def _player(eid):
        opct = own_by_id.get(int(eid), 0.0)
        return {
            "element_id": int(eid),
            "name": name_by_id.get(eid, "?"),
            "team": _team_short(team_by_id.get(eid)),
            "position": _posname(pos_by_id.get(eid)),
            # now_cost is in TENTHS of a million (61 -> £6.1m), same scale as
            # the `value` column used everywhere else. Dividing by 100 made
            # every exported price 10x too small (£0.6m for a £6.1m Raya),
            # which the HTML dashboard renders verbatim.
            "price_m": (price_by_id.get(eid) or 0) / 10.0,
            "ownership_pct": round(opct, 1),
            "ownership_tier": _ownership_tier(opct),
            "predicted_points_per_gw": {
                c: (float(fc_df[fc_df["element_id"] == eid][c].iloc[0])
                    if (fc_df[fc_df["element_id"] == eid]).shape[0] else None)
                for c in gw_cols},
        }

    # ---- squad SOLVED: XI/bench = 11 starter + 4 bench dari the SOLVED
    #     squad_ids resmi (chip solver: squad_ids = list(squad['element_id']),
    #     11 pertama = XI by lineup order, 4 sisanya = bench).  Detail player
    #     diambil dari fc_df multi-GW solved rows (element_id/name/team/pos/
    #     price + per-GW pred).  DETERMINISTIK: selalu 15 row dari objek
    #     solved, TIDAK bergantung pd struktur dict "xi"/"bench" yg kosong.
    # Per-player sell prices, so the transfer table can show what a move
    # actually costs and the squad table can match the Akun panel's basis.
    # Sell and buy are different numbers for the same player (FPL refunds only
    # half of a rise), so both must be exported.
    # The DataFrame lives on branch["plan"]["squad"]; branch["squad"] is the
    # {"xi": ..., "bench": ...} markup dict and carries no prices.
    _sell_by_id = {}
    _squad_for_prices = (branch.get("plan") or {}).get("squad")
    if isinstance(_squad_for_prices, pd.DataFrame) and "sell_price_m" in _squad_for_prices:
        _sell_by_id = dict(zip(_squad_for_prices["element_id"],
                               _squad_for_prices["sell_price_m"]))
    _now_m_by_id = {int(k): v / 10.0 for k, v in price_by_id.items()}

    def _sell_m(eid):
        v = _sell_by_id.get(eid)
        try:
            return round(float(v), 1)
        except (TypeError, ValueError):
            return round(_now_m_by_id.get(int(eid), 0.0), 1)

    squad_rows = []
    _solved_ids = (branch.get("squad_ids")
                   or branch.get("squad", {}).get("squad_ids")) or []
    if not _solved_ids and isinstance(branch.get("squad"), dict):
        _nm2eid = dict(zip(fc_df["name"], fc_df["element_id"]))
        _nm_ids = [r.get("name") for r in
                   (branch["squad"].get("xi") or [])
                   + (branch["squad"].get("bench") or [])
                   if r.get("name") not in (None, "")]
        _solved_ids = [_nm2eid[n] for n in _nm_ids if n in _nm2eid]
    for i, eid in enumerate(_solved_ids or []):
        if eid in (None, ""):
            continue
        row = _player(int(eid))
        row["sell_price_m"] = _sell_m(int(eid))
        row["squad_role"] = "starter" if i < 11 else "bench"
        row["captain"] = False
        row["vice_captain"] = False
        squad_rows.append(row)
    if not squad_rows:
        for src, role in (("xi", "starter"), ("bench", "bench")):
            for r in (branch.get("squad") or {}).get(src) or []:
                eid = r.get("element_id")
                if eid in (None, ""):
                    continue
                row = _player(eid)
                row["sell_price_m"] = _sell_m(int(eid))
                row["squad_role"] = role
                row["captain"] = "C" in (r.get("flag") or "")
                row["vice_captain"] = "VC" in (r.get("flag") or "")
                squad_rows.append(row)

    # ---- transfer plan SOLVED (per GW: out/in + hit + captain) ----
    # Differential layer: tiap transfer-in diberi 1-2 'alternatif setara' yg
    # kurang dimiliki (info tambahan utk rank, PURE INFO — bukan optimasi).
    _squad_eids_export = set(int(x) for x in _solved_ids if x not in (None, ""))
    if not _squad_eids_export and squad_rows:
        _squad_eids_export = {int(r["element_id"]) for r in squad_rows}
    plan_rows = []
    for r in ((branch.get("plan") or {}).get("results") or []):
        cap_id = r.get("captain_id")
        cap_pct = own_by_id.get(cap_id)
        diffs = []
        for tid, _ in (r.get("transfers_in") or []):
            alts = _differential_alts(tid, fc_df, own_by_id, next_gw,
                                      _squad_eids_export)
            for a in alts:
                diffs.append({"for_player": a["name"],
                              "element_id": a["element_id"],
                              "name": a["name"], "team": a["team"],
                              "position": a["position"], "price_m": a["price_m"],
                              "predicted_points": a["predicted_points"],
                              "ownership_pct": round(a["ownership_pct"], 1),
                              "ownership_tier": a["ownership_tier"]})
        plan_rows.append({
            "gw": r.get("gw"),
            "transfers_out": [n for _, n in (r.get("transfers_out") or [])],
            "transfers_in": [n for _, n in (r.get("transfers_in") or [])],
            # What you bank for each sale / pay for each buy.
            "out_prices_m": [_sell_m(eid)
                             for eid, _ in (r.get("transfers_out") or [])],
            "in_prices_m": [round(_now_m_by_id.get(int(eid), 0.0), 1)
                            for eid, _ in (r.get("transfers_in") or [])],
            "hit_cost": r.get("hit_cost"),
            "n_transfers": r.get("n_transfers"),
            # ft_used counts transfers made; ft_available is what was left.
            # Writing ft_available here made a field named "used" hold
            # "available" — invisible only because nothing rendered it.
            "ft_used": r.get("n_transfers"),
            "ft_available": r.get("ft_available"),
            "captain": r.get("captain"),
            "captain_ownership_pct": (round(cap_pct, 1)
                                      if cap_pct is not None else None),
            "captain_ownership_tier": _ownership_tier(cap_pct),
            "differential_alternatives": diffs})

    # ---- chip timing SOLVED (BB/TC/FH/WC: best GW + est gain) ----
    chip_rows = [{"chip": c, "best_gw": g, "est_gain": float(v) if v else None}
                 for c, g, v in (branch.get("summary") or {}).get("chip_timing")
                 or []]

    # ---- fixtures 3-4 GW utk tiap pemain squad: lawan, home/away, diff ----
    def _fixtures_for(eid, tid):
        if tid is None:
            return []
        out_fx = []
        for f in fixtures_raw:
            ev = f.get("event")
            if ev is None or not (next_gw <= ev < next_gw + horizon):
                continue
            if f.get("team_h") == tid:
                opp, home = f.get("team_a"), True
                diff = f.get("team_h_difficulty")
            elif f.get("team_a") == tid:
                opp, home = f.get("team_h"), False
                diff = f.get("team_a_difficulty")
            else:
                continue
            out_fx.append({"gw": ev, "opponent": _team_short(opp),
                           "home_away": "home" if home else "away",
                           "fixture_difficulty": diff})
        return out_fx

    squad_fixtures = []
    for row in squad_rows:
        eid = row["element_id"]
        squad_fixtures.append({
            "name": row["name"],
            "fixtures": _fixtures_for(eid, team_by_id.get(eid))})

    # ---- all_players: SELURUH pool FPL (600+) dari objek yg SUDAH di memori
    #     (fc_df multi-GW solved = seluruh pemain + per-GW pred; bootstrap =
    #     status/web_name/team full/pos/price).  SAMA basis forecast dgn
    #     squad (fc_df gw-cols PERSIS yg dipakai solver by lineup order).
    #     DETERMINISTIK & DETERMINIS: TIDAK fetch/solve ulang — reuse pool
    #     yg sdh di-load.  owned = element_id ada di squad SOLVED user.
    elem_rows = []
    _sq_eids = set(int(x) for x in
                   (branch.get("squad_ids")
                    or branch.get("squad", {}).get("squad_ids") or [])
                   if x not in (None, ""))
    _teams_by_id = {t["id"]: t for t in (bootstrap.get("teams") or [])}
    # bootstrap elements: id→(web_name, status, element_type, team, now_cost)
    _bels = (bootstrap.get("elements") or [])
    _bel_by_id = {e["id"]: e for e in _bels if e.get("id") is not None}
    _et_by_id = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
    _gw_pool = [f"gw{g}" for g in range(next_gw, next_gw + horizon)
                if f"gw{g}" in fc_df.columns]
    def _status_tag(st):
        return {"a": "fit", "i": "injured", "d": "doubtful",
                "u": "unavailable"}.get((st or "a")[:1], "fit")
    _nm_pool = set(fc_df["name"].dropna())
    for ri, row in fc_df.iterrows():
        eid = row.get("element_id")
        if eid in (None, ""):
            continue
        eid = int(eid)
        bel = _bel_by_id.get(eid) or {}
        tid = int(row.get("team_id") if pd.notna(row.get("team_id"))
                  else bel.get("team") or 0)
        team = _teams_by_id.get(tid) or {}
        preds = [float(row[g]) for g in _gw_pool
                 if row.get(g) is not None and pd.notna(row.get(g))]
        pos_id = int(bel.get("element_type")
                     if pd.notna(bel.get("element_type"))
                     else row.get("pos_num") or 0)
        rowdoc = {
            "id": eid,
            "name": (str(row.get("name")) if pd.notna(row.get("name"))
                     else bel.get("web_name") or ""),
            "team": team.get("name") or str(row.get("team_name") or ""),
            "team_short": team.get("short_name")
                          or str(row.get("team_short") or ""),
            "position": _et_by_id.get(int(pos_id), ""),
            "price_m": float(bel.get("now_cost", 0)) / 10.0,
            "status": _status_tag(bel.get("status")),
            "selected_by_pct": float(bel.get("selected_by_percent") or 0),
            "ownership_pct": float(bel.get("selected_by_percent") or 0),
            "ownership_tier": _ownership_tier(bel.get("selected_by_percent") or 0),
            "owned": eid in _sq_eids,
            "predicted_points_per_gw": {
                f"gw{g}": (float(row[g]) if pd.notna(row.get(g)) else None)
                for g in range(next_gw, next_gw + horizon)
                if f"gw{g}" in fc_df.columns},
        }
        elem_rows.append(rowdoc)
    elem_rows.sort(key=lambda r: (r["predicted_points_per_gw"].get(
        f"gw{next_gw}", 0) or 0), reverse=True)

    # ---- komposisi dokumen export terakhir (semua dari memori solved) ----
    # squad_value_m / bank_m feed the dashboard's Akun panel. They come from
    # the solved plan (sell-price basis), NOT from the entry API: the API's
    # last_deadline_value is frozen at the last deadline, so a transfer made
    # after it leaves that figure stale (GW8 showed 101.7 vs the real 100.7)
    # and the Akun and Rencana panels would show two different budgets.
    _plan = branch.get("plan") or {}
    _plan_budget = _plan.get("budget")
    _plan_bank = (_plan.get("meta") or {}).get("bank")
    _budget_meta = {}
    if _plan_budget is not None and _plan_bank is not None:
        _budget_meta = {"squad_value_m": round(float(_plan_budget)
                                               - float(_plan_bank), 1),
                        "bank_m": round(float(_plan_bank), 1)}

    export_doc = {
        "meta": {
            "next_gw": next_gw,
            "horizon": horizon,
            "team_id": team_id,
            "free_transfers": ft,
            # Provenance: `free_transfers` above is whatever drove the plan
            # (a CLI flag or a prompt), and it changes the recommendation —
            # FT=1 sells Saka, FT=0 does not. Recording the API's own count
            # lets the dashboard flag a disagreement instead of presenting a
            # hand-typed number as fact.
            "ft_source": ft_source,
            **({"api_free_transfers": int(api_free_transfers)}
               if api_free_transfers is not None else {}),
            **_budget_meta,
        },
        "squad": squad_rows,
        "squad_fixtures": squad_fixtures,
        "transfer_plan": plan_rows,
        "chip_timing": chip_rows,
        "all_players": elem_rows,
    }

    path = os.path.join(processed_dir, f"fpl_export_gw{next_gw}.json")
    with open(path, "w", encoding="utf-8") as fh:
        _json.dump(export_doc, fh, indent=2, ensure_ascii=False)
    print(f"\nFPL export JSON: {path}")
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _build_dashboard_hook(export_path, team_id=None, league_id=None):
    """Generate data/processed/dashboard_gwN.html from the export just written.

    Imported lazily so an offline run that passes --no-dashboard never pays
    for loading the module (or its vendored Chart.js read).
    """
    import html_dashboard
    return html_dashboard.build_dashboard(export_path, team_id=team_id,
                                          league_id=league_id)


def maybe_build_dashboard(export_path, no_dashboard=False, team_id=None,
                          league_id=None, build=None):
    """Non-fatal: the transfer plan is already printed and exported, so a
    dashboard failure must never abort the report. Returns the path or None."""
    if no_dashboard:
        return None
    build = build or _build_dashboard_hook
    try:
        return build(export_path, team_id=team_id, league_id=league_id)
    except Exception as e:  # noqa: BLE001 — advisory output only
        print(f"⚠️  Dashboard HTML dilewati ({e}) — non-fatal. "
              "Pakai --no-dashboard untuk melewati secara eksplisit.")
        return None


def main():
    parser = argparse.ArgumentParser(description="One-command weekly FPL report.")
    parser.add_argument("--team-id", type=int, default=8089312)
    parser.add_argument("--squad-override", default=None, metavar="PATH",
                        help="Use a manual squad JSON instead of the FPL API.")
    parser.add_argument("--horizon", type=int, default=4,
                        help="Gameweeks ahead used by transfer/chip/freehit (default 4).")
    parser.add_argument("--target-gw", "--gw", dest="gw", type=int, default=None,
                        metavar="N",
                        help="Force next_gw instead of auto-detecting from the "
                             "API (useful for re-reporting a locked GW, e.g. "
                             "--gw 4 replays the GW4 dashboard with "
                             "forecast_gw4_to_gw19).")
    parser.add_argument("--free-transfers", type=int, default=None, metavar="N",
                        help="Number of free transfers available (non-interactive). "
                             "If not provided, will prompt interactively.")
    parser.add_argument("--league-id", type=int, default=1348874,
                        help="Mini-league id for the rival tracker "
                             "(default 1348874 = Geromball Fantasy League).")
    parser.add_argument("--rivals-top-n", type=int, default=100,
                        help="How many top-of-table managers to sample for EO "
                             "(default 100; ~0.7s per manager).")
    parser.add_argument("--rival-pages", type=int, default=40,
                        help="Standings pages to crawl to find our own rank "
                             "(50 managers/page).")
    parser.add_argument("--no-dashboard", action="store_true",
                        help="Skip the offline HTML dashboard (terminal only). "
                             "Default: dashboard ON.")
    parser.add_argument("--no-rivals", action="store_true",
                        help="Skip the rival tracker section entirely.")
    parser.add_argument("--hold", action="append", default=[], metavar="NAME",
                        help="web_name of a player the solver must NOT sell in "
                             "any GW (repeatable). Use for manager decisions "
                             "that override the model, e.g. --hold Wissa.")
    parser.add_argument("--max-hit-per-gw", type=int, default=None, metavar="N",
                        help="Cap EXTRA transfers per GW beyond free transfers "
                             "(1 = at most one -4 hit per GW). Omit for the "
                             "default: NO cap, the solver takes a hit whenever "
                             "the horizon pays for it.")
    parser.add_argument("--time-limit", type=int, default=None, metavar="SEC",
                        help="MILP time limit per solve in seconds. Omit to use "
                             "the defaults (120; 300 for horizons >= 10). Raise "
                             "it when the plan comes back Feasible instead of "
                             "Optimal, e.g. --time-limit 600.")
    args = parser.parse_args()

    print("=== WEEKLY REPORT (one-command FPL pipeline) ===\n")

    # 0. Automatically fetch latest press conference news and update overrides
    print("Running automated press conference parser...")
    try:
        news_text = fetch_fpl_news()
        if news_text.strip():
            parsed = parse_text_with_llm(news_text)
            update_overrides(parsed)
        else:
            print("  No news found from FPL API.")
    except Exception as e:
        print(f"  Warning: Automated press conference parsing failed ({e}). Proceeding with existing overrides.")
    print()

    # 1. Pull live data
    bootstrap = load_bootstrap()
    next_gw = args.gw if args.gw else detect_next_gw(bootstrap)
    if next_gw is None:
        print("ERROR: could not detect next gameweek from API.")
        sys.exit(1)
    current_gw = max(next_gw - 1, 1)
    print(f"Detected next_gw: GW{next_gw}  (current/locked: GW{current_gw})")

    # 1b. Accumulate Opta tactical history. The Analyst's feed is
    #     season-to-date only and carries no past seasons, so a snapshot taken
    #     here (before the GW is played) is the ONLY way future retrains can
    #     see what this GW's tactical state was. Best-effort: a third-party
    #     outage must never abort the report.
    try:
        import opta_feed
        print(f"  [OPTA] snapshot -> {opta_feed.snapshot(gw=next_gw)}")
    except Exception as e:
        print(f"  [WARN] Opta snapshot skipped: {e}")
    print()

    # 2. Fetch fixtures + per-player histories ONCE (shared below).
    fixtures_raw = fetch_json(f"{FPL_API}/fixtures/")

    # 2a. Close the loop on the snapshots: now that this GW's fixtures exist,
    #     record the realised result beside every snapshot whose gameweek has
    #     finished. Without this the blend weight could never be judged — a
    #     snapshot with no outcome attached is an unscoreable forecast. Picks up
    #     whatever has since finished, so a skipped run costs nothing.
    #     Best-effort, like the snapshot itself.
    try:
        import opta_snapshots
        opta_snapshots.record_outcomes(bootstrap=bootstrap, fixtures=fixtures_raw)
    except Exception as e:
        print(f"  [WARN] Opta outcome recording skipped: {e}")
    fixtures_df = pd.DataFrame(
        [f for f in fixtures_raw if f.get("event") == next_gw])
    processed_dir = os.path.join(_project_root(), "data", "processed")
    pids = [e["id"] for e in bootstrap["elements"]
            if e.get("team") and not e.get("removed")]
    print(f"Fetching element-summary for {len(pids)} players "
          "(shared by pre-flight + prediction)...")
    summaries = multi_gw_forecast.fetch_all_summaries(pids)

    # 3. PRE-FLIGHT guardrails: parity + team audit. Fail-fast BEFORE any
    #    recommendation is produced.
    _preflight(bootstrap, fixtures_df, next_gw, summaries)

    # 4. Interactive prompt (user-provided, NOT auto-detected).
    #    Only free transfers — no chip question (chip = normal flow + auto callout).
    if args.free_transfers is not None:
        ft = args.free_transfers
        if ft < 0:
            print("ERROR: --free-transfers must be >= 0", file=sys.stderr)
            sys.exit(1)
        ft_source = "cli"
        print(f"  -> free transfers (from CLI): {ft}\n")
    else:
        ft = ask_free_transfers()
        ft_source = "prompt"
        print(f"  -> free transfers: {ft}\n")

    # Cross-check against the API's own roll rule. This never overrides what
    # the operator supplied — only the operator knows about a transfer made in
    # the app that the API has not published yet — but a disagreement changes
    # real recommendations (FT=1 sells Saka, FT=0 does not), so it is reported
    # loudly and carried into the export for the dashboard.
    try:
        api_ft = detect_ft_from_api(args.team_id)
    except Exception:
        api_ft = None
    if api_ft is not None and api_ft != ft:
        print(f"  ⚠️  FT dari input = {ft}, tapi API FPL menyebut {api_ft}. "
              f"Kalau kamu sudah menekan Confirm di app dan API belum "
              f"memperbarui, input kamu yang benar — kalau tidak, "
              f"rencana ini bisa salah (FT=1 menjual Saka, FT=0 tidak).\n")

    # 5. Run inference (live prediction) — reuses the shared summaries
    out, save_path = run_prediction(bootstrap, fixtures_raw, next_gw,
                                    models_dir=os.path.join(_project_root(), "models"),
                                    top=50, save=True, processed_dir=processed_dir,
                                    verbose=False, summary_cache=summaries)

    # 5b. REGENERATE the multi-GW forecast FRESH from the latest data (never
    #     reuse a cached forecast file). Same summaries snapshot -> transfer
    #     plan, chip timing and squad analysis all share ONE prediction basis.
    fc_df, fc_path = multi_gw_forecast.generate_forecast(
        bootstrap, fixtures_raw, next_gw, args.horizon,
        models_dir=os.path.join(_project_root(), "models"),
        summaries=summaries)

    # 5b-bis. generate_forecast clamps the horizon at the final gameweek of the
    #     season (a phantom gw39 has no fixtures and no column). Every consumer
    #     below derives its `gwN` list from `horizon`, so it must be the CLAMPED
    #     value or the report would ask for a column the forecast never wrote.
    horizon = len([c for c in fc_df.columns
                   if c.startswith("gw") and c[2:].isdigit()])
    if horizon != args.horizon:
        print(f"  [INFO] horizon dipakai: {horizon} (diminta {args.horizon}, "
              f"dibatasi akhir musim GW{next_gw + horizon - 1})")

    # 5c. Guard: the single-GW serve (out) and the fresh multi-GW forecast
    #     must agree on next_gw — otherwise the report would mix two bases.
    seq = fc_df.set_index("element_id")[f"gw{next_gw}"]
    merged = out.merge(seq.rename("fc_pred"), on="element_id")
    basis_diff = float((merged["predicted_points"] - merged["fc_pred"]).abs().max())
    basis_note = "1 basis forecast konsisten ✓" if basis_diff < 1e-6 \
        else "⚠️ BASIS BEDA — single-GW vs multi-GW forecast BERBEDA!"
    print(f"Basis-cek: max |single-GW − multi-GW| = {basis_diff:.3e} ({basis_note})")

    # 6. Guardrail on the FRESH output before it drives any recommendation.
    _check_fresh_predictions(save_path, bootstrap)

    # 7. Normal flow: squad + transfer plan + chip timing (with auto callout).
    branch = _run_tidak(next_gw, current_gw, args.team_id, horizon, ft,
                        args.squad_override, bootstrap, out,
                        fc=(fc_df, fc_path), fixtures=fixtures_raw,
                        hold_names=args.hold, time_limit=args.time_limit,
                        max_hit_per_gw=args.max_hit_per_gw)

    # 7b. JSON export — dump MURNI hasil ter-solve dari memori (no re-solve).
    export_path = write_export_json(branch, out, fc_df, fixtures_raw, bootstrap,
                                    next_gw, horizon, args.team_id, ft,
                                    processed_dir,
                                    api_free_transfers=api_ft,
                                    ft_source=ft_source)
    copy_to_storage(export_path)  # JSON export ke folder json/

    # 7c. Offline dashboard, generated from the export just written (never a
    #     re-solve). Non-fatal: a failed fetch must not cost the report.
    dash_path = maybe_build_dashboard(export_path,
                                      no_dashboard=args.no_dashboard,
                                      team_id=args.team_id,
                                      league_id=args.league_id)
    if dash_path:
        copy_to_storage(dash_path)

    # 8. Terminal ringkasan + HTML
    _print_ringkasan(next_gw, current_gw, out, branch)
    html_path = generate_weekly_dashboard(branch, out, processed_dir)
    # Sync every freshly generated file into its storage folder
    sync_gw_to_storage(next_gw, processed_dir)  # predictions/top picks/dashboard
    copy_report_to_storage(html_path)           # weekly report

    # 9. Mini-league rival tracker (EO / template / differentials) — the
    #    ownership half of the tactics. Non-fatal: the league endpoints are
    #    unauthenticated and flaky, and losing them must never cost us the
    #    transfer plan printed above.
    if not args.no_rivals:
        print("\n" + "=" * 72)
        print("## RIVAL TRACKER (mini-league) ##")
        print(f"Sampling top-{args.rivals_top_n} managers "
              f"(~{args.rivals_top_n * 0.7:.0f}s). Skip with --no-rivals.")
        try:
            import rival_tracker
            rival_tracker.run(args.league_id, args.team_id,
                              top_n=args.rivals_top_n, pages=args.rival_pages,
                              gw=None,
                              out_dir=os.path.join(_project_root(), "data",
                                                   "experimental"))
        except Exception as e:
            print(f"⚠️  Rival tracker dilewati ({e}) — non-fatal.")


if __name__ == "__main__":
    main()
