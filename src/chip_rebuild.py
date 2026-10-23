#!/usr/bin/env python3
"""
chip_rebuild.py — Standalone manual tool to evaluate a Wildcard or Free Hit.

Run it manually when you want to check what a chip rebuild WOULD look like for
the GW currently being processed. It REUSES the existing infrastructure — no
solver is written from scratch here:

  * FRESH multi-GW forecast via multi_gw_forecast.generate_forecast()
    (the same staleness-safe path weekly_report uses — a chip decision never
    reads a stale forecast file);
  * team-strength features via the BY-NAME lookup (fixes the team-ID mismatch);
  * the multi-period transfer MILP from transfer_planner.solve_milp() with
    free_start=True — GW1 is a FREE full rebuild (hit cost 0, unlimited
    transfers), the GWs after it go back to normal FT / -4-per-extra rules;
  * lineup (XI + bench + captain + vice-captain) laid out with the existing
    lineup_optimizer.optimize_lineup_for_gw().

Modes
-----
wildcard  --mode wildcard  [--horizon N]   (default N=6)
    Wildcard at the first GW of the horizon: unlimited free transfers that GW
    (may change all 15 if optimal, but may also KEEP players), then a normal
    transfer plan for the rest of the horizon (FT accumulate, extra transfers
    cost -4). Output: full rebuilt squad + optimal XI for the wildcard GW, then
    the normal per-GW transfer plan for GWs after it, plus the comparison vs
    running NO chip (current squad untouched).

freehit   --mode freehit   (--horizon is FORBIDDEN — it errors if given)
    Free Hit is locked to exactly ONE GW. The squad is rebuilt once purely to
    maximise THAT GW's predicted points (no lookahead at the GW after — the
    squad reverts automatically next week). Output: rebuilt squad + XI for that
    GW plus the predicted-points comparison vs playing your current squad
    without the chip.

CLI
---
    python3 src/chip_rebuild.py --mode wildcard --horizon 6
    python3 src/chip_rebuild.py --mode freehit

    python3 src/chip_rebuild.py --mode wildcard --team-id 8089312 --time-limit 300
    python3 src/chip_rebuild.py --mode freehit --squad-override squad_api_snapshot.json

Common flags: --mode {wildcard|freehit} --team-id N --gw N --time-limit S
              --max-hit-per-gw N --squad-override PATH --forecast PATH
"""

import os
import sys
import argparse

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from inference import FPL_API, fetch_json
from utils import (load_bootstrap, detect_next_gw, fetch_squad,
                   load_manual_squad)
import multi_gw_forecast as mf
from transfer_planner import (build_pool, greedy_xi_from_squad, solve_milp,
                              BIG_HORIZON_MIN, BIG_HORIZON_POOL_TOP,
                              BIG_HORIZON_TIME_LIMIT)
from lineup_optimizer import optimize_lineup_for_gw, print_lineup

POS_NUM_ORDER = ["GKP", "DEF", "MID", "FWD"]
MODES = ("wildcard", "freehit")
DEFAULT_WILDCARD_HORIZON = 6


# ---------------------------------------------------------------------------
# Data plumbing (all reuse)
# ---------------------------------------------------------------------------

def _fresh_forecast(bootstrap, fixtures_raw, next_gw, horizon, forecast_path):
    """Fresh forecast via generate_forecast (never a stale file) unless an
    explicit --forecast path is given for a fast re-run."""
    if forecast_path:
        fc = pd.read_csv(forecast_path)
        return fc, forecast_path
    fc, path = mf.generate_forecast(bootstrap, fixtures_raw, next_gw, horizon)
    return fc, path


def _load_squad(team_id, squad_override, current_gw, bootstrap, forecast,
                next_gw):
    """Current (real) squad + accurate sell-price budget."""
    pred_by_id = dict(zip(forecast["element_id"], forecast[f"gw{next_gw}"]))
    name_by_id = dict(zip(forecast["element_id"], forecast["name"]))
    price_by_id = dict(zip(forecast["element_id"], forecast["value"] / 10.0))
    if squad_override:
        print(f"📋 Menggunakan squad manual dari {squad_override} "
              "(bukan fetch API) — pastikan datanya sesuai kondisi terkini.")
        squad, meta = load_manual_squad(squad_override, bootstrap,
                                        pred_by_id, name_by_id, price_by_id,
                                        team_id=team_id)
    else:
        squad, meta = fetch_squad(team_id, current_gw, bootstrap,
                                  pred_by_id, name_by_id, price_by_id)
    return squad, meta


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _render_pool_info(pool, horizon_cols):
    print(f"Candidate pool: {len(pool)} players "
          f"({(pool['position']==1).sum()} GK / "
          f"{(pool['position']==2).sum()} DEF / "
          f"{(pool['position']==3).sum()} MID / "
          f"{(pool['position']==4).sum()} FWD)")
    print(f"Pool ranked by total across {horizon_cols[0]}..{horizon_cols[-1]}")


def _render_table(title, rows):
    print(f"\n  {title}")
    print(f"  {'POS':<5}{'NAME':<22}{'PRED':>7}  {'COST':>5}  {'FLAG':<3}")
    print("  " + "-" * 48)
    for r in rows:
        pts_str = f"{r['pred']:.2f}" if pd.notna(r["pred"]) else "  N/A"
        flag = "[C]" if r["captain"] else ("[VC]" if r["vice_captain"] else "")
        print(f"  {r['pos']:<5}{r['name']:<22}{pts_str:>7}  "
              f"{r.get('cost', 0):.1f}  {flag:<3}")


def _render_gw(result):
    """One GW block in the same table format as transfer_planner output."""
    gc = result["gw"]
    if result["n_transfers"] > 0:
        print(f"  OUT: {', '.join(nm for _, nm in result['transfers_out']) or '(none)'}")
        print(f"  IN:  {', '.join(nm for _, nm in result['transfers_in'])}")
    else:
        print("  No transfers")
    print(f"  FT available: {result['ft_available']:.0f} | "
          f"Hit: {result['hit_count']:.0f} (-{result['hit_cost']:.0f})")
    vc_txt = f" | VC: {result['vice_captain']}" if result.get("vice_captain") else ""
    print(f"  XI ({result['formation']}): {result['xi_base']:.2f} base → "
          f"{result['xi_capt']:.2f} (captain {result['captain']}, x2){vc_txt}")
    _render_table(f"STARTING XI ({result['formation']})", result["xi_list"])
    _render_table("BENCH (4)", result["bench_list"])


def _chip_lineup_crosscheck(new_squad_ids, fc_map, gw_col, pos_by_id,
                            name_by_id, price_by_id):
    """Layout the chip-GW lineup with the existing lineup_optimizer and return
    the plan (used for display at the rebuild GW)."""
    return optimize_lineup_for_gw(
        new_squad_ids, fc_map, gw_col,
        squad_pos_by_id=pos_by_id, squad_name_by_id=name_by_id,
        squad_price_by_id=price_by_id)


# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------

def run_chip(mode, team_id, gw, horizon, squad_override, time_limit,
             max_hit_per_gw, forecast_path, print_out=True):
    """Run the chip rebuild for one GW. `horizon` is already resolved (1 for
    freehit, --horizon for wildcard). Returns a result dict."""
    bootstrap = load_bootstrap()
    next_gw = gw if gw else detect_next_gw(bootstrap)
    current_gw = max(next_gw - 1, 1)
    horizon_cols = [f"gw{next_gw + i}" for i in range(horizon)]

    chip_label = "WILDCARD" if mode == "wildcard" else "FREE HIT"
    if mode == "wildcard":
        print(f"=== CHIP REBUILD — WILDCARD (rebuild GW{next_gw}, "
              f"then normal plan GW{next_gw+1}..GW{next_gw+horizon-1}) ===")
    else:
        print(f"=== CHIP REBUILD — FREE HIT (one-off GW{next_gw} only) ===")
    print(f"Current GW (last deadline passed): GW{current_gw}")

    fixtures_raw = fetch_json(f"{FPL_API}/fixtures/")
    forecast, fc_path = _fresh_forecast(bootstrap, fixtures_raw, next_gw,
                                        horizon, forecast_path)
    print(f"Forecast basis: {fc_path}")

    squad, meta = _load_squad(team_id, squad_override, current_gw, bootstrap,
                              forecast, next_gw)
    budget = meta["value_total"] + meta["bank"]
    print(f"Squad value (harga jual) {meta['value_total']:.1f}m + bank "
          f"{meta['bank']:.1f}m = budget {budget:.1f}m")
    if mode == "wildcard":
        print("Aturan chip: GW wildcard = ganti pemain TANPA biaya (hit 0, "
              "unlimited transfer).")
        print("Setelah GW wildcard KEMBALI ke aturan normal: FT akumulasi "
              "1/minggu, extra transfer -4.")
    else:
        print("Aturan chip: rebuild 1 GW saja — squad otomatis BALIK ke squad "
              "asal minggu depannya.")
        print("Optimizer MURNI maksimalkan predicted points GW itu (tanpa "
              "melihat GW sesudahnya).")

    squad_ids = list(squad["element_id"])
    fc_map = {r["element_id"]: r for _, r in forecast.iterrows()}

    big_horizon = horizon >= BIG_HORIZON_MIN
    pool_top_n = BIG_HORIZON_POOL_TOP if big_horizon else 40
    eff_time_limit = max(time_limit, BIG_HORIZON_TIME_LIMIT) if big_horizon \
        else time_limit
    pool = build_pool(bootstrap, forecast, squad_ids, horizon_cols,
                      top_n=pool_top_n)
    if print_out:
        auto_note = (f"  [AUTO mitigasi horizon>=10: pool top-{pool_top_n}/posisi, "
                     f"time limit {eff_time_limit}s]") if big_horizon else ""
        print(f"Candidate pool: {len(pool)} players "
              f"({(pool['position']==1).sum()} GK / "
              f"{(pool['position']==2).sum()} DEF / "
              f"{(pool['position']==3).sum()} MID / "
              f"{(pool['position']==4).sum()} FWD){auto_note}")

    # Baseline: current squad's best greedy XI (no chip) per GW.
    baseline_base, baseline_capt = greedy_xi_from_squad(squad_ids, fc_map,
                                                        horizon_cols)

    if print_out:
        print(f"\n--- Solving MILP (rebuild GW{next_gw} free, "
              f"time limit {eff_time_limit}s) ---")
    status_str, obj_val, results, solve_time = solve_milp(
        pool, forecast, budget, ft_start=0, horizon=horizon,
        max_hit_per_gw=max_hit_per_gw, squad_ids=squad_ids,
        horizon_cols=horizon_cols, time_limit=eff_time_limit, free_start=True)

    result = {
        "mode": mode, "bootstrap": bootstrap, "next_gw": next_gw,
        "current_gw": current_gw, "forecast": forecast, "fc_path": fc_path,
        "horizon_cols": horizon_cols, "squad": squad, "meta": meta,
        "budget": budget, "squad_ids": squad_ids, "pool": pool,
        "fc_map": fc_map, "status": status_str, "obj": obj_val,
        "results": results, "solve_time": solve_time,
        "baseline_base": baseline_base, "baseline_capt": baseline_capt,
        "pos_by_id": dict(zip(squad["element_id"], squad["pos_num"])),
        "name_by_id": dict(zip(squad["element_id"], squad["name"])),
        "price_by_id": dict(zip(squad["element_id"], squad["price_m"])),
        "time_limit_used": eff_time_limit,
    }

    if print_out:
        render(result)
    return result


def render(result):
    mode = result["mode"]
    next_gw = result["next_gw"]
    horizon = len(result["horizon_cols"])
    status = result["status"]
    results = result["results"]
    baseline_capt = result["baseline_capt"]
    budget = result["budget"]
    fc_map = result["fc_map"]
    gw_col = result["horizon_cols"][0]

    is_feasible = status in ("Optimal", "Feasible")
    opt_tag = "" if status == "Optimal" else (
        "\n  FEASIBLE — BELUM TERBUKTI OPTIMAL GLOBAL (gap terbuka).")
    print(f"\nSolver status: {status}{opt_tag}")
    print(f"Solve time: {result['solve_time']:.1f}s | Budget: {budget:.1f}m "
          "(harga jual akurat)")
    if not is_feasible or not results:
        print("   Solver tidak menghasilkan solusi — coba time limit lebih "
              "tinggi atau horizon lebih pendek.")
        return

    chip_gw = results[0]
    new_squad_ids = chip_gw["squad"]

    # ---- Chip-GW block: changes + lineup via lineup_optimizer ----
    print("\n" + "=" * 72)
    print(f"  {'WILDCARD' if mode == 'wildcard' else 'FREE HIT'} — GW{next_gw}: "
          f"REBUILD")
    print("=" * 72)
    outs = [nm for _, nm in chip_gw["transfers_out"]]
    ins = [nm for _, nm in chip_gw["transfers_in"]]
    print(f"  Diganti {chip_gw['n_transfers']} pemain (bisa < 15 kalau "
          "optimizer memilih mempertahankan).")
    if outs:
        print(f"  OUT: {', '.join(outs)}")
    if ins:
        print(f"  IN:  {', '.join(ins)}")
    print(f"  (baru {len(new_squad_ids)} pemain: "
          f"{' '.join(fc_map[i]['name'] for i in new_squad_ids)})")

    if mode == "wildcard":
        print("\n  Catatan: squad di atas adalah hasil rebuild GW wildcard. "
              "Setelahnya, plan")
        print("  GW berikutnya mengikuti aturan transfer normal (FT + hit).")

    # Lineup for the chip GW, laid out with the existing lineup_optimizer on
    # the rebuilt squad (same convention as weekly_report / transfer planner).
    plan = optimize_lineup_for_gw(
        new_squad_ids, fc_map, gw_col,
        squad_pos_by_id=_pos_map(new_squad_ids, fc_map),
        squad_name_by_id=_name_map(new_squad_ids, fc_map),
        squad_price_by_id=_price_map(new_squad_ids, fc_map))
    print_lineup(plan, title_fmt=f"LINEUP OPTIMIZER — "
                                 f"{'WILDCARD' if mode == 'wildcard' else 'FREE HIT'} GW{next_gw}")

    xi_capt_gw1 = float(plan["capt_total"]) if plan.get("formation") else \
        chip_gw["xi_capt"]
    # current squad (no chip) best for that GW
    no_chip = float(baseline_capt.get(gw_col, 0.0))
    gain_gw1 = xi_capt_gw1 - no_chip

    print("\n" + "=" * 72)
    if mode == "freehit":
        print("  PERBANDINGAN — FREE HIT GW%d:" % next_gw)
        print(f"    FH squad XI + captain x2 : {xi_capt_gw1:7.2f}")
        print(f"    No-chip (squad asal) XI  : {no_chip:7.2f}")
        verdict = "LAYAK dipakai" if gain_gw1 >= 0 else "KURANG layak"
        print(f"    Gain estimasi            : {gain_gw1:+7.2f} pts  "
              f"({verdict})")
        print("  (keputusan pakai/tidak tetap di tangan kamu — gain positif "
              "bukan jaminan skor aktual.)")
    else:
        print("  LANGKAH 1 — GW WILDCARD (rebuild):")
        print(f"    XI + captain x2 (rebuild): {xi_capt_gw1:7.2f}")
        print(f"    No-chip (squad asal) XI   : {no_chip:7.2f}")
        print(f"    Gain GW ini               : {gain_gw1:+7.2f} pts")

    # ---- Subsequent GWs (wildcard): normal transfer plan format ----
    if mode == "wildcard" and len(results) > 1:
        print("\n" + "=" * 72)
        print("  LANGKAH 2 — TRANSFER PLAN NORMAL setelah wildcard "
              f"(GW{next_gw+1}..GW{next_gw+horizon-1}, format seperti "
              "transfer_planner)")
        print("=" * 72)
        for r in results[1:]:
            print(f"\n--- {r['gw']} ---")
            _render_gw(r)

    # ---- Totals + comparison vs no chip ----
    total_xi_capt = sum(r["xi_capt"] for r in results)
    total_hits = sum(r["hit_cost"] for r in results)
    total_baseline = sum(float(baseline_capt.get(gc, 0.0))
                         for gc in result["horizon_cols"])
    net = total_xi_capt - total_baseline - total_hits

    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)
    if mode == "wildcard":
        print(f"  Optimized total (rebuild + plan, captain x2): {total_xi_capt:.2f}")
        print(f"  Baseline total (no chip, no transfers)      : {total_baseline:.2f}")
        print(f"  Hit cost GW setelah wildcard                : -{total_hits:.0f}")
        print(f"  NET GAIN vs TIDAK pakai chip                : {net:+.2f} pts "
              f"({(net/max(total_baseline, 1e-9))*100:+.1f}%)")
    else:
        print(f"  FH XI + captain x2 : {xi_capt_gw1:.2f}")
        print(f"  No-chip XI         : {no_chip:.2f}")
        print(f"  GAIN               : {gain_gw1:+.2f} pts "
              f"({(gain_gw1/max(no_chip,1e-9))*100:+.1f}%)")

    print("\n  LIMITATION:")
    print("  - Harga pemain diasumsikan tetap (tidak ada price rise/fall).")
    if mode == "wildcard":
        print("  - GW wildcard diasumsikan di GW pertama horizon (GW" +
              f"{next_gw}); gunakan --gw untuk mengevaluasi GW lain.")
    print("  - Akurasi menurun makin jauh gameweek-nya (limitasi model).")
    print("=" * 72)


def _pos_map(squad_ids, fc_map):
    return {e: int(fc_map[e]["position"]) for e in squad_ids}


def _name_map(squad_ids, fc_map):
    return {e: fc_map[e]["name"] for e in squad_ids}


def _price_map(squad_ids, fc_map):
    return {e: float(fc_map[e]["value"]) / 10.0 for e in squad_ids}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Standalone Wildcard / Free Hit evaluator (reuses the "
                    "existing MILP + forecast infra).")
    parser.add_argument("--mode", required=True, choices=MODES,
                        help="wildcard | freehit")
    parser.add_argument("--horizon", type=int, default=None,
                        help="Wildcard horizon (default 6). FORBIDDEN for "
                             "freehit.")
    parser.add_argument("--team-id", type=int, default=8089312)
    parser.add_argument("--gw", type=int, default=None,
                        help="GW to plan for (default: auto next_gw).")
    parser.add_argument("--time-limit", type=int, default=120,
                        help="CBC time limit in seconds (auto-raised to 300 "
                             "for horizon >= 10).")
    parser.add_argument("--max-hit-per-gw", type=int, default=None,
                        help="Max EXTRA transfers per GW after the chip GW "
                             "(1 = at most one -4 hit). Omit for unconstrained.")
    parser.add_argument("--squad-override", default=None, metavar="PATH",
                        help="Manual squad JSON instead of the FPL API.")
    parser.add_argument("--forecast", default=None, metavar="PATH",
                        help="Reuse an existing forecast CSV instead of "
                             "re-generating a fresh one.")
    args = parser.parse_args()

    if args.mode == "freehit":
        if args.horizon is not None:
            parser.error("--horizon tidak boleh diisi untuk --mode freehit "
                         "(horizon dikunci 1 GW).")
        horizon = 1
    else:
        horizon = args.horizon if args.horizon else DEFAULT_WILDCARD_HORIZON
        if horizon < 1:
            parser.error("--horizon minimal 1.")

    run_chip(args.mode, args.team_id, args.gw, horizon, args.squad_override,
             args.time_limit, args.max_hit_per_gw, args.forecast)


if __name__ == "__main__":
    main()