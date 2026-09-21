## Goal
- Selesaikan investigasi: kenapa Egan (Hull) tetap starter di GW5 dibanding Mykolenko (Everton) padahal fixture-nya terlihat lebih mudah.
- Acute fix (done): bug team-ID mismatch di fixture_difficulty — lookup kekuatan tim sekarang di-index BY NAMA tim (dipetakan ke histori), tim promosi (Ipswich/Hull/Coventry) dikalibrasi ke skala 4-digit model; lalu full scan GW5-19, regenerate forecast, rerun weekly_report, bandingkan.

## Constraints & Preferences
- Investigasi mengikuti 3 langkah user: (1) bandingkan fixture feature model vs FDR resmi app; (2) breakdown rolling_3 SETELAH GW4; (3) jelaskan selisih 0.18; jika ada bukti konsisten → akui, jika tidak → tanda bug feature fixture (TERBUKTI bug).
- Fix wajib: by-name matching ke tabel historis + kalibrasi tim promosi via regresi ke skala model 4-digit (metode investigasi). Lalu full scan fixture promosi-pelawan GW5-19, regenerate fresh, rerun `weekly_report.py --horizon 16`, laporkan perubahan plan/chip.

## Progress
### Done
- FITUR BARU (this task): standalone `src/chip_rebuild.py` untuk evaluasi Wildcard & Free Hit (bukan bagian weekly_report).
  - Reuse total: `generate_forecast()` (fresh, anti-stale), `load_team_strengths(bootstrap=...)` (by-name lookup fix TID mismatch), `transfer_planner.solve_milp(free_start=True)` (bukan solver baru), `transfer_planner.build_pool/greedy_xi_from_squad`, `lineup_optimizer.optimize_lineup_for_gw` (layout XI+bench+cap+VC).
  - Wildcard (`--mode wildcard --horizon N`, default 6): GW1 = rebuild gratis (hit 0, unlimited transfer, BOLEH pertahankan pemain), GW2..N kembali normal (FT akumulasi, hit -4/extra; solver bebas transfer susulan). Budget = harga jual squad + bank.
  - Free Hit (`--mode freehit`; `--horizon` di Forbidden → parser.error): horizon dikunci 1, murni maksimalkan predicted points GW itu (tanpa melihat GW sesudahnya), tampilkan gain vs no-chip.
  - CLI: `python3 src/chip_rebuild.py --mode wildcard --horizon 6` / `--mode freehit`; flag `--team-id/--gw/--time-limit/--max-hit-per-gw/--squad-override/--forecast` (fast re-run).
  - PENTING: perbaikan `transfer_planner.solve_milp` utk free_start (chip rebuild): dulu free rebuild SELALU mengecualikan seluruh 15 pemain current squad (no_in memblokir pertahanan) — sekarang current-squad boleh dipertahankan (keep == 'in', out==0 di GW0); ekstraksi transfer di free_t0 = turnover riil (dropped vs added). Ini merubah juga wildcard_optimizer & chip_planner.evaluate_wildcard (keduanya free_start=True) ke arah yang benar.
  - Demo team 8089312 (GW5, current/locked GW4):
    - FREE HIT GW5: rebuild 11/15 (pertahankan Haaland/B.Fernandes/Saka/Mykolenko), lineup 3-5-2 XI 56.05 → capt x2 **63.69** vs no-chip **57.78** → **+5.91 pts (+10.2%) LAYAK**. Solver Optimal (0.2s), budget 100.3m.
    - WILDCARD GW5-GW10: rebuild 9/15 (kept De Cuyper/Egan/B.Fernandes/Saka/Haaland/Button), GW5 lineup 3-5-2 55.59 → 63.24 (gain GW5 +5.46); plan GW6 Gibbs-White→Groß, GW7 Tarkowski→Gabriel, GW8 Groß→Schade, GW10 Donnarumma+Schade→Raya+Groß (GW9 no transfer); hit 0 semua. Optimized **375.10** vs baseline no-chip **349.68** → **NET +25.42 pts (+7.3%)**. Solver Optimal (23.5s).
    - Regresi transfer_planner normal: `--free-transfers 1 --horizon 4` → Optimal 1.9s, net +8.61 (path non-chip tidak berubah).
- (sebelumnya) fix by-name team strength + full scan promosi 45/45 + post-fix weekly report (net +51.02).
- Rangkaian kerja awal (tugas-tugas sebelumnya): fallback lineup di weekly_report (branch MILP gagal vs Feasible, dengan noti + STATUS SOLVER); fix bug gw=None → `--gw` flag + pass next_gw; investigasi 1 (Saka/Groß/Mykolenko) = forecast STALE (Sep 10 pre-GW4); auto-regenerate forecast via `generate_forecast()` + `forecast_override` + basis-check; command tetap `python3 src/weekly_report.py --horizon 16`.
- INVESTIGASI 2 SELESAI dengan kesimpulan bug (bukan model):
  - Mapping live terkonfirmasi: Mykolenko = Everton (id 9), Egan = Hull City (id 11); Ipswich id 12, Coventry id 7.
  - FDR resmi live (1-5) & rolling_3 breakdown s.d. GW4 (Mykolenko pts 5.33/ict 3.10/bps 17.7/xG 0.000/xA 0.030; Egan 5.67/2.03/14.0/0.013/0.000; minutes 90/90; GW4 aktual Mykolenko 11pts xG0/xA0.07 (hoki), Egan 2pts xG0.04).
  - ROOT CAUSE: `data/raw/2025-26/teams.csv` (tabel fiktif 20 tim, id TIDAK sejajar dengan live: ada Burnley/West Ham/Wolves, tanpa Ipswich/Hull/Coventry). `load_team_strengths` mengembalikan dict keyed historical-id; `build_forecast_rows` meng-index pakai OPP id dari live fixtures → salah tim: Ipswich(12)→Liverpool(1300), Hull(11)→Leeds(1150), Newcastle(17)→Sunderland(1040), Chelsea(6)→Brighton(1280). Efek GW5-7: Mykolenko ditekan, Egan dimudahkan.
  - Kuantifikasi: prediksi GW5-7 buggy Mykolenko 9.35 vs Egan 9.39 (Egan unggul +0.04, gap GW5 0.18); dengan lookup by-name+kalibrasi → Mykolenko 11.50 vs Egan 9.17 (Mykolenko unggul −2.33).

### FIX IMPLEMENTED (this task)
- `src/inference.py`: +`build_live_strength_lookup(bootstrap, raw_dir)` — keyed live team id, match BY NAME ke tabel historis terbaru (dengan attack/defence 4-digit riil); tim tak ketemu (Ipswich/Hull/Coventry) dikalibrasi via `np.polyfit(hist.strength(1-5), col)` per kolom, evaluasi pada `strength_overall_home/away` live; print `[CALIB]`. `load_team_strengths(raw_dir, bootstrap)` → delegasi ke builder bila bootstrap diberikan, legacy id-keyed bila tidak. `build_player_features` default → `load_team_strengths(bootstrap=bootstrap)`.
- `src/multi_gw_forecast.py`: `load_team_strengths(raw_dir, bootstrap)` delegasi ke inference; `generate_forecast` → `load_team_strengths(bootstrap=bootstrap)`.
- Verifikasi lookup baru: 20/20 tim live terisi; CALIB Coventry/Hull/Ipswich = diff h/a 1014/1078, def 1051/1103, att 977/1054 (identik krn live FDR 2/2 sama).
- FULL SCAN GW5-19: 45 fixture-rows dgn opp promosi; SEMUA (45/45) OLD (id-indexed) ≠ NEW — OLD membacakan rating tim lain (mis. GW5 Everton-Ipswich OLD 1250/1300 = Liverpool → NEW 1078/1103 Ipswich). Tidak ada lagi mismatch.
- Rerun: weekly_report auto-regen forecast fresh `forecast_gw5_to_gw20.csv` (hanya tim promosi yang berubah) + `Basis-cek: 0.000e+00 (1 basis forecast konsisten ✓)` (single-GW & multi-GW sama-sama pakai lookup fixed).

### AFTER-FIX NUMBERS (vs BEFORE)
- Plan: **991.93 vs baseline 940.91 → net +51.02** (Feasible, 300s) — BEFORE: 979.56 vs 944.00 → net +23.56. Net naik +27.46 karena fixture penguhalak promosi kini terbaca benar.
- Chip: BB **GW17 +13.25** (was GW20 +12.89), TC **GW16 +7.96** (was GW5 +7.85), FH **GW5 +4.12** (was GW5 +5.80; auto-callout sekarang FH GW5).
- Squad: 87/100; XI (captain x2) 57.81, base 50.17. GW5 Mykolenko **3.98** vs Egan **3.07** (buggy: 3.10 vs 3.28) → Mykolenko resmi unggul; Egan ke bench mulai GW7, Mykolenko dijual GW8 (IN Davis).
- Transfer plan baru: GW5 Wissa→Barry; GW6 Szoboszlai→Tavernier; GW7 Konsa→Bogle; GW8 Mykolenko→Davis; GW10 Ajer+João Pedro→Gabriel+Calvert-Lewin; GW15 B.Fernandes+Slater+Calvert-Lewin→Szoboszlai+Schade+Isak; GW17 Groß+Schade+Haaland→B.Fernandes+Rogers+João Pedro; GW19 balik→Groß+King+Haaland; GW20 Szoboszlai→Gibbs-White.
- Output synced: processed forecast_gw5_to_gw20.csv + predictions_gw5.csv + top_picks_gw5.csv + dashboard/weekly_report_gw5.html → /sdcard/fpl/...

### In Progress
- (none — fix + verification complete)

### Blocked
- (none)

## Key Decisions
- Strength lookup kini by live team id, dicocokkan BY NAME ke `data/raw/2025-26/teams.csv` (source tetap sama, skala 4-digit model jaga); 3 tim promosi dikalibrasi regresi pada `strength` 1-5 histori, full deterministik, konsisten antara single-GW (inference) & multi-GW (mf) → basis diff tetap 0.
- Decision point utk user: angka CALIB promosi (1014-1103) mirip-mirip karena live FDR 2/2 identik; kalau mau diferensiasi lebih granular antar tim promosi, nanti bisa disuntik rating manual — belum dilakukan (tetap pada kalibrasi model-consistent).
- Implementasi dibuat backward-compat: `load_team_strengths(raw_dir)` tanpa bootstrap tetap mengembalikan map id-keyed historis (peringatan di docstring; hanya jalur live yg wajib pakai bootstrap).

## Next Steps
- Bila user ingin: integrasikan Wildcard/FH tool ke weekly_report auto-callout (TL;DR gain); atau tambahkan flag `--chip-avail wildcard,fh` untuk mengevaluasi chip yang belum terpakai saja.
- Untuk diferensiasi rating tim promosi yang lebih granular kalau mau.

## Critical Context
- Team 8089312, GW5 (deadline GW4 sudah lewat), FT=1; forecast fresh pasca-fix `data/processed/forecast_gw5_to_gw20.csv` (basis diff 0.000e+00).
- `predictions_gw5.csv` (single-GW) juga sudah pakai lookup fixed (sama basis).
- Referensi pre-fix utk diff: forecast pre-fix buggy = 979.56/944.00/net+23.56; chip TC GW5/Best... record tersebut di atas.
- Eksekusi run tebal, gunakan `echo "1" | python3 -u src/weekly_report.py --horizon 16` (FT=1, auto next_gw).
- Konvensi fallback/optimizer: captain = pred tertinggi di XI, VC = pred kedua; formasi = 8 bentuk valid FPL; MILP "1-3-4-3"="3-4-3"; pool terbatas top-25/posisi saat horizon>=10.

## Relevant Files
- `src/chip_rebuild.py` (BARU): standalone Wildcard/Free Hit evaluator; CLI `--mode wildcard|freehit`; reuses generate_forecast + solve_milp(free_start=True) + lineup_optimizer.
- `src/transfer_planner.py`: `solve_milp` free_t0 kini boleh pertahankan current-squad pemain (keep=='in', out==0); ekstraksi free_t0 = turnover riil.
- `src/inference.py`: `build_live_strength_lookup` (baru), `load_team_strengths(raw_dir, bootstrap)`, `build_player_features` (default lookup live), `run_prediction`.
- `src/multi_gw_forecast.py`: `load_team_strengths(raw_dir, bootstrap)` delegasi, `generate_forecast` (pass bootstrap), `build_forecast_rows` (index by live id — kini benar).
- `src/weekly_report.py`: `_run_tidak`, `generate_forecast` auto-regen + `Basis-cek`; output html/dashboard.
- `data/raw/2025-26/teams.csv` (tabel fiktif, source strength: 0005-mny programs id TIDAK sejajar live → TIDAK boleh di-index by id untuk live).
- `data/processed/forecast_gw5_to_gw5.csv` (Free Hit demo), `forecast_gw5_to_gw20.csv`, `predictions_gw5.csv`, `weekly_report_gw5.html`.