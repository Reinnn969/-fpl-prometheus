# PROJECT_GUIDE.md — FPL Predictor

> Konteks tunggal untuk AI agent & manusia agar paham proyek tanpa membaca semua kode.
> Bukti tiap klaim penting ada di path file. Jika tidak yakin → tulis **PERLU KONFIRMASI**.

## Daftar Isi

1. [Ringkasan proyek](#1-ringkasan-proyek)
2. [Tech stack beserta versi](#2-tech-stack-beserta-versi)
3. [Struktur folder](#3-struktur-folder)
4. [Arsitektur & alur data](#4-arsitektur--alur-data)
5. [Modul/fitur utama](#5-modulfitur-utama)
6. [Entry point & alur eksekusi](#6-entry-point--alur-eksekusi)
7. [API/endpoint](#7-apiendpoint)
8. [Data model & relasi](#8-data-model--relasi)
9. [Konfigurasi & environment variables](#9-konfigurasi--environment-variables)
10. [Setup, run, test, build, deploy](#10-setup-run-test-build-deploy)
11. [Konvensi kode](#11-konvensi-kode)
12. [Aturan untuk AI agent](#12-aturan-untuk-ai-agent)
13. [Known issues, TODO, technical debt](#13-known-issues-todo-technical-debt)
14. [Glosarium](#14-glosarium)
15. [Panduan menambah fitur baru](#15-panduan-menambah-fitur-baru)

## 1. Ringkasan proyek

**Tujuan**: Memprediksi poin FPL per pemain per gameweek (GW), lalu menyusun
rekomendasi transfer, chip usage, dan lineup untuk satu tim FPL (default `8089312`).

**Target pengguna**: Owner tunggal (self-use) — orang yang juegan FPL Premier League dan
ingin saran transfer/lineup berbasis ML. Semua output ditulis ke storage internal HP
(Termux/Proot Ubuntu) sebagai CSV/HTML/JSON.

**Status saat ini**: Produktif & berjalan. Pipeline weekly end-to-end sudah stabil
(`weekly_report.py`), plus menu interaktif (`fpl_menu.py`). Model Ensemble
(Ridge + LightGBM) **sudah di-plateau** — tidak ada gain lebih dari tuning model,
sumber perbaikan selama ini justru dari **fix bug feature/data** (lihat §13).

**Sumber data training**: 5 musim historis (2021-22 → 2025-26) dari repo
[vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League)
(`src/data_loader.py:18`). **Inference**: live FPL API publik (tanpa login).

## 2. Tech stack beserta versi

Semua versi diverifikasi = versi yang **terpasang & tervalidasi jalan** (`pip freeze`),
dan dipin exact di `requirements.txt` (sinkron commit `81abacc`).

| Komponen | Versi | Peran | Bukti |
|---|---|---|---|
| Python | 3.12 | runtime | env saat ini |
| numpy | 1.26.4 | numerik | `requirements.txt` |
| pandas | 3.0.3 | DataFrame | `requirements.txt` |
| scipy | 1.13.1 | scientific | `requirements.txt` |
| scikit-learn | 1.9.0 | Ridge, metrik | `requirements.txt` |
| lightgbm | 4.7.0 | Gradient boosting | `requirements.txt` |
| PuLP | 3.3.2 | MILP solver (CBC) | `requirements.txt` |
| joblib | 1.4.2 | serialisasi model | `requirements.txt` |
| requests | 2.32.3 | HTTP client | `requirements.txt` |
| matplotlib | 3.9.4 | (dipakai dashboard_style) | `requirements.txt` |
| colorama | terpasang | warna ANSI di menu | `src/fpl_menu.py` |
| FPL API | `https://fantasy.premierleague.com/api` | data live | `src/utils.py` |

**Test**: stdlib `unittest` (pytest TIDAK dipakai / tidak ada di requirements).

## 3. Struktur folder

```
fpl-predictor/
├── PROJECT_GUIDE.md        # file ini
├── README.md               # dokumentasi panjang (683 baris) — fitur, eksperimen, limitasi
├── requirements.txt        # pin versi (harus tetap kompatibel)
├── src/                    # semua modul produksi
├── scripts/                # utilitas, eksperimen, verifikasi (bukan produksi)
├── tests/                  # 11 unit test (test_menu_guards.py)
├── models/                 # artifact model ter-train (global + per-posisi TIER2 tidak adopted)
├── models_experimental/    # model percobaan (tidak dipakai produksi)
├── data/
│   ├── raw/<season>/       # CSV mentah per musim (merged_gw, teams, fixtures)
│   ├── processed/          # features, prediksi, forecast, dashboard, export JSON
│   ├── experimental/       # data percobaan (log CBC, dll.)
│   ├── raw_old/            # arsip data mentah lama
│   └── manual_squad_gw3.json  # override skuad manual
├── memory/summary.md       # catatan investigasi/task terakhir (konteks)
├── .git/                   # 7 commit
└── (tidak ada .gitignore)  # 38 file .pyc ikut ter-track — lihat §13
```

### Modul produksi di `src/`

| File | Baris | Fungsi |
|---|---|---|
| `weekly_report.py` | 1195 | **Entry point utama** — alur mingguan + dashboard + export JSON |
| `inference.py` | 970 | Prediksi live single-GW + dashboard HTML + copy storage |
| `transfer_planner.py` | 741 | Transfer plan multi-GW via **MILP** (PuLP/CBC) |
| `utils.py` | 619 | Helper bersama: FPL API, deteksi GW, sell price, squad, storage, metrik |
| `chip_planner.py` | 593 | Advisor timing chip di atas transfer plan |
| `dashboard_style.py` | 464 | CSS/SVG dashboard HTML (pitch, bar) |
| `chip_rebuild.py` | 418 | Evaluasi Wildcard & Free Hit (rebuild skuad) |
| `lineup_optimizer.py` | 378 | Optimasi lineup XI + bench + kapten per GW |
| `transfer_recommender.py` | 374 | Recommender single-GW **legacy** (superseded `transfer_planner`) |
| `wildcard_optimizer.py` | 376 | Rebuild skuad multi-GW (legacy; `chip_rebuild` menggantikan sebagian) |
| `multi_gw_forecast.py` | 363 | Forecast multi-GW (default 8 GW) dari fixture context |
| `feature_engine.py` | 363 | Matriks training 39 kolom → `X_features.csv` |
| `model.py` | 294 | Train + evaluasi Ridge/LightGBM → `models/` |
| `data_loader.py` | 243 | Unduh 5 musim historis → `training_data.csv` |
| `fpl_menu.py` | 353 | Menu interaktif (panggil tool via subprocess) |
| `squad_analysis.py` | 212 | Analisis skuad terkunci (XI vs bench, rating) |
| `check_team_mismatches.py` | 197 | Audit label tim vs bootstrap live (fail-fast) |
| `elos.py` | 188 | Perhitungan Elo (eksperimen, tidak adopted) |

## 4. Arsitektur & alur data

Arsitektur **pipeline linear** (bukan service/API server). Semua modul share
helper di `utils.py` dan data melalui file antara (CSV) di `data/processed/`.

```mermaid
flowchart TD
    subgraph Training["TRAINING (offline, rarely re-run)"]
        DL[data_loader.py<br/>unduh 5 musim] --> TD[training_data.csv]
        TD --> FE[feature_engine.py<br/>39 kolom] --> XF[X_features.csv]
        XF --> M[model.py<br/>Ridge + LightGBM] --> MOD[(models/<br/>ridge + lgbm)]
    end

    subgraph Inference["INFERENCE (weekly)"]
        API[FPL API live<br/>bootstrap / fixtures /<br/>element-summary] --> INF[inference.py<br/>prediksi single-GW]
        API --> FC[multi_gw_forecast.py<br/>forecast multi-GW]
        MOD --> INF
        MOD --> FC
        INF --> PRED[predictions_gwN.csv]
        FC --> FCST[forecast_gwN_to_gwM.csv]
    end

    subgraph Planning["PLANNING"]
        PRED --> WR[weekly_report.py]
        FCST --> WR
        API --> SQ[fetch_squad<br/>+ sell prices]
        SQ --> WR
        WR --> TP[transfer_planner<br/>MILP]
        WR --> SA[squad_analysis]
        WR --> CP[chip_planner]
        WR --> CR[chip_rebuild]
    end

    subgraph Output["OUTPUT"]
        WR --> RING[ringkasan terminal]
        WR --> HTML[dashboard_gwN.html]
        WR --> EXP[fpl_export_gwN.json]
        WR --> ST[(storage internal: /sdcard/fpl/)]
    end
```

**Prinsip anti-stale**: `weekly_report.py` **selalu regenerate forecast fresh**
setiap run (`weekly_report.py:1158` — `multi_gw_forecast.generate_forecast(...)`),
sehingga transfer plan / chip timing / squad analysis **pakai satu basis prediksi**.
Ada basis-check yang membandingkan single-GW vs multi-GW (`weekly_report.py:1165`).

## 5. Modul/fitur utama

### 5.1 `utils.py` — helper bersama
| Fungsi | Baris | Tujuan |
|---|---|---|
| `fetch_json(url, retries=3)` | 25 | HTTP + retry + parse JSON |
| `load_bootstrap()` | 41 | Ambil `bootstrap-static` (semua elemen/team/event) |
| `detect_next_gw(bootstrap)` | 46 | Deteksi GW berikutnya dari `is_next`/`is_current`+1/deadline |
| `build_sell_prices(...)` | 405 | Rekonstruksi harga jual FPL (half-rise rule). Cache transfers & element-summary |
| `fetch_squad(team_id, current_gw, ...)` | 476 | Fetch skuad ter-lock. **Punya guard anti-Free-Hit** (mundur ke event non-FH) |
| `copy_to_storage(...)` | 121 | Salin artifact ke storage internal, routing by kategori |
| `storage_fpl_root()` | 84 | Cari `~/storage/shared/fpl` atau `/sdcard/fpl` |
| `evaluate_model(...)` | 548 | MAE/RMSE/Spearman (overall & per-GW) |
| `load_manual_squad(...)` | 244 | Muat skuad dari JSON manual (schema sama dgn API picks) |

### 5.2 `weekly_report.py` — entry point utama
Pipeline mingguan: pre-flight guardrails → inference → forecast fresh → prompt user
→ branch (tidak/wildcard/freehit) → export JSON → dashboard + storage.
Fungsi kunci: `main()` (1104), `_preflight()` (176), `write_export_json()` (861),
`generate_weekly_dashboard()` (687), `_run_tidak/_run_wildcard/_run_freehit` (392/570/624),
helper ownership (`_ownership_tier` 103, `_differential_alts` 124).

### 5.3 `transfer_planner.py` — MILP transfer plan
| Fungsi | Baris | Tujuan |
|---|---|---|
| `build_pool(...)` | 56 | Kandidat top-N per posisi (default 40; 25 bila horizon ≥ 10) |
| `greedy_xi_from_squad(...)` | 81 | Baseline XI tanpa transfer (banding gain) |
| `solve_milp(...)` | 163 | Solver PuLP: kendala FT/hit/budget/formasi/3-per-klub. `free_start` untuk chip |
| `honest_status(...)` | 134 | Label jujur: **Optimal** vs **Feasible** (bukan overclaim) |
| `run_plan(...)` | 589 | Orkestrasi: squad+budget → pool → solve → hasil |

Budget = `value_total` (jumlah harga jual asli) + `bank` — **running-cash model**.

### 5.4 `chip_planner.py` — advisor timing chip
`fetch_chips_used` (62) baca `/entry/{id}/history/` → normalisasi nama chip
(`freehit`→`free_hit`, commit `c4f967d`) → `available_chips` (85) skip yang terpakai.
Evaluasi tiap chip **independen** (`evaluate_all_chips` 262): Bench Boost, Triple
Captain, Free Hit, Wildcard. `chip_rebuild.py` (418) menambah mode rebuild skuad
(Wildcard horizon default 6, Free Hit terkunci horizon 1).

### 5.5 `inference.py` / `multi_gw_forecast.py` — prediksi
| Konsep | Detail |
|---|---|
| 39 fitur | 5 context + 30 rolling/std + 4 fixture (rincian di §8.2); list dinamis `feature_engine.py:335` |
| Rolling/std | `rolling_{3,5}_avg_*` (rata-rata moving 3/5 GW) & `std_avg_*` (deviasi) |
| Anti-leakage | `SHIFT(1)` per pemain-season; drop kolom performa same-GW (`feature_engine.py:5-8`) |
| DGW/BGW | `build_forecast_rows` (157) satu baris per fixture; `groupby.sum` menjumlahkan DGW; BGW = 0 |
| Start-prob | Post-hoc `chance_multiplier` (`inference.py:804`) dari `chance_of_playing_next_round`, hanya GW pertama |
| Availability | `apply_availability_guard` (`multi_gw_forecast.py`) menolkan GW sisa horizon untuk status `i`/`s`/`u`, memakai `news` ("Expected back"/"Suspended until") bila ada tanggalnya |
| Team strength | Fallback ke `teams.csv` musim terakhir bila rating live 0 (`build_live_strength_lookup` 174) |

## 6. Entry point & alur eksekusi

### 6.1 Cara menjalankan (quick start)

```bash
python3 src/fpl_menu.py          # 1=Weekly Report, 2=Wildcard, 3=Free Hit, 4=Keluar
# Weekly Report: tekan Enter semua (default) + jawab free transfers
printf '2\n' | python3 src/weekly_report.py --team-id 8089312 --horizon 6
```

> `weekly_report.py` **menanyakan free transfers via stdin**, bukan flag
> `--free-transfers`. Pipe `printf '2\n'` untuk non-interaktif.

### 6.2 Alur `weekly_report.py` (langkah demi langkah)
1. `load_bootstrap()` → `next_gw` (auto) / `current_gw = next_gw-1` (`main` 1122-1123).
2. Fetch `fixtures` + `element-summary` **sekali** (dipakai bersama pre-flight & prediksi).
3. **Pre-flight fail-fast** (`_preflight` 176): feature-parity (39 kolom) + audit label tim. Skew → abort.
4. `ask_free_transfers()` (`weekly_report.py:236`) — interaktif.
5. `run_prediction()` (single-GW, fresh).
6. `generate_forecast()` (multi-GW, **fresh**, `weekly_report.py:1158`).
7. Basis-check single-GW vs multi-GW (`weekly_report.py:1165`).
8. `_check_fresh_predictions()` (`weekly_report.py:217`) — validasi CSV baru sebelum dipakai.
9. Branch: `_run_tidak` / `_run_wildcard` / `_run_freehit`.
10. `write_export_json()` (dari memori hasil solve, **no re-solve**) + `copy_to_storage`.
11. Ringkasan terminal + dashboard HTML + sync ke storage.

### 6.3 Pipeline training (jarang, hanya saat model berubah)
```bash
python3 src/data_loader.py      # unduh 5 musim → training_data.csv
python3 src/feature_engine.py   # → X_features.csv (39 kolom)
python3 src/model.py            # → models/ridge_model.joblib, lgbm_model.txt
```

## 7. API/endpoint

Semua **FPL API publik** (tanpa login). Base: `https://fantasy.premierleague.com/api`.

### Yang dipakai proyek

| Method | Path | Fungsi | File pemanggil |
|---|---|---|---|
| GET | `/bootstrap-static/` | Master: elements, teams, events, chips, game_settings | `utils.py:43` |
| GET | `/fixtures/` | Jadwal fixture per GW | `inference.py`, `weekly_report.py` |
| GET | `/element-summary/{id}/` | Riwayat per pemain (rolling features + harga beli) | `multi_gw_forecast.py:54`, `utils.py:442` |
| GET | `/entry/{team_id}/` | Info manager, rank | `utils.py:489` |
| GET | `/entry/{team_id}/history/` | Chips terpakai, riwayat GW | `chip_planner.py:64` |
| GET | `/entry/{team_id}/event/{gw}/picks/` | Skuad ter-lock (XI+bench+captain) | `utils.py:490` |
| GET | `/entry/{team_id}/transfers/` | Riwayat transfer → harga beli | `utils.py:435` |

### Belum dipakai (potensi, lihat `/sdcard/fpl/fpl_endpoints_analysis.txt`)

| Method | Path | Fungsi | Catatan |
|---|---|---|---|
| GET | `/event/{gw}/live/` | Poin & stats live per GW | Berguna untuk validasi prediksi vs aktual |
| GET | `/dream-team/{gw}/` | Dream Team resmi FPL | Benchmark lineup |
| GET | `/team/set-piece-notes/` | Catatan set-piece per tim | Enrichment feature (JARANG dipakai) |
| GET | `/leagues-classic/{id}/standings/` | Standings liga | Tidak relevan (tool fokus 1 tim) |
| GET | `/events/`, `/elements/` | Subset dari bootstrap | Redundan |

**PERLU KONFIRMASI**: apakah `bootstrap-static.chips` (untuk periodisasi chip pre/post GW19)
akan dipakai untuk menggantikan logika konservatif di `available_chips` — saat ini
`chips_used` diperlakukan exhausted selamanya begitu dipakai 1× (belum membedakan period).

## 8. Data model & relasi

Tidak ada database SQL. Semua **berkas** (CSV/JSON) + model artifact. Relasi lewat **id numerik**.

### 8.1 Data training (`data/processed/training_data.csv`, 48 kolom)
Satu baris = satu pemain × satu GW × satu musim.
```
element (int) ─┬─ position, team, opponent_team
               ├─ raw perf: minutes, goals_scored, assists, bonus, bps, ict_index,
               │             expected_goals, expected_assists, clean_sheets, ...
               └─ target: total_points
season, round, sample_weight
```

### 8.2 Matriks fitur (`X_features.csv`, **39 kolom** = 5 + 30 + 4)
Rincian terverifikasi dari `X_features.csv`:

| Kelompok | N | Kolom |
|---|---|---|
| Context | 5 | `position`, `opponent_team`, `round`, `value`, `was_home` |
| `rolling_3_avg_*` | 10 | `total_points, minutes, goals_scored, assists, expected_goals, expected_assists, bps, ict_index, clean_sheets, goals_conceded` |
| `rolling_5_avg_*` | 10 | idem 10 sumber di atas |
| `std_avg_*` | 10 | idem 10 sumber di atas |
| Fixture | 4 | `points_vs_rolling3`, `opp_attack_strength`, `opp_defence_strength`, `fixture_difficulty` |

Daftar definitif dibentuk dinamis di `feature_engine.py:335` (semua kolom selain
`total_points, element, season, season_order, sample_weight`) dan diverifikasi
`scripts/verify_feature_parity.py`. Catatan: `opponent_team` = kategorikal
berbasis **id** → tidak transfer bersih ke tim 2026-27 yang di-renumber (lihat §13).

### 8.3 Relasi id
| Entitas | Id | Relasi |
|---|---|---|
| Pemain (`elements`) | `id` | → `element_id` di semua tabel |
| Tim (`teams`) | `id` | → `element.team`, `fixtures.team_home/away` |
| Tim historis | `id` | **TIDAK** sejajar dgn id tim live antar musim → fix by-name (`inference.py:174`) |
| GW (`events`) | `id` | → `fixtures.event` |

### 8.4 Export JSON (`fpl_export_gwN.json`)
Struktur terverifikasi dari `data/processed/fpl_export_gw6.json`:
```json
{
  "meta": { "team_id", "next_gw", "horizon", "free_transfers", ... },
  "squad": [ { "element_id","name","team","position","price_m",
               "ownership_pct","ownership_tier",
               "predicted_points_per_gw":{...},"captain",... } ],  // 15
  "squad_fixtures": [ ... ],
  "transfer_plan": [ { "gw","transfers_out","transfers_in","hit_cost",
                       "n_transfers","ft_used","captain",
                       "captain_ownership_pct","differential_alternatives" } ],
  "chip_timing": [ ... ],
  "all_players": [ { "id","name","team","position","price_m","status",
                     "selected_by_pct","ownership_pct","ownership_tier",
                     "owned","predicted_points_per_gw" } ]  // ~667
}
```
Catatan: `transfer_plan[].gw` tersimpan sebagai string `"gw6"` (pre-existing, fungsional).

## 9. Konfigurasi & environment variables

**Tidak ada env variable** (tidak ada `os.environ`/`getenv` di `src/`). Konfigurasi lewat
CLI flag + konstanta di kode.

| Nama | Fungsi | Wajib? | Default | Sumber |
|---|---|---|---|---|
| `--team-id` | ID tim FPL | praktikal ya | 8089312 | `weekly_report.py:1106` |
| `--horizon` | Jumlah GW ke depan | tidak | 4 (report) / 6 (menu) | `weekly_report.py:1109` |
| `--gw` | Paksa next_gw (re-run GW lama) | tidak | auto-detect | `weekly_report.py:1111` |
| `--squad-override` | Path JSON skuad manual | tidak | None (pakai API) | `weekly_report.py:1107` |
| `--top` | Jumlah baris top picks | tidak | 50 (inference) / 15 (forecast) | `inference.py:935`, `multi_gw_forecast.py:321` |
| `--models` | Path model artifact | tidak | `models/` | `inference.py:937`, `multi_gw_forecast.py:319` |
| `--time-limit` | Batas waktu solver (detik) | tidak | 120 (→300 bila horizon≥10, `transfer_planner.py:39-41`) | `transfer_planner.py:718` |
| `--max-hit-per-gw` | Maks *extra transfer* per GW (1 = maksimal satu hit -4). Kosong = **tanpa batas**: solver membayar hit selama ROI-nya positif | tidak | None (bebas) | `transfer_planner.py` |
| `--free-transfers` | Jumlah FT (CLI planner) | **wajib** di CLI | — (`required=True`) | `transfer_planner.py:714`, `chip_planner.py:570` |
| `DEFAULT_HORIZON` | Konstanta menu | — | 6 | `fpl_menu.py:97` |
| `MIN_HORIZON`/`MAX_HORIZON` | Batas horizon | — | 1/19 | `fpl_menu.py:98-99` |

**Environment eksternal**: Termux butuh `termux-setup-storage` agar `/sdcard/fpl/`
tertulis (`utils.py:148`). Tidak ada API key/token — FPL API publik.

## 10. Setup, run, test, build, deploy

### Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Termux/Proot: jalankan `termux-setup-storage` sekali untuk akses /sdcard.
```

### Run (produksi)
```bash
# Menu interaktif (disarankan)
python3 src/fpl_menu.py

# Weekly report langsung (non-interaktif)
printf '2\n' | python3 src/weekly_report.py --team-id 8089312 --horizon 6

# Komponen individual
python3 src/inference.py --gw 6
python3 src/multi_gw_forecast.py --horizon 8     # default juga 8
python3 src/transfer_planner.py --team-id 8089312 --free-transfers 1 --horizon 4
python3 src/chip_planner.py --team-id 8089312 --free-transfers 1 --horizon 4
python3 src/chip_rebuild.py --mode wildcard --horizon 6
python3 src/chip_rebuild.py --mode freehit
python3 src/squad_analysis.py --team-id 8089312
```

### Test
```bash
python3 -m unittest discover -s tests    # 11 test, harus OK
python3 -m py_compile src/<file>.py      # syntax check per file
```
Test berada di `tests/test_menu_guards.py`: guard horizon 1..19, freehit forbidden
horizon, dan exit-bersih menu (rc 0 tanpa Traceback).

### Verifikasi (parity & integrity) — WAJIB setelah ubah fitur
```bash
python3 scripts/verify_feature_parity.py   # 39 kolom konsisten across 3 producer (exit 0/1)
python3 scripts/verify_sorting.py          # anti-leakage / ordering
python3 src/check_team_mismatches.py       # audit label tim vs live
```

`verify_feature_parity.py` secara default **ONLINE** (fetch bootstrap + fixtures +
element-summary, ~650 pemain, bisa >2 menit) — jalankan `python3 scripts/verify_feature_parity.py --fast`
untuk versi cepat. Script yang sama dipanggil otomatis sebagai pre-flight oleh
`weekly_report.py` (`_preflight`), jadi guardrail tetap aktif walau tidak dijalankan manual.

### Build (model)
```bash
python3 src/data_loader.py && python3 src/feature_engine.py && python3 src/model.py
```

### Backup
```bash
python3 scripts/backup_zip.py              # zip proyek
```

### Deploy
Tidak ada server. "Deploy" = output ke storage internal HP:
`/sdcard/fpl/{dashboard,predictions,top picks,weekly report,json,zip}/`
(di-routing otomatis oleh `copy_to_storage`, `utils.py:99-186`).

## 11. Konvensi kode

| Konvensi | Pola yang dipakai | Contoh |
|---|---|---|
| Bahasa | Fungsi & variabel **`snake_case`**; konstanta `UPPER_SNAKE` | `build_sell_prices`, `DEFAULT_HORIZON` |
| Privat | Helper internal prefiks `_` | `_ask_int`, `_run_tidak` |
| Modul | `snake_case.py` (konsisten) | `multi_gw_forecast.py` |
| Docstring | Semua fungsi publik punya docstring; menjelaskan **kapan dipakai** & Trade-off | `build_sell_prices` |
| Komentar | Bahasa Indonesia, menjelaskan **"kenapa"** (bukan "apa") — sangat dominan | utils.py |
| Numerik | Semua `float` (£m, bukan £0.1m) di sisi solver; konversi tenths saat parse API | `bank/10.0` |
| Print | Bahasa Indonesia; GW format `GW{n}` | `f"GW{gw}"` |
| Reuse | **Jangan tulis ulang pipeline** — reuse modul yang ada | `memory/summary.md` |
| Guard | Fail-fast pre-flight sebelum rekomendasi | `weekly_report.py:176` |
| Honest status | Label solver jujur (`Optimal`/`Feasible`), tidak overclaim | `honest_status` |
| Test | stdlib `unittest`; mock `input()` untuk menu; guard kontrak CLI | `tests/test_menu_guards.py` |
| Idempotensi | `weekly_report` regenerate forecast fresh; tidak bergantung file basi | `weekly_report.py:1158` |
| Blocking API | `subprocess.run` dengan forward `stdin` untuk tool interaktif | `fpl_menu.py:178` |

## 12. Aturan untuk AI agent

### ✅ BOLEH
- Menambah fitur baru **di luar** area terlarang di bawah — dengan menjaga feature parity.
- Memperbaiki bug di `utils.py`, tampilan (`dashboard_style.py`), atau modul non-solver.
- Menambah field baru di `write_export_json` selama struktur tetap kompatibel.
- Menambah unit test di `tests/`, dan fitur di lapisan atas (`chip_planner`, `weekly_report`).
- Menjalankan test & `py_compile` sebelum menyatakan selesai.
- Commit setelah progress solid (pesan singkat & deskriptif, gaya repo).

### ❌ TIDAK BOLEH (area berbahaya)
- **`transfer_planner.solve_milp`** (`transfer_planner.py:163`) — objektif & constraint
  dipakai model plateau. **Jangan diubah** tanpa eksperimen terpisah. Label status
  (`honest_status`) juga tidak boleh di-perversikan.
- **Model 39 fitur** (`feature_engine.py` + `inference.py` + `multi_gw_forecast.py`) —
  sudah plateau. Menambah/mengubah fitur = harus re-train + re-evaluate; keuntungan minimal.
- **Feature parity** — ketiga producer harus menghasilkan 39 kolom identik (nama, urutan,
  dtype, encoding). Script `verify_feature_parity.py` FAIL = pipeline rusak.
- **Bootstrap fresh** — jangan pakai forecast/prediction basi untuk menghasilkan rekomendasi.
  Selalu `generate_forecast()` fresh.
- **Anti-leakage** — jangan bocorkan data GW yang sama ke fitur (rolling harus SHIFT(1)).
- **`fpl_menu.py` logic** — menu hanya pembungkus subprocess; jangan tulis solver di sini.
- **API secret** — tidak ada; jangan tambahkan.

### Aturan khusus workflow
- **Jangan mengklaim "selesai" tanpa angka konkret** dari run nyata (mis. "squad 15, budget 100.4m").
- **Menu 1 = Weekly Report** perlu input interaktif; non-interaktif pakai `printf '2\n' | ...`.
- Test wajib hijau (11/11) sebelum commit.

## 13. Known issues, TODO, technical debt

### Known issues (dari README §Known limitations + temuan)
1. **Team-ID renumbering**: live 2026-27 ID tim tidak sejajar musim historis. Diperbaiki
   via by-name lookup + kalibrasi (`inference.py:174`), TAPI rating 2026-27 masih 0 →
   fallback ke `teams.csv` musim 2025-26 (statis selama horizon).
2. **Chip periodisasi**: `available_chips` (`chip_planner.py:85`) belum membedakan
   period 1/2 (pre/post GW19) — dipakai 1× = dianggap exhausted. Konservatif tapi
   belum akurat untuk period ke-2.
3. **Komentar basi**: `transfer_recommender.py:19-22` masih menyebut harga jual pakai
   `now_cost`, padahal sudah pakai `sell_price_m` (`build_sell_prices`). Misleading —
   belum di-update.
4. **Multi-GW asumsi**: form diasumsikan konstan sepanjang horizon; tidak memodelkan
   cedera/transfer ke depan; harga pemain diasumsikan konstan (tidak ada price rise/fall).
5. **Chip independen**: `chip_planner` mengevaluasi tiap chip sendiri (bukan combinations).
6. **Ridge extrapolation**: nilai poin absolut bisa membesar pada feature out-of-range —
   ensemble dipakai terutama untuk **ranking**, bukan poin terkalibrasi.
7. **Single-GW recommender** `transfer_recommender.py` masih ada (legacy), hanya
   sebagian didokumentasikan; komentar internalnya sudah tidak sinkron (lihat #3).
8. **`colorama` tidak ada di `requirements.txt`**: `src/fpl_menu.py` mengimpor
   `colorama` (`src/fpl_menu.py:30`), sedangkan `requirements.txt` tidak memuatnya —
   jalan hanya karena terpasang di env saat ini. **PERLU KONFIRMASI**: tambahkan
   `colorama==<versi>` ke requirements, atau ganti dengan ANSI escape manual.

### TODO / technical debt
- **Two-stage prediction** (`README.md:558`): model kini meregresi `total_points`
  langsung. Rencana `P(plays) × E(points | plays)` — ekspektasi gain terbesar dibanding
  per-position split. Belum dikerjakan.
- **PERLU KONFIRMASI**: tidak ada file TODO.md atau GitHub Issues di repo
  (tidak ada `.github/`). Backlog resmi = `README.md` §"Next steps yang belum
  dikerjakan" (baris 558). Eksperimen lain (Elo, CBIT, TIER 2/4/5) sudah
  diteliti dan **ditolak** oleh evaluasi test-set — jangan diulang tanpa alasan baru.
- Membersihkan `data/processed/` dari banyak file forecast lama (`forecast_gw*` varian).
- `models_experimental/` — model percobaan tidak dipakai produksi; belum diarsipkan.
- `transfer_recommender.py` legacy — pertimbangkan deprecate.
- **Tidak ada `.gitignore`** dan **38 file `.pyc` ikut ter-track** di git
  (termasuk `scripts/__pycache__/*.cpython-313.pyc`; `.pytest_cache/` ada di root tapi
  belum ter-track). Bersihkan dengan `git rm -r --cached src/__pycache__ scripts/__pycache__`
  lalu tambahkan `.gitignore`.

## 14. Glosarium

| Istilah | Arti |
|---|---|
| **FPL** | Fantasy Premier League |
| **GW** | Gameweek (pekan ke-N) |
| **XI** | Starting eleven (tim starter 11 pemain) |
| **FT** | Free Transfer (transfer gratis) |
| **hit** | Transfer penalty (transfer ke-2+ dalam GW kena penalti) |
| **chip** | Chip khusus: Wildcard, Free Hit, Bench Boost, Triple Captain |
| **Free Hit** | Rebuild skuad 1 GW saja, lalu revert otomatis |
| **Wildcard** | Rebuild skuad permanen (tanpa penalti transfer) |
| **running-cash** | Model budget: tambah harga jual pemain saat ini, bukan harga beli |
| **half-rise rule** | FPL hanya membayar setengah kenaikan harga saat menjual |
| **Optimal vs Feasible** | Status jujur solver: optimum tercapai / hanya solusi layak dalam batas waktu |
| **FPL API** | Endpoint JSON publik, tanpa login |
| **chance_of_playing** | Peluang pemain tampil GW depan (0-100, dari FPL) |
| **feature parity** | Invariant: 3 producer menghasilkan 39 kolom identik |
| **stale / fresh** | Forecast basi = JANGAN dipakai; selalu regenerate tiap run |
| **storage internal** | `/sdcard/fpl/` — tempat output disalin di HP |

## 15. Panduan menambah fitur baru

Ikuti pola yang sudah ada di repo. Contoh: menambah **fitur baru "set-piece"** ke forecast.

### Langkah

1. **Pahami dulu** — baca `README.md` §terkait + fungsi analog. Jangan tulis ulang pipeline.
2. **Tentukan layer**:
   - Model/fitur → `feature_engine.py` (+ train ulang) — **berat, hindari**.
   - Prediksi/forecast → `inference.py` / `multi_gw_forecast.py`.
   - Transfer/lineup → `transfer_planner.py` / `lineup_optimizer.py` (layer solver).
   - Chip → `chip_planner.py` / `chip_rebuild.py`.
   - Output presentasi → `weekly_report.py` (dashboard/export) atau `dashboard_style.py`.
   - UI/menu → `fpl_menu.py` (tinggal subprocess).
3. **Tambah reusable helper di `utils.py`** bila dipakai >1 modul (jangan duplikat).
4. **Jika menambah fitur ML** (jarang & hati-hati):
   - Tambah di `feature_engine.py` (training) **dan** `inference.py` + `multi_gw_forecast.py` (serve) — 39 kolom harus sama.
   - Jalankan `python3 scripts/verify_feature_parity.py` (wajib PASS).
   - Re-train + evaluasi; bandingkan metrik.
5. **Guard & fail-fast** bila output baru bisa salah → tambahkan pre-flight / basis-check.
6. **Test**:
   - Tambah unit test baru di `tests/` (pattern: `unittest`, mock `input()`).
   - Jalankan `python3 -m unittest discover -s tests` (11+ test OK) + `py_compile`.
7. **Verifikasi manual** dengan run nyata & **angka konkret** (mis. "transfer plan 14 row, budget 100.4m").
8. **Dokumentasi**:
   - Update bagian relevan di `README.md`.
   - Update `PROJECT_GUIDE.md` (§5 modul / §13 bila menambah tech debt).
9. **Commit** dengan pesan singkat & gaya repo (mis. `feat: <deskripsi>` / `fix: <deskripsi>`).

### Checklist sebelum commit
- [ ] `python3 -m py_compile src/<file>.py` OK
- [ ] `python3 -m unittest discover -s tests` → OK
- [ ] (Jika ubah fitur) `verify_feature_parity.py` → PASS
- [ ] Run nyata menghasilkan angka konkret yang dilaporkan
- [ ] Tidak ada secret/kredensial di kode
- [ ] Tidak mengubah area terlarang (§12 ❌)

## Cara memperbarui file ini

File ini **dibuat manual** dan harus diperbarui saat:
- Ada modul/fungsi baru di `src/` → update §3 & §5.
- Ada perubahan versi di `requirements.txt` → update §2.
- Ada perubahan entry point / alur → update §6.
- Ada bug/limitasi baru → update §13.
- Ada perubahan aturan agent → update §12.

**Last updated**: 2026-09-28
**Commit saat ditulis**: `81abacc`
