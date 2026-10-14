# PROJECT_KNOWLEDGE.md

Ringkasan arsitektur folder proyek **fpl-predictor** — sistem prediksi Fantasy Premier League berbasis Python (LightGBM + Ridge regression per posisi).

## Struktur Root

```
fpl-predictor/
├── PROJECT_GUIDE.md        # Panduan proyek (detail, ~29 KB)
├── PROJECT_KNOWLEDGE.md    # Dokumen ini
├── README.md               # Dokumentasi utama (~35 KB)
├── requirements.txt        # Dependensi (numpy 1.26.4, scipy 1.13.1, dll.)
├── data/                   # Data mentah, olahan, eksperimental
├── models/                 # Model produksi
├── models_experimental/    # Artefak model eksperimental
├── scripts/                # Skrip training, evaluasi, eksperimen
├── src/                    # Modul inti aplikasi
├── src_bak_20261010_075742/ # Backup src (2026-10-10)
└── tests/                  # Test (test_menu_guards.py)
```

## Data Pipeline

```
data/raw_old/ (2016-17 s/d 2020-21)  ─┐
                                      ├─→ data/processed/ → model training → models/
data/raw/    (2021-22 s/d 2025-26)  ─┘
```

### `data/raw/` & `data/raw_old/`
- 5 musim masing-masing (total 10 musim historis 2016-17 s/d 2025-26).
- `raw_old/`: 2016-17, 2017-18, 2018-19, 2019-20, 2020-21.
- `raw/`: 2021-22, 2022-23, 2023-24, 2024-25, 2025-26.

### `data/processed/` (48 file)
Output pipeline & artefak per-GW:

| Pola file | Peran |
|---|---|
| `X_features.csv`, `y_target.csv`, `sample_weights.csv` | Dataset training (fitur, target, bobot) |
| `training_data.csv`, `metadata.csv` | Data gabungan + metadata |
| `fixtures_all.csv`, `teams_strength.csv` | Jadwal & kekuatan tim |
| `predictions_gw{N}.csv` | Prediksi per GW (varian `_BEFORE`, `_WITH_TC` untuk skenario chip) |
| `top_picks_gw{N}.csv` | Pilihan teratas per GW |
| `forecast_gw{A}_to_gw{B}.csv` | Proyeksi multi-GW (horizon bervariasi: 3→7, 4→19, dst.) |
| `dashboard_gw{N}.html` | Dashboard visual per GW |
| `weekly_report_gw{N}.html` | Laporan mingguan |
| `fpl_export_gw{N}.json` | Export JSON (integrasi FPL) |
| `per_gw_comparison.csv`, `gw6_presser_addendum.html` | Analisis perbandingan & tambahan |
| `predictions_gw3_BEFORE.csv`, `*_WITH_TC.csv` | Baseline vs skenario Triple Captain |

### `data/experimental/`
~49 file — hasil eksperimen (bukan jalur produksi).

## Models

### `models/` (10 file produksi — per posisi, 2 algoritma)
```
lgbm_gk.txt    lgbm_def.txt    lgbm_mid.txt    lgbm_fwd.txt    lgbm_model.txt
ridge_gk.joblib ridge_def.joblib ridge_mid.joblib ridge_fwd.joblib ridge_model.joblib
```
- 4 model per posisi (GK/DEF/MID/FWD) × LightGBM + Ridge, plus model gabungan (`*_model`).

### `models_experimental/` (17 artefak)
Eksperimen berlapis, bukan produksi:
- `ci_*` — confidence interval (lgbm, ridge, meta.json)
- `s2_*` — isotonic calibration (isotonic, linear.npz, tweedie_lgbm, meta)
- `s3_*` — varian s3 (lgbm, ridge, meta)
- two-stage: `stage1_plays{0,30}.txt`, `stage2a_*`, `stage2b_*`, `two_stage_meta.json`

## Scripts (`scripts/`)

### Skrip utama (15)
| Skrip | Peran |
|---|---|
| `train_position_models.py` | Training model per posisi (jalur produksi) |
| `eval_position_models.py` | Evaluasi model |
| `calibrate_elos.py` | Kalibrasi Elo tim |
| `train_with_elo_comparison.py` | Bandingkan fitur Elo |
| `tune_ensemble_weight.py` | Tuning bobot ensemble |
| `analyze_models.py`, `diagnose_lgbm_7season.py` | Analisis/diagnosa model |
| `verify_feature_parity.py`, `verify_sorting.py` | Verifikasi paritas fitur & sorting |
| `experiment_cbit.py`, `experiment_oldschool.py`, `experiments.py`, `reexperiment_oldschool_filtered.py` | Eksperimen |
| `backup_zip.py` | Backup arsip |

### `scripts/core_insights/` (7 skrip eksperimen)
- `experiment_ci.py`, `experiment_s2.py`, `experiment_s3.py`, `experiment_two_stage.py`
- `horizon_compare.py`, `pool_cutoff.py`, `timing_plateau.py`
- `diagnose_transfer_milp.py`

## Source Modules (`src/`, 20 modul)

### Inti prediksi & laporan
| Modul | Peran |
|---|---|
| `fpl_menu.py` | Menu interaktif CLI (entry point user) |
| `inference.py` | Inferensi prediksi poin |
| `multi_gw_forecast.py` | Proyeksi multi-gameweek |
| `chip_planner.py` | Perencanaan chip (WC/TC/BB/FH) |
| `transfer_recommender.py` | Rekomendasi transfer |
| `weekly_report.py` | Generator laporan mingguan (HTML) |
| `dashboard_style.py` | Styling dashboard HTML |
| `utils.py` | Utilitas bersama |

### Modul pendukung / lebih baru
| Modul | Peran |
|---|---|
| `data_loader.py` | Muat data FPL |
| `feature_engine.py` | Rekayasa fitur |
| `elos.py` | Hitung Elo tim |
| `model.py` | Definisi/model wrapper |
| `squad_analysis.py` | Analisis skuad |
| `lineup_optimizer.py` | Optimasi lineup |
| `transfer_planner.py` | Perencanaan transfer |
| `wildcard_optimizer.py` | Optimasi wildcard |
| `chip_rebuild.py` | Rebuild status chip |
| `check_team_mismatches.py` | Cek ketidakcocokan tim |
| `next-gw-summary.py` | Ringkasan GW berikutnya |
| `__init__.py` | Package marker |

### Backup
- `src_bak_20261010_075742/` — salinan penuh `src/` per 2026-10-10 (rollback bila refactor gagal).

## Tests
- `tests/test_menu_guards.py` — guard behaviour menu.

## Alur Kerja Tipikal

1. **Training**: `scripts/train_position_models.py` → baca `data/raw*` + `data/processed/X_features.csv` → tulis `models/lgbm_*.txt` + `ridge_*.joblib`.
2. **Mingguan**: `src/fpl_menu.py` (menu) → `inference.py` → `predictions_gw{N}.csv` + `top_picks_gw{N}.csv`.
3. **Perencanaan**: `multi_gw_forecast.py` → `forecast_gw{A}_to_gw{B}.csv`; `chip_planner.py` / `transfer_recommender.py` → rekomendasi.
4. **Pelaporan**: `weekly_report.py` → `weekly_report_gw{N}.html`; `dashboard_style.py` → `dashboard_gw{N}.html`.
5. **Eksperimen**: `scripts/experiments.py` + `scripts/core_insights/*` → `models_experimental/` (tidak mengganggu produksi).

## Catatan
- Posisi model: GK, DEF, MID, FWD — dua algoritma (LightGBM, Ridge) dipakai paralel.
- Varian `_BEFORE` / `_WITH_TC` pada predictions & forecast = perbandingan skenario chip.
- Backup src dan `src_bak_*` menunjukkan refactor aktif berlangsung; modul `src/` lebih baru (`data_loader`, `elos`, `feature_engine`, `lineup_optimizer`, dst.) kemungkinan hasil modularisasi dari modul inti lama.
