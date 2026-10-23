<div align="center">

# 🔮 FPL PROMETHEUS
### Advanced Fantasy Premier League Intelligence & Machine Learning Optimizer

[![Python Version](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![Status](https://img.shields.io/badge/status-active%20%7C%20production-success.svg)](https://github.com/Reinnn969/-fpl-prometheus)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

*An elite, mathematically rigorous FPL decision support system combining LightGBM + Ridge ensemble models, Opta tactical metrics (PPDA, Field Tilt, Expected Threat), multi-gameweek MILP squad planning, and dynamic fixture difficulty adjustments.*

[English Overview](#-project-overview) • [Ringkasan Bahasa Indonesia](#-ringkasan-dalam-bahasa-indonesia) • [Features](#-key-features) • [Setup](#-installation--setup) • [Documentation](#-project-structure)

</div>

---

## 🚀 Project Overview

**FPL Prometheus** is an advanced decision-support and machine learning framework designed to maximize Fantasy Premier League (FPL) rank. Unlike naive stat counters, Prometheus unifies historical deep-season regression (5+ historical seasons) with live FPL API telemetry and **Opta tactical feeds** (`theanalyst.com`) to evaluate player expected returns across multi-gameweek horizons.

---

## 📊 Key Features / Fitur Utama

- **🧠 Ensemble Machine Learning Model**: Tuned LightGBM and Ridge regression models evaluated via rigorous time-based held-out test splits (Spearman rank correlation and Precision@K optimization).
- **📡 Opta Tactical Data Integration**: Real-time tournament statistics ingestion (`src/opta_feed.py`) extracting PPDA, Field Tilt, expected goals (xG), and expected assists (xA) with fuzzy name resolution.
- **📈 Dynamic Fixture Difficulty**: Upgrades early-season static FPL ratings using robust historical strength tables (`src/opta_strength.py`) and weekly snapshot logging (`src/opta_snapshots.py`).
- **⚙️ Multi-GW MILP Transfer Planning**: Mixed-Integer Linear Programming via PuLP/CBC (`src/transfer_planner.py`) to optimize transfers, starting XI, captaincy, free transfer carry-overs, and `-4` hits across 4 to 16 gameweeks.
- **🛡️ 43-Column Feature Parity Guarantee**: Enforced strict runtime parity between training, inference, and multi-GW forecasting via automated regression testing (`scripts/verify_feature_parity.py`).

---

## 📁 Project Structure Overview

```text
src/
├── data_loader.py        # Historical multi-season dataset merger
├── feature_engine.py     # 43-column engineering & chronological rolling stats
├── model.py              # Ensemble training, LightGBM tuning, and evaluation
├── inference.py          # Live API inference, HTML dashboard generation, & storage sync
├── multi_gw_forecast.py  # Non-recursive multi-GW fixture swing prediction (8-19 GWs)
├── transfer_planner.py   # Multi-GW Mixed-Integer Linear Programming (PuLP/CBC)
├── wildcard_optimizer.py # Multi-GW full squad rebuild (ILP)
├── chip_planner.py       # Advanced chip timing advisor (BB, TC, FH, WC)
├── weekly_report.py      # One-command weekly pipeline with fail-fast parity checks
├── opta_feed.py          # Opta tournament stats & tactical metrics ingestion
├── opta_strength.py      # Dynamic fixture difficulty adjustment engine
├── opta_snapshots.py     # Weekly snapshot logger & post-GW outcome recorder
├── play_prob.py          # Stage-1 hurdle: P(minutes>30) multiplier on the ensemble
└── utils.py              # FPL API helpers, accurate sell-price calculations, & squad loaders

scripts/
├── verify_feature_parity.py # Fail-fast 43-column parity checker
├── verify_sorting.py        # Chronological leakage & ordering auditor
├── train_play_prob.py       # Trains the stage-1 classifier + calibration
├── experiments/             # Accuracy research harness & experiments
└── analyze_models.py        # Per-position & per-GW diagnostics

models/                      # Trained global ensemble checkpoints (LightGBM & Ridge)
data/processed/              # Engineered features, predictions, and offline HTML dashboards
```

---

## 🛠️ Installation & Setup Guide

### Prerequisites
- Python 3.12 or higher
- `pip` and `python3-venv`

### Step 1: Clone and Setup Virtual Environment
```bash
git clone https://github.com/Reinnn969/-fpl-prometheus.git
cd -fpl-prometheus

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 2: Run Feature Parity & Verification
```bash
python scripts/verify_feature_parity.py
python scripts/verify_sorting.py
```

### Step 3: Run Live Inference & Weekly Report
```bash
# Generate next-GW predictions and mobile-friendly offline dashboard
python src/inference.py

# Run the complete one-command weekly workflow (parity checks + transfer plan + chip advice)
python src/weekly_report.py --team-id 8089312 --horizon 4
```

---

## 🇮🇩 Ringkasan dalam Bahasa Indonesia

**FPL Prometheus** adalah sistem prediktif dan optimasi tim Fantasy Premier League berbasis Machine Learning tingkat lanjut.

### Fitur Utama:
1. **Model Ensemble (LightGBM + Ridge)**: Menggabungkan regresi linier berbobot dan gradient boosting untuk menghasilkan prediksi poin yang stabil.
2. **Integrasi Opta & The Analyst**: Menarik metrik lanjutan seperti PPDA, Field Tilt, dan expected metrics untuk membedah performa taktik tim.
3. **Perencanaan Transfer MILP**: Menggunakan solver PuLP/CBC untuk merencanakan transfer optimal, manajemen *Free Transfer*, dan kalkulasi *hit* (-4) secara matematis dalam horizon 4 hingga 16 gameweek.
4. **Validasi Paritas Otomatis**: Memastikan 43 kolom fitur konsisten secara mutlak antara data latih, inferensi live, dan peramalan multi-GW.

### Panduan Singkat (Termux / Linux):
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 src/weekly_report.py --team-id <YOUR_TEAM_ID>
```

---

## 📈 Roadmap & Future Development

- [x] **Phase 1-3**: Core historical pipeline, LightGBM/Ridge ensemble, and single-GW prediction dashboard.
- [x] **Phase 4a-4b**: Multi-GW MILP transfer planner, accurate FPL sell-price reconstruction, and chip timing advisor.
- [x] **Opta Tactical Integration**: Real-time ingestion of Opta match stats, PPDA, Field Tilt, and automated weekly snapshot logging.
- [x] **Two-Stage Hurdle Model**: Decoupling probability of playing ($P(\text{plays})$) from conditional points ($E(\text{points} \mid \text{plays})$) for enhanced rotation resilience. Shipped as `src/play_prob.py`: a LightGBM classifier on `P(minutes > 30)` multiplying the 43-column ensemble, `y = p30 * (a * prod + b)`. Test-season Spearman 0.3330 → 0.3731 (+0.0504), MAE 2.0312 → 1.9976. The 43-column regression contract is untouched; stage 1 adds five minutes-history columns built from element-summary. See `docs/ACCURACY_RESEARCH.md`.
- [ ] **Player-Level Opta Retraining**: Full model retraining incorporating accumulated historical player Opta snapshots as they build up over the season.

---

## 🤖 Generated with Claude Code

🤖 Generated with [Claude Code](https://claude.com/claude-code)
Co-Authored-By: Claude Code <noreply@anthropic.com>
