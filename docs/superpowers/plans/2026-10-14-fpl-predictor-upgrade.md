# FPL Predictor Advanced Upgrade Implementation Plan

**Goal:** Implement transfer velocity feature, xM overrides with `data/overrides.json`, a press conference parser for updating overrides, and run the GW7 update.

**Architecture:** 
1. **Feature Engine (`src/feature_engine.py`)**: Add `transfer_velocity = transfers_out / (transfers_in + 1.0)` and register it in `get_feature_columns()`.
2. **Inference (`src/inference.py`)**: Load `data/overrides.json` and scale final prediction scores by `xM / 90.0` for matching players.
3. **Press Conference Parser (`src/press_conference_parser.py`)**: Script to parse text and update `data/overrides.json`.
4. **Maintenance & Testing**: Commit working tree and run `python3 src/weekly_report.py`.

**Tech Stack:** Python, Pandas, NumPy, JSON.

---

### Task 1: Transfer Velocity & Feature Columns

**Files:**
- Modify: `src/feature_engine.py`
- Modify: `src/inference.py`

- [ ] **Step 1: Add `transfer_velocity` to `src/feature_engine.py`**
In `_compute_differential_features` or a new function, compute `transfer_velocity = transfers_out / (transfers_in + 1.0)`. Note: we need `transfers_in` and `transfers_out` from raw data before they are dropped. Wait, `DROP_COLS` currently drops `transfers_balance, transfers_in, transfers_out`. We must KEEP them in raw data or use them before dropping!
Let's check `src/feature_engine.py`: `DROP_COLS` has `transfers_balance, transfers_in, transfers_out`. We should REMOVE `transfers_in` and `transfers_out` from `DROP_COLS` so they are available for feature engineering.

- [ ] **Step 2: Update `get_feature_columns()` in `src/inference.py`**
Add `"transfer_velocity"` to the returned list.

### Task 2: System Override & Expected Minutes

**Files:**
- Create: `data/overrides.json`
- Modify: `src/inference.py`

- [ ] **Step 1: Create `data/overrides.json`**
```json
{
  "szoboszlai": {"xM": 0, "status": "injured"},
  "haaland": {"xM": 90, "status": "fit"}
}
```

- [ ] **Step 2: Modify `src/inference.py` to apply `xM / 90.0` scaling**
In `run_prediction`, load `data/overrides.json`. For each player, if their name (lowercase/normalized) matches an override, multiply `predicted_points` by `xM / 90.0`.

### Task 3: Press Conference Parser

**Files:**
- Create: `src/press_conference_parser.py`

- [ ] **Step 1: Implement `src/press_conference_parser.py`**
A script that takes text input (or reads from stdin/file), uses an LLM prompt (or basic keyword/regex parsing if no LLM API is explicitly configured, but prompt says "menggunakan LLM API/prompt") to extract player status and expected minutes, and updates `data/overrides.json`.

### Task 4: Git Commit & Weekly Report

**Files:**
- Run commands via Bash.

- [ ] **Step 1: Commit working tree**
`git add . && git commit -m "feat: transfer velocity, xM overrides, press conference parser, and GW7 update"`

- [ ] **Step 2: Run weekly report**
`python3 src/weekly_report.py`
