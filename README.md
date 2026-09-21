# FPL Predictor — ML model to predict per-gameweek FPL points

Predict expected FPL points for the next gameweek using historical data +
the live Fantasy Premier League API.

- **Training data**: 5 historical seasons (2021-22 → 2025-26) from the
  [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League)
  repo.
- **Inference**: live call to the FPL API
  (`bootstrap-static` + `element-summary` + `fixtures`), predicted for the
  next gameweek (auto-detected).
- **Final model**: **Ensemble** (average of tuned LightGBM + Ridge), chosen
  over single models and per-position variants via per-gameweek ranking
  metrics (Spearman & precision@20).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## End-to-end usage

### 1. Train

Downloads the 5 seasons, builds the feature matrix, trains/tunes LightGBM +
Ridge, evaluates on a time-based held-out test set (2025-26), and saves
`models/ridge_model.joblib` and `models/lgbm_model.txt`:

```bash
python src/data_loader.py      # download & merge historical data
python src/feature_engine.py   # build features -> data/processed/X_features.csv
python src/model.py            # train + evaluate (reads X_features.csv)
```

**Feature parity is a build invariant.** `feature_engine.py` builds the
**39-column** training matrix; `inference.py` and `multi_gw_forecast.py` must
reproduce those exact columns (names, order, dtypes, and the same numeric
encodings). This is enforced by `scripts/verify_feature_parity.py`:

```bash
python scripts/verify_feature_parity.py   # PASS / FAIL across the 3 producers
```

When online, it fetches bootstrap + fixtures + every element-summary **once**
and compares the two serve paths **value-for-value for ALL ~650 players** (no
sample); if the network is unreachable it falls back to a small synthetic
cohort and loudly flags that value parity is then sample-only. It has caught
four real train/serve skews (team field, `opp_strength=0`, `team_changed`,
position/GKP encoding). Run it whenever a feature is added, removed, or
renamed — and it is also run **automatically, fail-fast, at the start of any
`weekly_report.py` run**.

`scripts/verify_sorting.py` additionally confirms there is no data leakage /
mis-ordering in the engineered features.

### 2. Predict next gameweek

```bash
python src/inference.py                      # auto-detect next GW, print top 50
python src/inference.py --top 30             # control how many printed
python src/inference.py --gw 5               # force a specific gameweek
python src/inference.py --models /path/to/models
```

Outputs a sorted table of predicted points (ensemble) and saves the full
predictions to `data/processed/predictions_gw<GW>.csv`. Also produces a
standalone offline HTML dashboard (`dashboard_gw<GW>.html`) with sortable /
filterable columns, and copies `predictions`, `top_picks` and the dashboard to
a storage folder (checks `~/storage/shared/fpl`, falls back to `/sdcard/fpl`).

### 3. Analyse your squad

```bash
python src/squad_analysis.py --team-id 8089312   # analysis for a team id
```

Reads a user's locked squad from the public API, checks the starting XI vs.
bench, and prints a predicted-points breakdown (best XI, bench, team totals,
and what a Bench Boost / Free Hit would score). Also prints a quick bench /
squad health warning.

### 4. Transfer recommendations (legacy single-GW)

```bash
python src/transfer_recommender.py --team-id 8089312 \
    --free-transfers 1 [--max-hit 1]
```

> **Superseded.** This is the original single-GW recommender (one sub + XI/captain
> re-optimisation, same position / budget / club constraints). Use the
> **multi-GW MILP transfer planner** in section 7 instead — it optimises
> transfers, XI and captain across the whole horizon with proper FT carry-over
> and hit accounting. Kept for backward-compatibility only.

### 5. Wildcard full-squad rebuild (multi-GW)

```bash
python src/wildcard_optimizer.py --team-id 8089312 --horizon 8
python src/wildcard_optimizer.py --team-id 8089312 --horizon 4 --squad-override data/manual_squad_gw3.json
```

A Wildcard lets you replace all 15 players at once (no per-transfer hit, only
the total budget matters). The optimizer loads the **multi-GW forecast**
(`forecast_gwN_to_gwM.csv`) and solves a single ILP across the full horizon
(default 8 GWs, configurable via `--horizon`): squad is rebuilt once, then
**XI + captain are optimised independently per gameweek** (rotation allowed).
Budget = current squad value + bank.

Key differences from Free Hit (1-GW optimisation):
- Wildcard: squad is **permanent** — the ILP constrains `s[i,t] = s[i,0]`
  for all GWs (no transfers after initial rebuild), but XI/captain vary per GW.
- Free Hit: complete freedom every GW (no continuity constraint).

Output: rebuilt 15-man squad + per-GW starting XI table with captain flag.

### 6. Multi-gameweek forecast (next 8 GWs)

```bash
python src/multi_gw_forecast.py [--horizon 8]   # GWn .. GWn+7
```

Predicts each player's FPL points for the next 8 gameweeks **without
recursion**: form is held fixed (the same rolling / season-to-date features as
the single-GW prediction, built from real history up to just before the next
GW) and only the fixture context varies (`opponent_team`, `was_home`,
`opp_attack_strength`, `opp_defence_strength`, `fixture_difficulty`, `round`).
Blank gameweeks (team has no fixture) score 0; double gameweeks sum each
fixture's prediction separately. Outputs `forecast_gwN_to_gwM.csv` and prints
the top players ranked by `total_8gw` with a per-GW breakdown to reveal
fixture-swing patterns.

### 7. Multi-GW transfer plan (MILP)

```bash
python src/transfer_planner.py --team-id 8089312 \
    --free-transfers 1 --horizon 4 [--max-hit-per-gw 1]
```

Solves the multi-period transfer problem as a Mixed-Integer Linear Program
(PuLP/CBC). For each GW in the horizon it decides which players to
transfer in/out, how to set the starting XI + captain, and tracks free
transfers with proper carry-over (`FT[t+1] = min(5, max(0, FT[t]-TR[t])+1)`)
and `-4` hit accounting. The solver is given a 120-second time limit; if it
finds only a feasible (not proven optimal) solution, the output is clearly
flagged. Candidate pool is pruned to current squad + top-40 per position by
horizon total to keep the problem tractable.

### 8. Chip timing advisor (Fase 4b)

```bash
python src/chip_planner.py --team-id 8089312 --free-transfers 1 --horizon 4
```

Running on top of a Fase 4a transfer plan, it estimates which gameweek each
chip gives the most value over the horizon:

- **Bench Boost** — the GW whose bench has the highest predicted points.
- **Triple Captain** — the GW whose captain has the highest predicted points
  (gain = captain predicted points, since x3 adds +1x over the normal x2).
- **Free Hit** — a one-off full-rebuild IP per GW; gain = (one-off XI+captain)
  vs the plan's XI+captain that GW.
- **Wildcard** — a free full rebuild from that GW to the end of the horizon
  (solved as an IP); gain = remaining-horizon total vs the transfer plan.

Chips already used this season are read from the public entry-history API and
skipped once their current-period quota is exhausted (2026-27: each chip has 2
allocations over 2 periods; early season only the period-1 allocation is live).

### 9. One-command weekly report (weekly_report.py)

```bash
python src/weekly_report.py --team-id 8089312 [--squad-override data/manual_squad_gw3.json] [--horizon 4]
```

The single-entry-point wrapper that bundles the whole weekly flow. It:

0. **Fail-fast pre-flight guardrails** — before anything is recommended it runs
   (a) the **feature-parity regression** over every player (~650, real data —
   `verify_feature_parity.py`, all three producers) and (b) the **team-label
   audit** over every persisted predictions/forecast CSV vs the live API
   (`check_team_mismatches.py`). Any skew aborts the run with a clear error so
   a broken pipeline can never ship a recommendation. The one element-summary
   fetch is shared with the prediction step that follows (no double network).
1. Runs the live inference (predicts every player, saves `predictions_gw<GW>.csv`
   + top picks per position, and re-validates the freshly written CSV's team
   labels before use).
2. **Prompts interactively** (no CLI flag) — after `next_gw` is detected it asks
   *"how many free transfers do you have?"* then *"which chip for this GW?"*
   (`tidak` / `wildcard` / `freehit`, default `tidak`). It asks the user rather
   than auto-detecting chips because the public API is unreliable for
   pre-deadline chip state.
3. Branches on the chip answer:
   - **`tidak`** → squad_analysis + transfer_planner + chip_planner.
   - **`wildcard`** → multi-GW wildcard optimizer across the full horizon
      (rebuilds squad once, XI + captain optimised per GW; skips transfer
      plan and chip timing since wildcard is being played now).
   - **`freehit`** → a Free Hit for the next GW only (one-off full rebuild; the
     squad is unchanged for the following week).
4. `--squad-override` is threaded into every squad-based step (no API squad
   fetch).

Output:

- **a) short terminal ringkasan** — top 5 overall, squad rating + XI predicted
  points, main recommendation (per-GW transfer plan / wildcard / free-hit), and
  chip timing when relevant. It never dumps all ~650 players to the terminal
  (that already lives in the CSV / full dashboard).
- **b) single-page offline mobile-friendly HTML dashboard** at
  `data/processed/weekly_report_gw<GW>.html` with clear sections (Ringkasan
  Squad, Top 10 per position, Rekomendasi, Chip Timing, Catatan & Limitation),
  then copied to the phone's internal storage (same mechanism as `inference.py`).

All logic is reused from the existing modules — no duplicated pipelines. It
requires the multi-GW forecast CSV (from `multi_gw_forecast.py`) to be present,
since transfer / chip / free-hit all read from it.

### Opponent-strength source for 2026-27 (all predictors)

The live 2026-27 API (`bootstrap-static`) exposes only `strength_overall_*`
(~1-5) for each team; `strength_attack_*` and `strength_defence_*` are left at
0 early in the season. But the model was trained on the full 4-digit ratings in
the historical per-season `teams.csv` (`opp_attack_strength` ~910-1400,
`opp_defence_strength` ~990-1400, `fixture_difficulty` ~975-1370). Feeding 0
puts inference out of the model's training range.

To keep the opponent-strength features in range, both `inference.py` and
`multi_gw_forecast.py` therefore fall back to the **most recent historical
season whose `teams.csv` has real (non-zero) attack/defence ratings** — for now
that is 2025-26. Team IDs match. This is a **temporary bridge**: the strength
**source is static across the whole horizon**, and only the per-GW opponent
fixture varies each week. Switch back to live values once the 2026-27 API
populates real attack/defence ratings.

```bash
python src/inference.py --gw 4       # reads strength from last historical teams.csv
python src/multi_gw_forecast.py --horizon 8
```

### Manual squad override (all squad-based scripts)

`squad_analysis.py`, `transfer_planner.py` and `chip_planner.py` normally read
your locked squad from the FPL API. If you have already made manual changes
(transfers / chips) in the app before the deadline passes, pass a manual squad
JSON instead:

```bash
python src/transfer_planner.py --team-id 8089312 --free-transfers 1 \
    --horizon 4 --squad-override data/manual_squad_gw3.json
python src/chip_planner.py --team-id 8089312 --free-transfers 1 \
    --horizon 4 --squad-override data/manual_squad_gw3.json
python src/squad_analysis.py --team-id 8089312 \
    --squad-override data/manual_squad_gw3.json
```

`data/manual_squad_gw3.json` (schema):

```json
{
  "gw": 3,
  "bank": 0.4,
  "captain": "Haaland",
  "vice_captain": "B.Fernandes",
  "starting_xi": ["Raya", "Ajer", "De Cuyper", "Mykolenko", "Egan", "Groß",
                  "Szoboszlai", "B.Fernandes", "Saka", "Haaland", "João Pedro"],
  "bench": ["Button", "Konsa", "Slater", "Wissa"]
}
```

`load_manual_squad()` in `utils.py` returns the **same structure** as the API
picks fetch, so all downstream XI / captain / budget logic is unchanged, while
`--squad-override` skips the API call entirely. Player names match
`bootstrap-static` `web_name` exactly; if a name is missing or ambiguous it
stops with a clear error asking you to use the numeric `element_id` for that
player instead.

### 10. Reproduce experiments

```bash
python scripts/analyze_models.py   # per-position & per-GW breakdown
python scripts/experiments.py      # ensemble + per-position strategy comparison
```

## Anti-leakage guarantees

- **No `player_name`** used as a feature — players joined across datasets by
  numeric element ID only.
- **`xP` dropped** (lookahead bias); rolling & season-to-date features are
  shifted 1 GW per player.
- **Raw same-GW performance columns are excluded** from the feature matrix
  (`LEAKY_COLS`), used strictly to derive lagged rolling / std features.
- **Time-based split** (train 2021-24 / val 2024-25 / test 2025-26) — no
  random shuffle.
- **2026-27 excluded** from training; used only for inference.
- Rolling & std features computed with **chronological `season_order`**
  grouping by element so rolling features carry across seasons while std
  resets per season.
- `value` is the pre-deadline price (safe as a feature).

## Post-hoc live adjustments (chance of playing / set-piece takers)

`chance_of_playing_next_round` and the `*_order` (penalty / direct free-kick)
fields are **live-snapshot only** — they do NOT exist in the historical
per-gameweek `merged_gw.csv` files, so they can never be model features
(adding them would recreate the train/serve skew bug class). They are applied
**post-hoc, after raw ensemble points leave the model, using the live
bootstrap-static snapshot**:

- **Chance of playing (predictions_gwN.csv & the 8-GW forecast):**
  `chance_of_playing_next_round` present and `< 100` multiplies that GW's raw
  predicted points by `chance/100` (`adj_factor` column). `None` or `>= 100`
  → no change. In the multi-GW forecast this applies **only to the next GW**
  (the chance field is only meaningful for the immediate deadline).
- **Set-piece takers (`penalty_taker` / `freekick_taker` columns):** purely
  informational — `1` when `penalties_order` / `direct_freekicks_order == 1`.
  Never a multiplier; use it for manual decisions.
- The dashboard shows `chance%` only when `< 100`, and `PK` / `FK` pills for
  takers. Sorting/default ranking uses the adjusted `predicted_points`.
- These adjustments never touch training, features, or the saved models.

## Evaluation (test set 2025-26, per-gameweek)

| Strategy | MAE | RMSE | Spearman/GW | P@20/GW |
|---|---|---|---|---|
| Ridge-only | 2.039 | 2.863 | 0.311 | 0.197 |
| LightGBM-only | 2.034 | 2.867 | 0.319 | 0.174 |
| **Ensemble (final)** | **2.032** | **2.858** | **0.323** | **0.193** |

*Figures are the current retrained models on the final 39-feature matrix
(time-based held-out 2025-26 test). Per-pos specialists
(`scripts/experiments.py`) historically shaved MAE further on DEF (≈2.02), but
the shipped joint model keeps a single save artifact and a single serving
path.*

The Ensemble wins RMSE & per-GW Spearman and retains strong precision@20.
Spearman & precision@20 are computed per gameweek (global computation across
all weeks is a methodology bug and is avoided).

## TIER 2 experiment: per-position specialists (NOT adopted)

Tested replacing the joint model with four per-position ensembles (Ridge +
LightGBM for GK/DEF/MID/FWD, `scripts/train_position_models.py`), each trained
with the identical pipeline but on its position's rows only and with the
`position` feature dropped (constant). Each position's LightGBM was tuned on
the 2024-25 validation split — evaluation was then done strictly on the
**unseen 2025-26 test set** (`scripts/eval_position_models.py`), never on the
validation used for tuning.

Test-set (2025-26) comparison on the same per-position player pool, precision@K
per-GW mean (GK/FWD k=5, DEF/MID k=10):

| Pos | GLOBAL P@K | PER-POS P@K | Δ P@K | Δ Spearman/GW | Δ MAE |
|---|---|---|---|---|---|
| GK | 0.3405 | 0.3081 | −0.0324 | −0.007 | +0.054 |
| DEF | 0.1784 | 0.1784 | +0.0000 | −0.041 | −0.019 |
| MID | 0.2189 | 0.1973 | −0.0216 | −0.010 | −0.017 |
| FWD | 0.2703 | 0.2865 | +0.0162 | −0.008 | +0.107 |

**Verdict: not adopted.** 0/4 positions had a clear win (criterion: ΔP@K
≥ +0.02 on a majority of positions); per-GW Spearman worsened on *every*
position and the only precision gain (FWD) came with a MAE regression. The
per-position models did well on validation but lost on test — exactly why test-
set evaluation after validation tuning is mandatory. The joint global ensemble
remains the production predictor; the per-position artifacts (`models/ridge_*`
/ `lgbm_*`) and scripts are kept for reference.

Observation from the same eval: pooled cross-position per-GW ranking is weak
(all-rows Spearman/GW ≈ 0.02, P@20/GW ≈ 0.08, identical for both schemes) —
ranking quality lives *within* a position pool, which is how the tools consume
predictions (top-k per position).

## TIER 3 experiment: additive `opp_elo_rating` (NOT adopted)

Upgraded the data source investigation from GitHub `olbauday/FPL-Core-Insights`
(3 seasons: 2024-25, 2025-26 full; 2026-27 only GW1-GW3). Findings:

- The repo's discrete `player_gameweek_stats.csv` matches official `element-summary`
  data row-for-row (verified Haaland / B.Fernandes across GW1-GW3).
- Team & player IDs align with the live API (team id/code, `player_id` == live
  element id), but the stored team Elo only exists for 2024-25 onwards — the repo
  has **no Elo for 2021-22..2023-24** (3 of our 5 training seasons).
- The stored Elo is a **static per-season constant**, not per-match, and its scale
  reflects ClubElo's multi-decade history (end-2025-26 ARS 2064 vs our
  5-season-window ARS ~1923).

Because a direct repo use would leave 3/5 training seasons without the feature,
we computed our **own Elo** over the full 5-season fixture history
(`src/elos.py`, 1,900 matches; snapshot-pre-GW to avoid leakage; calibrated
**only** against the repo's end-2024-25 snapshot — hyperparams chosen for
ranking fit there, score 2025-26 untouched):
baseline 1600, K_est 36, K_new 44 (min 30 games), home adv 60, winner-margin
slope 0.25. The result correlates well with the repo ranking on the reference
end-2025-26 snapshot (Spearman 0.93); MAE ~160 is a level offset from ClubElo's
longer history, not a ranking failure. Calibration script:
`scripts/calibrate_elos.py`.

The aditive feature `opp_elo_rating` (opponent's pre-GW rating, joined on
`(season, round, opponent_team_id)`, 0 rows missing across all 54,792 samples)
was then evaluated strictly on the **unseen 2025-26 test set**
(`scripts/train_with_elo_comparison.py`): both the 39-column baseline and the
40-column variant were retrained identically (same pipeline, same split) and the
only difference is the added column.

Test-set (2025-26) WITHOUT vs WITH `opp_elo_rating`:

| Metric | WITHOUT (39) | WITH Elo (40) | Δ |
|---|---|---|---|
| MAE | 2.0322 | 2.0271 | −0.0051 |
| RMSE | 2.8583 | 2.8581 | −0.0002 |
| Spearman/GW mean | 0.3227 | 0.3230 | +0.0003 |
| P@K/GK (k=5) | 0.3405 | 0.3730 | **+0.0324** |
| P@K/DEF (k=10) | 0.1784 | 0.1730 | −0.0054 |
| P@K/MID (k=10) | 0.2189 | 0.2108 | −0.0081 |
| P@K/FWD (k=5) | 0.2703 | 0.2649 | −0.0054 |

**Verdict: not adopted.** Only GK had a clear precision@K win (+0.0324); the
other three positions were slightly *worse*. Adoption required a clear ≥ +0.02
precision@K improvement on a majority of positions (2/4) — we got 1/4. The
small MAE gain (−0.005) is not decisive enough to outweigh mixed precision.
`src/elos.py`, `scripts/calibrate_elos.py`, and the comparison script are kept
for reference; the production feature set stays the 39-column matrix.

## TIER 4 experiment: additive CBIT with 4-season training (NOT adopted)

Third experiment (after Elo), a user-specified variant to sidestep the
coverage blocker: **move 2024-25 into training**.

- New split (diverges from production ON PURPOSE, only for this experiment):
  train = 2021-22..2023-24 + 2024-25 (GW ≤ 30); internal val = 2024-25
  GW 31-38; **test = 2025-26 untouched** for all validation.
- CBIT coverage in the new 41,101-row training set = **21.3%** (only 2024-25
  rows ≤ GW30 carry it; 2025-26 test rows 100%). Source-consistent join:
  2024-25 granular CBIT from the repo's `playermatchstats` (repo `player_id` ==
  vaastav `element` == FPL element id, verified Saka=17/Bruno=366/Haaland=351/
  Mbeumo=99); 2025-26 from vaastav; a uniform
  `defensive_contribution := cbi + tackles + recoveries` for both seasons.
- 2021-22..2023-24 left NaN (no guess-filling): LightGBM handles natively;
  Ridge gets median imputation plus a separate `cbit_available` 0/1 flag so it
  can tell "true 0" from "data missing", as requested.
- 8 rolling features (rolling 3/5-avg of cbi, tackles, recoveries,
  defensive_contribution; shifted 1-GW like all rolling features) + flag.

Test-set (2025-26), WITH vs WITHOUT CBIT on the *same* new split
(`scripts/experiment_cbit.py`):

| Metric | A: no CBIT | B: +CBIT | Δ |
|---|---|---|---|
| MAE | 2.0315 | 2.0339 | +0.0024 |
| RMSE | 2.8590 | 2.8692 | +0.0102 |
| Spearman/GW mean | 0.3233 | 0.3166 | −0.0067 |
| P@K/GK (k=5) | 0.3622 | 0.3459 | −0.0162 |
| P@K/DEF (k=10) | 0.1784 | 0.1838 | +0.0054 |
| P@K/MID (k=10) | 0.2081 | 0.2027 | −0.0054 |
| P@K/FWD (k=5) | 0.2649 | 0.2757 | +0.0108 |

**Verdict: not adopted.** 0/4 positions reached the clear +0.02 precision@K
bar (DEF +0.0054, FWD +0.0108 marginal; GK −0.0162, MID −0.0054), and MAE/RMSE/
Spearman all regressed slightly. The experiment is kept in
`scripts/experiment_cbit.py` as reference. Production split and the 39-column
feature set are unchanged.

## TIER 5 experiment: adding 2019-20 + 2020-21 to training (NOT adopted)

Fourth experiment: extend training history with the two COVID-era seasons from
vaastav (`data/raw_old/`, downloaded separately — the 5 modern-season raw data
is untouched).

L1 findings (data = `minutes > 0` rows, per season):

- Both seasons exist in vaastav in the same `gws/merged_gw.csv` format.
- Column availability: `ict_index`, `bps`, `value`, `was_home`, opponent/round
  all present. `expected_goals` / `expected_assists` do **not** exist pre-2021-22
  (FPL started recording xG in 2021-22) → the 6 xG-derived feature columns are
  NaN for these rows (Ridge imputes median, LightGBM native handling).
  `position` is absent in 2019-20 merged_gw but derivable from `players_raw.csv`
  (`element_type`). Team strength (opp attack/defence/fixture_difficulty) is
  available for both seasons' `teams.csv`.
- COVID anomaly check (vs 2021-22 / 2022-23 reference): 2019-20 (mean min 70.6,
  rotation 25.2%, pts/GW 2.92, 8-12 matches/GW) and 2020-21 (72.1 / 23.1% /
  3.03, up to 17 matches/GW on packed schedules) are **not anomalous** compared
  with their chronological neighbours. The real regime break is 2022-23
  (full 5-sub rotation era, rotation 24%→31%) — a normal season, not COVID.
- Seasons 2016-17..2018-19 were excluded: they lack `teams.csv` team-strength
  (3 more all-NaN feature columns → 9/39) and are the farthest era from the
  modern distribution.

Experiment (`scripts/experiment_oldschool.py`): old rows built with the *exact*
production `feature_engine` helpers over the old-era sequence; modern rows
(2021-22..2025-26) kept **bit-identical** — adding data only adds rows. Split:
train = 2019-20..2023-24 (78,309 rows), val = 2024-25, test = 2025-26 untouched.

Test-set (2025-26), A = production split vs B = +2019-20/2020-21:

| Metric | A | B | Δ |
|---|---|---|---|
| MAE | 2.0322 | 1.9318 | −0.1004 |
| RMSE | 2.8583 | 2.9329 | +0.0747 |
| Spearman/GW mean | 0.3227 | 0.3334 | +0.0107 |
| P@K/GK (k=5) | 0.3405 | 0.3189 | −0.0216 |
| P@K/DEF (k=10) | 0.1784 | 0.1757 | −0.0027 |
| P@K/MID (k=10) | 0.2189 | 0.1973 | −0.0216 |
| P@K/FWD (k=5) | 0.2703 | 0.2865 | +0.0162 |

**Verdict: not adopted.** 0/4 clear +0.02 precision@K wins (FWD +0.0162
marginal; GK/MID clearly worse). The added data collapsed LightGBM's tuning
into a heavy underfit (val 1-2 trees): test MAE improved because predictions
shrink toward the conditional mean, but RMSE worsened (+0.075) and top-k
per-position ranking degraded — precisely the failure mode MAE cannot see.
Production training set (and validation/test split) is unchanged.

### Diagnosis & corrected re-run (final)

The underfit was diagnosed (`scripts/diagnose_lgbm_7season.py`) and traced to a
**row-population mismatch**, not to LightGBM tuning:

1. **Validation curve**: val MAE genuinely minimized at round 1 (1.7921) and
   rose monotonically — early stopping was *not* misfiring; the data made a
   1-tree model optimal on MAE.
2. **Hyperparameters**: freshly re-tuned for the 7-season set (grid re-runs on
   every call) — not stale 5-season params.
3. **Weights**: negligible role — old-era partial-season share was 0.3% vs
   2.2-2.5% modern (the inactive rows were unweighted, w=1.0).
4. **No feature-scale outliers** (max minutes 90 in every season, ict/bps
   ranges comparable) — the shifted means (y=1.32 vs 2.84) were a population,
   not a scale, effect: vaastav old `merged_gw` carries ~2x rows per season of
   which **41-44% never played that GW** (minutes==0, total_points==0),
   whereas production `data_loader.clean_merged_gw` filters `minutes > 0`
   *before* feature computation (`training_data.csv` has 0.0% inactive rows).

Fix: applied the identical `minutes > 0` filter at the identical position in
`build_old_features` (before rolling/std features), so the old-era population
matches production. 2019-20: 22,560 → 10,614 rows; 2020-21: 24,365 → 10,393
rows; 0.00% minutes==0 after filter. Retrained through the full grid
(`scripts/reexperiment_oldschool_filtered.py`); LightGBM now trains normally
(**157 trees**, chosen lr=0.05/min_data=30/leaves=15) and its validation curve
decreases normally (2.18 at r1 → 1.934 at r120).

Test-set (2025-26), A = production vs B = filtered 7-season train (52,849 rows):

| Metric | A | B | Δ |
|---|---|---|---|
| MAE | 2.0322 | 2.0311 | −0.0011 |
| RMSE | 2.8583 | 2.8587 | +0.0004 |
| Spearman/GW mean | 0.3227 | 0.3245 | +0.0018 |
| P@K/GK (k=5) | 0.3405 | 0.3838 | **+0.0432** (clear) |
| P@K/DEF (k=10) | 0.1784 | 0.1865 | +0.0081 |
| P@K/MID (k=10) | 0.2189 | 0.2000 | −0.0189 |
| P@K/FWD (k=5) | 0.2703 | 0.2649 | −0.0054 |

**Final verdict: not adopted.** With the population correctly matched, the
experiment was run properly (multi-tree model, no underfit) but still yields
only **1/4** clear precision@K wins (GK +0.0432; DEF marginal +0.0081; MID/FWD
slightly worse) and no MAE/RMSE/Spearman lift. Does not meet the ≥2/4 bar —
the "add old seasons" direction is now considered closed. Production training
set untouched.

## Next steps yang belum dikerjakan

- **Two-stage prediction (P(plays) × E(points | plays))**: the current model
  regresses total points directly. A two-part model (probability of playing /
  minutes, then conditional points) would better capture rotation and blanks —
  this is the larger expected gain over per-position splits.
- **External benchmark vs olbauday/FPL-Core-Insights (GitHub)**: evaluate the
  repo's Elo team ratings, CBIT defensive statistics, and discrete per-GW
  features against the current 39-feature matrix / 8-GW forecast. — *Done for
  Elo: investigated (L1), computed our own 5-season Elo, and rejected on strict
  test-set evaluation — see "TIER 3 experiment" above. CBIT: blocked on data
  coverage for 2021-22..2023-24, and a 4-season fallback variant was run and
  rejected — see "CBIT experiment (BLOCKED)" and "TIER 4" below.*

## CBIT experiment (data coverage, first blocked then tried a variant)

CBIT = clearances/blocks/interceptions/tackles, candidates as an additive
defensive feature. **Investigation result (L1):**

- In our vaastav training source, defensive *event* columns only exist in
  **2025-26** (`clearances_blocks_interceptions`, `tackles`, `recoveries`,
  `defensive_contribution`; 100% non-null, sensible per-position distribution:
  DEF mean 1.9, MID 0.6, FWD 0.4, GK 0.3). Seasons 2021-22, 2022-23, 2023-24,
  and 2024-25 have **no** defensive event columns in `merged_gw.csv`.
- Defensive events are physical Opta-sourced data — they cannot be derived
  from goals/assists/conceded that do exist for the early seasons. Using CBIT
  is therefore impossible for 2021-22..2023-24; a 5-season feature (or the
  "train on missing seasons" route that would otherwise avoid the train/serve
  skew) is not constructible from any available source.
- The only way to have CBIT is to train on the 2 seasons where it exists
  (2024-25 granular via the repo's `playermatchstats`, 2025-26 via FPL API),
  at these costs: training rows **54,792 → ~22,457 (−59%)**, rolling 3/5-GW
  pools per position get thin (noisier top-K precision), the 2025-26 season can
  no longer serve as a clean unseen test set, and the 2024-25 vs 2025-26 CBIT
  come from different sources (repo Opta vs FPL API) with possibly different
  taxonomies.

**Decision: not pursued (first pass).** A follow-up 4-season variant that puts 2024-25 into training WAS run — see "TIER 4 experiment" above. The trade-off (59% less data + weakened test-set
integrity + mixed feature source) was judged not worth a feature whose L3
adoption criterion (clear precision@K win on a majority of positions) would be
evaluated on a much weaker hold-out. Nothing was trained or added; the
production feature set remains the 39-column matrix.

## Directory layout

```
src/
  data_loader.py     # download & merge 5 historical seasons
  feature_engine.py  # build 39-col training matrix -> X_features.csv
  model.py           # train/eval, LGBM tuning, save models
  inference.py       # live API inference for next GW + HTML dashboard + storage copy
  squad_analysis.py  # squad starting-XI / bench / totals analysis
  transfer_recommender.py  # legacy single-GW recommender (superseded by transfer_planner)
  wildcard_optimizer.py    # multi-GW full rebuild (ILP, free_start=True)
  multi_gw_forecast.py     # 8-GW forecast (fixed form, varying fixture context)
  transfer_planner.py      # multi-GW transfer plan (MILP, FT/hit tracking)
  chip_planner.py          # chip-timing advisor over the transfer plan
  weekly_report.py         # one-command weeklies + fail-fast pre-flight (parity + team audit)
  check_team_mismatches.py # team-label audit vs live bootstrap (hard-fail on inference outputs)
  utils.py           # FPL API helpers, metrics, squad fetch, prediction loaders, manual squad loader
scripts/
  verify_sorting.py  # leakage / ordering check
  verify_feature_parity.py  # 39-col parity across all 3 producers (online: every player; offline: synthetic fallback)
  analyze_models.py  # per-position & per-GW analysis
  experiments.py     # ensemble & per-position strategy comparison
  train_position_models.py  # TIER 2: per-position Ridge+LGBM (8 artifacts, see below)
  eval_position_models.py   # TIER 2: test-set global vs per-position comparison
models/              # trained artifacts (global; *_gk/*_def/*_mid/*_fwd kept from TIER 2, not adopted)
data/processed/      # engineered features + predictions + dashboards
data/manual_squad_gw3.json  # manual squad override for the squad-based scripts
```

## Known limitations

- **Transfer sale price** is now reconstructed accurately per player: the
  public API does not expose a sell price directly, so `utils.build_sell_prices`
  rebuilds each player's buy price (from `entry/<id>/transfers`, falling back
  to the round-1 price from `element-summary/<id>/` for GW1-held players) and
  applies the official half-rise rule (`sell = paid + floor((now-paid)/2)`).
  Verified against the `element_out_cost` FPL recorded on real transfers
  (13/14 exact; the latter a same-window price-change timing edge) and against
  the reported team value (±0.1m). Squad-based tools therefore budget with real
  selling power instead of a flat 0.3m safety margin. The only remaining gap is
  price drift between report generation and execution.
- The transfer recommender uses a single-gameweek horizon (next GW only), not
  a multi-week fixture swing.
- The recommender analyses the locked squad; pending (not-yet-locked) manual
  transfers are not exposed by the public API and are intentionally not
  modelled — re-run after lineups lock.
- **Multi-GW transfer plan** uses the same single-GW-ahead prediction
  (limitation of Fase 3) applied across a rolling horizon. Prices are assumed
  constant (no price rise/fall modelled), and chip options (Wildcard, Free
  Hit, Bench Boost) are not included — this is a Fase 4b extension. The
  solver is given 120 seconds; if only a feasible (not optimal) solution is
  found, the output is clearly flagged.
- **Chip timing** evaluates each chip **independently** (assumes no other chip
  is used at the same GW). Only one chip can be active per GW, and choosing one
  chip changes the optimal timing of the others — so the table is a decision
  aid, not an automatic final answer. Gains are based on predicted points.
- **Multi-GW forecast** assumes **form stays constant** across the full 8-GW
  horizon: it does not account for future injuries, transfers, or starting-XI
  changes, and it does not recurse (this week's simulated results never feed
  back into next week's features). Accuracy degrades the further ahead we look.
  It also ignores that some fixtures may later be rescheduled (blanks/doubles
  beyond the schedule already published are not anticipated).
- **Wildcard** optimisation uses the multi-GW forecast (default 8 GWs) and
  solves a single ILP: squad is rebuilt once, XI + captain are optimised per GW.
  The 40-best-per-position pool keeps the solver tractable. Accuracy degrades
  for later GWs (same limitation as the multi-GW forecast).

- Live 2026-27 API renumbered team IDs vs. the historical seasons, so the
  numeric `opponent_team` categorical feature does not transfer cleanly to
  new teams / renumbered IDs; the dominant drivers (value, fixture difficulty,
  rolling form, opponent strength) come from the live data and remain
  consistent.
- **2026-27 rating fallback**: because the live API leaves `strength_attack_*`
  / `strength_defence_*` at 0 early in the season, opponent-strength features
  (`opp_attack_strength`, `opp_defence_strength`, `fixture_difficulty`) are
  taken from the last historical `teams.csv` with real ratings (currently
  2025-26). That source is **static across the 8-GW forecast** — only the
  opponent fixture changes per week — so real 2026-27 team-strength shifts
  between seasons are not yet reflected. This avoids feeding the model 0, but
  is an approximation until the 2026-27 ratings populate.
- Absolute predicted point values can be inflated on out-of-range feature
  values (linear Ridge extrapolation); the ensemble is used primarily for
  **ranking** players by expected points, not for calibrated point totals.
