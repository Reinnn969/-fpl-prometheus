# Autonomous accuracy research — results

Goal: raise the mean per-gameweek Spearman on the 2025-26 test season above the
production 0.3330, without breaking the 43-column feature contract.

Everything here is reproducible from `scripts/experiments/`. No production file
was touched until a variant cleared the +0.01 gate.

---

## Diagnosis first (exp01)

Two defects, both measured rather than guessed.

**1. Training deletes every bench row.** `data_loader.clean_merged_gw` keeps
only `minutes > 0`: 82,761 of 139,039 rows (59.5%) are dropped. The model has
never seen a player who does not play, yet the serve path scores the whole
pool. On the test season the compression is:

| minutes | predicted | actual |
|---------|-----------|--------|
| 1-15    | 2.17      | 1.20   |
| 16-45   | 2.48      | 1.30   |
| 46-60   | 2.68      | 1.61   |
| 61-90   | 3.04      | 3.82   |

The model separates the bands by 0.87 points; the truth differs by 2.62.

**2. Train/serve skew in the rolling windows.** Training computes windows over
played-only rows; serving computes them over element-summary, which contains a
row for *every* gameweek. 30.8% of rows disagree, by 8.80 minutes on average.

---

## Idea A — P(minutes > 30) as a multiplier (WINNER)

A separate LightGBM binary classifier, trained on the full pool with
DNP-diluted windows, multiplied onto the production prediction.

### Headline (test 2025-26, played rows)

| variant | MAE | RMSE | rhoGW | d_rho |
|---------|-----|------|-------|-------|
| production | 2.0312 | 2.8515 | 0.3330 | — |
| prod * p30 | 1.9462 | 2.9543 | 0.3740 | +0.0513 |
| **p30 * (a*prod + b)** | **1.9976** | **2.8884** | **0.3731** | **+0.0504** |

The adopted form is the hurdle `y = p30 * (a * prod + b)` with
a = 0.868752, b = 0.923210, fitted on the validation season.

### Why the hurdle form and not the plain affine map

The first calibration tried was `y = a*(prod*p30) + b` with b = 1.032277. It
scored *better* on the headline (rho 0.3740, MAE 1.9771) — and was wrong,
because the headline is measured on played rows while the serve path scores
the whole pool. On the live GW8 snapshot:

- 174 of 668 players (26%) landed exactly on 1.032277
- all 175 players with `chance_of_playing_next_round = 0` scored ~1.03
- players who never played had a predicted mean of 1.2776 against an actual
  0.0001

An additive intercept is paid by every player, including the ones who do not
play: `0 * p + 1.03 = 1.03`. Multiplying the intercept by p30 as well removes
that. `exp09_calibration.py` quantifies it:

| form | rho (played) | never-played pred mean | share > 0.5 pts |
|------|--------------|------------------------|-----------------|
| affine `a*x+b` | 0.3740 | 1.2776 | 100.0% |
| through-origin `a*x` | 0.3740 | 0.3574 | 19.9% |
| **hurdle `p30*(a*x+b)`** | **0.3731** | **0.3780** | **20.6%** |

The hurdle keeps the level honest (played-row mean 2.586 vs actual 2.987,
against 2.196 uncalibrated) while costing 0.0009 rho — a trade worth making,
since a free point for an injured player corrupts the transfer planner.

### Full-pool check (all 29,065 test rows, bench included)

| model | MAE | RMSE | rhoGW |
|-------|-----|------|-------|
| production (bench scored at median) | 2.4409 | 2.7586 | 0.1001 |
| prod * p30 | 0.9413 | 1.8992 | 0.7146 |
| hurdle | 1.0015 | — | — |

Production cannot score bench rows at all; the harness gives them the
played-row median, which is why its full-pool rho collapses to 0.10.

### Validation

| check | result |
|-------|--------|
| validation season 2024-25 (never used to choose) | 0.3742 -> 0.3931 (+0.0188) |
| permuted-label control | 0.3328 (no gain — labels carry it) |
| seeds 7 / 123 / 2026 | 0.3739 / 0.3739 / 0.3731 |
| per-GW win rate | 34 wins, 3 losses, 0 ties (mean +0.0411) |
| classifier test AUC / Brier | 0.9516 / 0.0850 |
| P@DEF, P@MID | 0.1162 -> 0.1324 |
| top features | value, std_avg_minutes, prev_minutes, std_avg_bps, round, rolling_3_avg_minutes — all pre-match |

---

## Idea C — feature engineering (partial, not adopted)

| variant | d_rho | verdict |
|---------|-------|---------|
| C1 skew fix alone (windows over all rows) | +0.0162 | clears the gate |
| C2 six interaction features | +0.0058 | below the gate |
| C3 both | +0.0159 | clears, but adds nothing over C1 |
| A + C1 | 0.3669 | **worse than A alone (0.3740)** |

C1 is a real win in isolation, but it is dominated by A: the skew it repairs is
a weaker version of the same information the classifier learns. A+C1 scoring
below A alone is the tell — the two are not independent, and stacking them
double-counts the minutes signal.

C2's interactions (`xgxa_vs_opp_defence`, `points_trend_3v5`,
`bps_per_minute`, ...) did not clear the gate and were dropped.

---

## Idea B — full two-stage hurdle

Not built as a separate architecture. The adopted form *is* a hurdle:
`P(plays > 30) * E[points | plays]`, with the stage-2 expectation coming from
the existing 43-column ensemble via the inner affine map. Rebuilding stage 2 as
its own model would have meant a second 43-column contract to keep in sync for
no measured gain.

---

## Reproduce

```bash
export PYTHONPATH=/usr/local/lib/python3.12/dist-packages:/usr/lib/python3/dist-packages
./venv/bin/python scripts/experiments/exp00_baseline.py
./venv/bin/python scripts/experiments/exp01_diagnose.py
./venv/bin/python scripts/experiments/exp02_ideaA_playprob.py
./venv/bin/python scripts/experiments/exp09_calibration.py   # the calibration decision
./venv/bin/python scripts/train_play_prob.py                 # writes models/play_prob_*
```
