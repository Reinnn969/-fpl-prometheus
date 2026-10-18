# PROJECT_CONTEXT.md

> **Generated from repository state on 2026-10-18. Verify before relying on critical details.**
>
> This file is an onboarding context document for AI coding agents. It describes the repository
> `fpl-predictor` (remote: `https://github.com/Reinnn969/-fpl-prometheus.git`, product name
> "🔮 FPL PROMETHEUS", branch `main`, 35 commits at time of writing).
>
> Facts are stated from repository evidence. Anything derived rather than directly observed is
> marked `Inferred:`. Anything that could not be determined from the repository is marked
> `TODO: verify` with what needs checking. No secrets, tokens, credentials, private URLs, or
> personal data are included; environment variables are listed by name only.

---

## 0. Document Purpose

Give any AI coding agent that receives **only this file** enough context to work safely in this
repository: what it is, how it is structured, how to run and test it, what rules govern changes,
and what is known to be broken, stale, or unfinished.

It is a context document, not marketing. It is not a substitute for reading the code.

Companion documents already in the repo (all pre-existing, none authoritative over the code):

| File | Language | Status |
|---|---|---|
| `README.md` | English + Indonesian | Current; authoritative for install/usage |
| `PROJECT_GUIDE.md` | Indonesian | **STALE** — several claims contradicted by the code (see §20) |
| `PROJECT_KNOWLEDGE.md` | Indonesian | **PARTLY STALE** — describes a directory that no longer exists |
| `docs/superpowers/plans/*.md` | English | Historical implementation plans, not descriptions of current state |

---

## 1. Executive Summary

FPL Prometheus is a **single-user decision-support system for Fantasy Premier League (FPL)**. It
predicts per-player FPL points, then uses mixed-integer linear programming to plan transfers,
lineups, captaincy, and chips over a multi-gameweek horizon.

Shape of the thing:

- **Not a service.** No web server, no database, no daemon. It is a set of Python scripts run by
  hand, producing CSV/JSON/HTML artifacts.
- **One primary entry point:** `src/weekly_report.py`, which runs parity checks, generates a fresh
  multi-GW forecast, solves the transfer MILP, prints a terminal report, and writes an offline HTML
  dashboard.
- **The central engineering invariant** is **43-column feature parity**: the same 43 engineered
  features must be produced by the training path, the single-GW inference path, and the multi-GW
  forecast path. This is enforced by code and by `scripts/verify_feature_parity.py`, and is
  re-checked as a fail-fast pre-flight inside `weekly_report.py`.
- **ML:** a LightGBM + Ridge ensemble, trained on a time-based split of historical seasons, with
  per-position model variants alongside global ones.
- **Optimization:** PuLP/CBC MILPs through one shared constructor, `optimizer_engine.cbc_solver`.
- **Deployment** is a file copy to an Android/Termux shared-storage directory. There is no CI, no
  container, no server, no observability stack.

---

## 2. Project Identity

| Field | Value | Evidence |
|---|---|---|
| Repository directory | `/root/fpl-predictor` | Environment |
| Product name | FPL Prometheus ("🔮 FPL PROMETHEUS") | `README.md:3` |
| Git remote | `https://github.com/Reinnn969/-fpl-prometheus.git` | Environment |
| Default branch | `main` | Environment |
| Commit count | 26 | `git log --oneline \| wc -l` |
| License (claimed) | MIT (badge only) | `README.md:8` |
| License (actual file) | `TODO: verify` — no `LICENSE` file was found in the repository root listing | `ls -1` root |
| Language | Python (100%) | Repo contents |
| Documented Python | 3.12 or higher | `README.md:6`, `README.md:66` |
| Runtime environment | Termux / Proot Ubuntu on Android | `README.md:107`, storage routing in `src/utils.py` |
| Intended audience | The repository owner, personally | `--team-id 8089312` is a hardcoded default throughout |

`Inferred:` This is a **personal tool**, not a product. Defaults are the owner's own FPL team ID,
output paths include `/sdcard/`, and there is no multi-user or auth concern anywhere in the code.
Treat "users" in §5 accordingly.

---

## 3. What This Project Is and Is Not

### Is

- A **predictor**: estimates per-player FPL points per gameweek from historical and live data.
- An **optimizer**: solves MILP problems for transfers, starting XI, captaincy, and chips.
- An **artifact generator**: writes CSVs, a JSON export, an offline HTML dashboard, and a weekly
  report HTML.
- A **research scratchpad**: `scripts/` and `src/backtest.py` hold experiments (Elo, CBIT, old-school
  baselines, position models) that are not part of the production path.
- **Single-machine, single-user, run-on-demand.**

### Is Not

- Not a web service, API, bot, or scheduler. Nothing runs unattended.
- Not a real-time system. It is run around a gameweek deadline.
- Not a multi-user product. No accounts, no tenancy, no auth.
- Not tested in CI. Tests exist but nothing runs them automatically.
- Not deployable to a cloud host as-is. "Deployment" is a file copy to phone storage.
- Not a betting or gambling system. It plans FPL squad moves only.

---

## 4. Problem Statement and Goals

**Problem.** FPL rewards picking a 15-player squad, a starting XI, a captain, and timed chips over
38 gameweeks. Doing this well requires forecasting player returns under changing fixtures, prices,
form, and minutes risk — far more than a human can hold in their head across a 4–16 GW horizon.

**Goal (from `README.md:20`).** "An advanced decision-support and machine learning framework
designed to maximize Fantasy Premier League (FPL) rank."

**Stated objectives, evidenced:**

1. Predict per-player points with a tuned ensemble, evaluated by Spearman rank correlation and
   Precision@K on a held-out season (`README.md:26`).
2. Keep predictions leakage-free: only features knowable *before* a match starts
   (`src/feature_engine.py` docstring).
3. Guarantee train/serve/forecast feature parity so a model never sees a schema it was not trained on
   (`README.md:30`).
4. Produce an actionable multi-GW transfer plan accounting for free-transfer carry-over, `-4` hits,
   budget/sell prices, max-3-per-club, and formation rules (`src/transfer_planner.py:1-17`).
5. Advise chip timing (Bench Boost, Triple Captain, Free Hit, Wildcard) across two chip periods
   (`src/chip_planner.py`).
6. Enrich team-strength ratings with Opta tactical data when the feed is reachable
   (`src/opta_strength.py`).

**Explicit non-goals (evidenced by absence):**

- No live match prediction, no in-play modeling.
- No multi-user or sharing features.
- No trained-on-Opta model yet — stated as a future roadmap item (`README.md:123`) and structurally
  prevented today (`src/opta_feed.py` docstring).
- No automated execution against the FPL API — the system advises; the human acts in the app.

**Success criteria.** `TODO: verify` — the repo has no written target metric, no threshold, and no
acceptance test for prediction quality. `scripts/evaluate_accuracy.py` computes metrics but no
committed number is asserted as "good". Check with the owner what MAE/Spearman/Precision@K values
would count as success.

---

## 5. Target Users and Use Cases

| User | Use case |
|---|---|
| A single FPL manager (the repo owner) | Run the weekly pipeline before a deadline and apply the recommended transfers |
| The same person, exploring | Run `src/chip_planner.py` or `src/wildcard_optimizer.py` to evaluate a one-off decision |
| An AI coding agent | Modify features, models, or solver constraints; extend the pipeline; fix defects |

**Use cases, concretely:**

1. **Weekly decision cycle** — run `src/weekly_report.py`, read the terminal summary, execute the
   transfers in the FPL app.
2. **Chip decision** — run `src/chip_planner.py` or `src/chip_rebuild.py --mode wildcard|freehit`.
3. **Offline review** — open the generated HTML dashboard / weekly report on a phone.
4. **Model iteration** — retrain with `src/model.py`, verify parity, backtest.
5. **Agentic maintenance** — an agent reads this file, changes code, runs the test suite, verifies
   parity.

`Inferred:` There is no evidence of any second user. Anything requiring onboarding, configurability
per user, or privacy controls is out of scope.

---

## 6. High-Level Architecture

```mermaid
flowchart TD
    subgraph External["External data sources"]
        FPL["FPL public API<br/>fantasy.premierleague.com/api"]
        VAASTAV["vaastav/Fantasy-Premier-League<br/>historical CSVs on GitHub"]
        OPTA["The Analyst (Stats Perform)<br/>sdapi REST - Opta"]
        LLM["Anthropic Messages API<br/>press-conference parsing"]
    end

    subgraph Data["Data layer"]
        DL["src/data_loader.py<br/>historical loader"]
        RAW["data/raw/&lt;season&gt;/<br/>merged_gw, teams, fixtures"]
        ORAW["data/raw/opta/<br/>snapshots + outcomes.csv"]
        OV["data/overrides.json<br/>manual xM / status"]
    end

    subgraph ML["Feature + model layer"]
        FE["src/feature_engine.py<br/>43-column builder"]
        PF["data/processed/X_features.csv"]
        MD["src/model.py<br/>LightGBM + Ridge ensemble"]
        MODELS["models/*.txt, *.joblib"]
    end

    subgraph Predict["Prediction layer"]
        INF["src/inference.py<br/>single-GW live"]
        MGF["src/multi_gw_forecast.py<br/>non-recursive horizon"]
        PRED["data/processed/predictions_gwN.csv<br/>forecast_gwN_to_gwM.csv"]
    end

    subgraph Optimize["Optimization layer"]
        OE["src/optimizer_engine.py<br/>cbc_solver + solve_milp"]
        WP["src/transfer_planner.py"]
        WO["src/wildcard_optimizer.py"]
        LO["src/lineup_optimizer.py"]
        CP["src/chip_planner.py"]
        CR["src/chip_rebuild.py"]
    end

    subgraph Report["Reporting layer"]
        WR["src/weekly_report.py<br/>PRIMARY ENTRY POINT"]
        DB["src/dashboard_style.py"]
        MENU["src/fpl_menu.py"]
        OUT["data/processed/*.csv, *.json, *.html"]
    end

    FPL --> INF
    FPL --> WR
    FPL --> CP
    VAASTAV --> DL --> RAW --> FE
    OPTA --> ORAW
    OPTA --> INF
    ORAW --> INF
    LLM --> OV --> INF
    FE --> PF --> MD --> MODELS
    MODELS --> INF
    INF --> PRED --> MGF
    MGF --> WP
    PRED --> WO
    PRED --> CP
    PRED --> CR
    OE --> WP
    OE --> WO
    OE --> CP
    OE --> CR
    WR --> INF
    WR --> MGF
    WR --> WP
    WR --> CP
    WR --> DB
    WR --> OUT
    MENU --> WR
    MENU --> CR
```

**Layering rule, evidenced in code:** solver modules import the formulation from
`src/optimizer_engine.py`; they do not construct `pulp.PULP_CBC_CMD` themselves. See §17.

---

## 7. Tech Stack

From `requirements.txt` (exact pins):

| Package | Version | Role |
|---|---|---|
| `pandas` | 3.0.3 | Dataframes throughout |
| `numpy` | 1.26.4 | Numerics |
| `scikit-learn` | 1.9.0 | Ridge, preprocessing, metrics |
| `lightgbm` | 4.7.0 | Gradient boosting half of the ensemble |
| `joblib` | 1.4.2 | Ridge model persistence |
| `requests` | 2.32.3 | All HTTP (FPL API, Opta, Anthropic) |
| `matplotlib` | 3.9.4 | Charts in reports |
| `scipy` | 1.13.1 | Optimization support |
| `pulp` | 2.9.0 | MILP modeling; bundles the CBC solver |

Also used but **not listed in `requirements.txt`**:

| Package | Where | Note |
|---|---|---|
| `colorama` | `src/fpl_menu.py:30` | `TODO: verify` whether this should be added to `requirements.txt` or the import made optional |
| `pytest` | test runs | Tests are written with stdlib `unittest` but executed under `pytest`. Not in `requirements.txt`. `TODO: verify` intended test runner for a fresh clone. |

**Not present** (confirmed absent from the repo root): `pyproject.toml`, `setup.py`, `setup.cfg`,
`Makefile`, `Dockerfile`, `.github/`, `tox.ini`, `ruff.toml`, `mypy.ini`, `conftest.py`. There is no
packaging metadata, no linter config, and no CI. `.gitignore` references `.ruff_cache/` and
`.mypy_cache/`, `Inferred:` suggesting these tools were used interactively.

**Runtime:** CPython 3.12 (the committed virtualenv is 3.12.3, `include-system-site-packages=false`).
`README.md` claims 3.12 or 3.13.

---

## 8. Repository Structure

```
/root/fpl-predictor
├── README.md                  # current, bilingual, authoritative for install/usage
├── PROJECT_GUIDE.md           # STALE Indonesian agent guide (see §20)
├── PROJECT_KNOWLEDGE.md       # partly stale Indonesian folder summary
├── requirements.txt           # 9 pinned deps
├── .gitignore
├── src/                       # all production code (28 entries incl. __init__.py, __pycache__)
├── scripts/                   # verification + experiment scripts
├── tests/                     # 14 unittest-style test modules
├── models/                    # trained checkpoints: lgbm_{model,gk,def,mid,fwd}.txt,
│                              # ridge_{model,gk,def,mid,fwd}.joblib
├── models_experimental/       # experimental model artifacts
├── data/
│   ├── raw/<season>/          # 2021-22 … 2025-26 historical CSVs
│   ├── raw/opta/              # Opta snapshots + outcomes.csv
│   ├── raw_old/               # superseded raw data
│   ├── processed/             # X_features.csv, predictions_gwN.csv, forecast_*, dashboards
│   ├── experimental/          # experiment outputs
│   ├── overrides.json         # manual xM / status overrides
│   └── manual_squad_gw3.json  # example manual squad override
├── docs/superpowers/plans/    # implementation plan docs (historical)
├── memory/summary.md          # prior investigation notes
└── venv/                      # committed virtualenv (gitignored)
```

**`src/` inventory (28 entries):**

| File | Role |
|---|---|
| `__init__.py` | Package marker |
| `feature_engine.py` | 43-column feature builder, leakage-safe |
| `data_loader.py` | Historical multi-season CSV downloader/merger |
| `model.py` | Ensemble training, time-based splits, evaluation |
| `inference.py` | Live single-GW prediction, dashboard, storage sync, feature-column contract |
| `multi_gw_forecast.py` | Non-recursive multi-GW fixture-swing forecast |
| `weekly_report.py` | Primary one-command pipeline (largest module) |
| `transfer_planner.py` | Multi-GW transfer MILP |
| `rival_tracker.py` | Mini-league EO / template / differential tracker |
| `wildcard_optimizer.py` | Full squad rebuild ILP |
| `chip_planner.py` | Chip timing advisor (BB/TC/FH/WC) |
| `chip_rebuild.py` | Chip-specific squad rebuild |
| `optimizer_engine.py` | Shared MILP formulation + `cbc_solver` |
| `lineup_optimizer.py` | Per-GW starting XI optimizer |
| `squad_analysis.py` | Squad diagnostics |
| `transfer_recommender.py` | Transfer suggestions |
| `opta_feed.py` | Opta tournament-stats ingestion |
| `opta_strength.py` | Opta → fixture-difficulty strength blend |
| `opta_snapshots.py` | Weekly snapshot + outcome recorder |
| `press_conference_parser.py` | LLM-based `news` → `overrides.json` |
| `elos.py` | Elo team ratings (experimental) |
| `utils.py` | FPL API helpers, sell prices, squad loaders, storage routing |
| `dashboard_style.py` | Shared HTML/CSS for dashboards |
| `fpl_menu.py` | Interactive CLI wrapper over existing tools |
| `backtest.py` | Walk-forward backtest |
| `check_team_mismatches.py` | Team-ID mismatch audit |
| `next-gw-summary.py` | One-GW summary |

`scripts/` notable files: `verify_feature_parity.py`, `verify_sorting.py`, `analyze_models.py`,
`evaluate_accuracy.py`, `calibrate_elos.py`, `backup_zip.py`, `train_position_models.py`,
`tune_ensemble_weight.py`, plus experiment scripts (`experiment_cbit.py`, `experiment_oldschool.py`,
`experiments.py`, `reexperiment_oldschool_filtered.py`, `train_with_elo_comparison.py`,
`diagnose_lgbm_7season.py`, `eval_position_models.py`) and a `scripts/core_insights/` subdirectory
referenced from `src/transfer_planner.py:33`.

`Inferred:` `scripts/` mixes **production-critical verification** (`verify_feature_parity.py`,
`verify_sorting.py`) with **one-off research** (the `experiment_*` files). Do not treat everything in
`scripts/` as load-bearing.

---

## 9. Key Modules and Responsibilities

### `src/feature_engine.py` — feature contract source of truth (training path)

Owns `RAW_PERF_COLS`, `ROLLING_SOURCE_COLS`, `CONTEXT_COLS`, `ROLLING_WINDOWS = [3, 5]`,
`ROLLING_CLIP` (per-column ceilings), `DROP_COLS`, and:

```python
UNSERVED_COLS = [
    "congestion_factor",       # days rest — needs fixtures kickoff at serve time
    "price_velocity_momentum", # needs prior-GW price history at serve time
]
```

Docstring contract: no leakage — (1) `SHIFT(1)` within each player-season group before rolling
stats, (2) all raw same-GW performance columns dropped from the final matrix, (3) only features known
before a match starts. `build_features` drops GW1 rows, drops raw cols, encodes position, drops
`UNSERVED_COLS`, then derives `feature_cols` as every remaining column except
`total_points`, `element`, `season`, `season_order`, `sample_weight`.

### `src/inference.py` — live serving + the serving schema

Holds `get_feature_columns()` (the 43-column serving list), `build_live_strength_lookup`, and
`load_team_strengths`. Imports rolling definitions from `feature_engine` so serving is identical to
training by construction. Talks to `https://fantasy.premierleague.com/api`. Usage:
`python src/inference.py [--gw N] [--top N] [--models DIR]`.

### `src/model.py` — training

`TRAIN_SEASONS = ["2021-22","2022-23","2023-24"]`, `VAL_SEASONS = ["2024-25"]`,
`TEST_SEASONS = ["2025-26"]`. Time-based split only, explicitly no random shuffle. Has a
`LEAKY_COLS` guard that errors if a same-GW column reaches `X`.

### `src/weekly_report.py` — primary orchestrator

`main()` arguments: `--team-id` (default `8089312`), `--squad-override`, `--horizon` (default 4),
`--gw`, `--free-transfers`, `--league-id` (default `1348874`), `--rivals-top-n` (default 100),
`--rival-pages` (default 40), `--no-rivals`. Verified sequence:

1. press-conference parser (best-effort, swallowed on failure)
2. `load_bootstrap()` → `detect_next_gw`
3. `opta_feed.snapshot(gw=next_gw)` (best-effort)
4. fetch `/fixtures/`
5. `opta_snapshots.record_outcomes(...)` (best-effort)
6. `multi_gw_forecast.fetch_all_summaries(pids)`
7. `_preflight(bootstrap, fixtures_df, next_gw, summaries)` — feature parity + team-ID audit,
   **fail-fast**
8. `ask_free_transfers()` or `--free-transfers`
9. `run_prediction(...)`
10. `multi_gw_forecast.generate_forecast(...)` — always fresh, never cached
11. basis check, printing `Basis-cek: max |single-GW − multi-GW| = {basis_diff:.3e}`
12. `_check_fresh_predictions` → `_run_tidak(...)` → `write_export_json(...)`
13. `copy_to_storage` → `_print_ringkasan` → `generate_weekly_dashboard` →
    `sync_gw_to_storage` → `copy_report_to_storage`
14. `rival_tracker.run(...)` — the mini-league EO / template / differential section, printed
    last. Best-effort: wrapped in `try/except`, so a standings outage cannot cost the report the
    transfer plan printed above it. Skip entirely with `--no-rivals`.

`_run_tidak` builds the chip summary list from `chip["avail"]`, not from raw `evals`: a burned
chip whose evaluation still exists in `evals` would otherwise re-appear in the summary and the
dashboard. `run_chip_planner` returning `None` (chips API down) degrades to the "no chip
recommended" callout via `_chip_callout`'s `if not chip` guard.

### `src/optimizer_engine.py` — the only MILP constructor

```python
DEFAULT_GAP_REL = 1e-4

def cbc_solver(msg=0, time_limit=120, log_path=None, gap_rel=DEFAULT_GAP_REL):
    """Build the shared CBC solver. The only correct way to construct one here."""
```

`solve_milp(...)` builds the full multi-period formulation: squad binaries per GW, `xi`, `cap`,
`in`/`out`, cash-flow, `TR`, `hit`, `FT`, plus big-M linearisation of the free-transfer rule and
captain guardrails. Module logger is off by default because report scripts own stdout.

Opt-in add-ons, both proven inert when off (`tests/test_risk_mode.py`, `tests/test_chips.py` assert
bit-identical objectives):

- `risk_mode` — "agresif"/"chase" tilts (`RISK_MODES`) multiplicative on `pts`; requires a
  standardised `sigma_by_id`. Gated OFF by default: the F2 backtest (`scripts/f2_backtest.py`)
  proved SAFE beats CHASE out-of-sample (−41 pts, 40.5% GW wins vs >60% required).
- `chips_enabled` + `chip_types` — BB/TC timing co-optimised inside the same MILP (`CO_OPT_CHIP_TYPES`).
  Each chip is a per-GW binary: max one chip active per GW, each at most once per horizon. BB adds
  the benched players' FULL points via one aux binary per (t,i) (`play*(s−xi)` — the objective counts
  benched players at zero, so the term must be the full points, not `1−BENCH_W`); TC adds one extra
  captain copy via `play*cap` (cap ≤ xi keeps the guardrails). Wildcard/Free Hit are excluded by
  design — they sever the continuity chain and stay with chip_planner.py.

### `src/transfer_planner.py` — transfer plan

Constants: `BENCH_W = 0.1`, `BIG_M = 10`, `BIG_HORIZON_MIN = 10`, `BIG_HORIZON_POOL_TOP = 25`,
`BIG_HORIZON_TIME_LIMIT = 300`, `CO_OPT_CHIPS = ("bench_boost", "triple_captain")`. FT rule
documented: `FT[t+1] = min(5, max(0, FT[t] - TR[t]) + 1)`; a hit does not reduce next week's FT.
Mitigates large horizons by shrinking the pool to top-25 per position and raising the time limit.
Falls back to a standalone lineup optimizer when the MILP finds no solution.

`run_plan(...)` accepts `chips_enabled` / `chips_used` / `chip_types`; when enabled it intersects the
offered types with `chip_planner.available_chips` (lazy import — chip_planner imports this module) so
an already-spent allocation is never replayed. Every solve persists its CBC log to
`data/experimental/cbc_log_H{horizon}_top{pool_top_n}[_chips].log`, because the open gap is otherwise
invisible.

### `src/chip_planner.py` — chip advisor

Evaluates Bench Boost, Triple Captain, Free Hit, Wildcard. Reads used chips from the public entry
history API to skip exhausted quotas. API names are normalised (`freehit`→free_hit, `3xc`→
triple_captain, `bboost`→bench_boost) — the API spells Triple Captain `3xc`, and missing that
normalisation made a burned TC look available. `available_chips(chips_used, current_gw)` allocates
per period (P1 GW1-19, P2 GW20-38): each chip refills at GW20. **Combined-chip planning** exists for
Bench Boost + Triple Captain only, and only in `transfer_planner.solve_milp` (`chips_enabled=True`);
Wildcard/Free Hit co-optimisation is deliberately not built.

### Opta trio

- `src/opta_feed.py` — ingestion. **Current-season-to-date only**; explicitly "NOTHING here feeds the
  training matrix." `CACHE_TTL_SECONDS = 6h`. Env override `FPL_OPTA_TMCL`.
- `src/opta_strength.py` — scale-preserving z-score blend onto the 4-digit FPL strength scale.
  `OPTA_WEIGHT = 0.25`, `MIN_GAMES = 4`. Documented direction: attack = `+xg` + touches-in-box;
  defence = `−xg_against` − opp touches-in-box − `ppda`. A no-op if the feed is unreachable.
- `src/opta_snapshots.py` — `snapshot(gw=N)` before a deadline and `record_outcomes(...)` after.
  Idempotent on `(gw, team_key)`; writes `data/raw/opta/outcomes.csv`.

### `src/rival_tracker.py` — mini-league rival tracker

Pulls the classic standings pages of the mini-league (default Geromball `1348874`), samples the
top-`--top-n` (default 100) managers' 15-player picks at the last completed GW, and computes
ownership + **Effective Ownership** (`eo_pct` = average captain multiplier: captain ×2, TC ×3, bench
0). Output: template players, differential candidates, and our own rank (vs the podium).

- Constants: `TEMPLATE_PCT = 50.0` (owned by >50% → must-have), `DIFFERENTIAL_PCT = 10.0`
  (owned by <10% → aggressive option), `PICK_SLEEP = 0.05`.
- Differentials are ranked by **our own model's** forecast points for the next GW
  (`find_forecast`); a missing forecast leaves them unranked rather than failing.
- **Two API quirks pinned by tests.** (1) The standings endpoint **ignores `?page=N`** — it returns
  rank 1 every time; the working param is **`?page_standings=N`** (50 managers/page). Get it wrong
  and the crawl silently re-analyses page 1 forever. (2) Geromball 26/27 has ~5000 managers, so a
  full-league EO sweep is ~5000 picks requests ≈ 59 min; ownership is therefore computed over the
  top-100 — the population a Top-3 race is actually fought against. `--pages` (default 40) controls
  only the crawl depth used to locate our own rank.
- **Non-fatal by design:** every API call goes through `_safe_fetch`, which warns and returns `None`
  instead of raising (dead managers are skipped, a malformed bootstrap falls back to a default GW,
  a wrong league/team id prints a warning and returns an empty DataFrame). Unit tests mock the API
  entirely — no network in tests.
- Live output 2026-10-18: our rank **#835 (440 pts)** vs #1 533 / #2 517 / #3 515; 8 template
  players (Haaland own 100%/EO 225% down to Verbruggen 55%/43%); 88 differential candidates, best
  by forecast B.Fernandes (8% owned, fc 5.16). Full table → `data/experimental/rival_ownership_gwN.csv`.

### `src/utils.py` — shared helpers and storage routing

`fetch_json`, `load_bootstrap`, `detect_next_gw`, `detect_ft_from_api`, `build_sell_prices`,
`fetch_squad`, `load_manual_squad`, `evaluate_model`, `find_forecast`. Storage routing maps
`dashboard_gwN.html` → `dashboard`, `predictions_gwN.csv` → `predictions`, `top_picks_gwN.csv` →
`top picks`, `weekly_report_gwN.html` → `weekly report`, `fpl_export_gwN.json` → `json`, backup zip
→ `zip`. `storage_fpl_root()` returns `~/storage/shared/fpl`, then `/sdcard/fpl`, then `None`.
`copy_to_storage` **never raises** — storage sync failure must not kill a report run.

### `src/fpl_menu.py` — interactive wrapper

Menu 1 = Weekly Report, 2 = Wildcard, 3 = Free Hit, 4 = exit. Delegates via subprocess; explicitly
does **not** reimplement solver logic.

---

## 10. Data Model and Data Flow

### The 43-column feature contract

Verified by counting the header of `data/processed/X_features.csv` (22.5 MB). Exact order:

```
 1 position                      23 rolling_3_avg_clean_sheets
 2 opponent_team                 24 rolling_5_avg_clean_sheets
 3 round                         25 rolling_3_avg_goals_conceded
 4 value                         26 rolling_5_avg_goals_conceded
 5 was_home                      27 std_avg_total_points
 6 transfer_velocity             28 std_avg_minutes
 7 rolling_3_avg_total_points    29 std_avg_goals_scored
 8 rolling_5_avg_total_points    30 std_avg_assists
 9 rolling_3_avg_minutes         31 std_avg_expected_goals
10 rolling_5_avg_minutes         32 std_avg_expected_assists
11 rolling_3_avg_goals_scored    33 std_avg_bps
12 rolling_5_avg_goals_scored    34 std_avg_ict_index
13 rolling_3_avg_assists         35 std_avg_clean_sheets
14 rolling_5_avg_assists         36 std_avg_goals_conceded
15 rolling_3_avg_expected_goals  37 points_vs_rolling3
16 rolling_5_avg_expected_goals  38 xg_xa_ownership_ratio
17 rolling_3_avg_expected_assists 39 short_form_trend
18 rolling_5_avg_expected_assists 40 differential_index
19 rolling_3_avg_bps             41 opp_attack_strength
20 rolling_5_avg_bps             42 opp_defence_strength
21 rolling_3_avg_ict_index       43 fixture_difficulty
22 rolling_5_avg_ict_index
```

**This count is 43, not 39.** `PROJECT_GUIDE.md` still says 39 — it is stale. Two features
(`congestion_factor`, `price_velocity_momentum`) exist in the codebase but are deliberately excluded
via `UNSERVED_COLS` because the serving path cannot reproduce them.

### Data flow

```mermaid
flowchart LR
    A["vaastav CSVs<br/>per season"] --> B["src/data_loader.py"]
    B --> C["data/raw/&lt;season&gt;/<br/>merged_gw.csv, teams.csv, fixtures.csv"]
    C --> D["src/feature_engine.py<br/>SHIFT(1) then rolling 3/5<br/>+ std + context + strength"]
    D --> E["data/processed/X_features.csv<br/>43 columns"]
    E --> F["src/model.py<br/>time split 21-24 / 24-25 / 25-26"]
    F --> G["models/lgbm_*.txt<br/>models/ridge_*.joblib"]

    H["FPL API bootstrap"] --> I["src/inference.py"]
    I --> J["data/processed/predictions_gwN.csv"]
    G --> I
    K["data/overrides.json<br/>xM / status"] --> I
    L["Opta feed"] --> M["src/opta_strength.py"]
    M --> I

    J --> N["src/multi_gw_forecast.py"]
    C --> N
    N --> O["data/processed/forecast_gwN_to_gwM.csv"]

    O --> P["src/optimizer_engine.py<br/>solve_milp"]
    P --> Q["transfer plan / XI / captain / chips"]
    Q --> R["data/processed/weekly_report_gwN.html<br/>dashboard_gwN.html<br/>fpl_export_gwN.json<br/>top_picks_gwN.csv"]
    R --> S["/sdcard/fpl/&lt;category&gt;/"]
```

### Anti-leakage rules (must not be broken)

1. `SHIFT(1)` per `(player, season)` **before** any rolling statistic.
2. Raw same-GW performance columns never enter the feature matrix.
3. Only information available before kickoff may be a feature.
4. Train/val/test split is **by season, chronologically**, never shuffled (`src/model.py`).
5. Any feature the serving path cannot compute at prediction time must go in `UNSERVED_COLS`, not be
   approximated.

### Team-strength identity problem

Team IDs are renumbered across seasons, so a raw ID join between historical `teams.csv` and the live
bootstrap produces wrong fixture difficulty. Fix: `build_live_strength_lookup` matches teams **by
name** and calibrates newly promoted teams by regression against historical strength. See §20.

---

## 11. External Integrations

| Integration | Endpoint / source | Auth | Cadence | Failure behavior |
|---|---|---|---|---|
| FPL public API | `https://fantasy.premierleague.com/api` (`src/inference.py` `FPL_API`) | None | Every run | Hard failure for bootstrap; report aborts |
| Historical data | `https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data` (`src/data_loader.py` `RAW_BASE`) | None | Rare (populate `data/raw/`) | Hard failure when loading |
| Opta / Stats Perform | `https://theanalyst.com/wp-json/sdapi/v1/soccerdata` (`src/opta_feed.py` `API_BASE`), tournament-calendar uuid `DEFAULT_TMCL = "6pdwluctev9iebv00r4qqukno"` | None | Pre/post each GW | Best-effort; blend becomes a no-op |
| Anthropic Messages API | `ANTHROPIC_BASE_URL` (default `https://api.anthropic.com`) | **Yes** — `ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN` | When press-conference parsing runs | Best-effort; skipped without a key |

Header sent to Anthropic: `anthropic-version: 2023-06-01` (`src/press_conference_parser.py`).

**Important Opta constraint.** The feed exposes **season-to-date aggregate statistics only** — there
is no per-match route. That is why the feed can only *enrich inference-time team strength* and can
never feed the training matrix (`src/opta_feed.py` docstring, `README.md:123`).

**Security note.** Only the Anthropic integration is authenticated. Its key is read from the
environment and is used only for parsing team news into `data/overrides.json`. No key, token, or
private URL is present in the repository.

---

## 12. Configuration and Environment Variables

The repository contains **exactly three** environment variables. Listed by name only:

| Variable | Read in | Purpose | Required? |
|---|---|---|---|
| `ANTHROPIC_API_KEY` | `src/press_conference_parser.py:37` | Credential for the Messages API; parses FPL player news into `data/overrides.json` | Optional — feature disabled without it |
| `ANTHROPIC_AUTH_TOKEN` | `src/press_conference_parser.py:37` | Alternative credential, same purpose (checked second) | Optional |
| `ANTHROPIC_BASE_URL` | `src/press_conference_parser.py:41` | Override the API base URL; default `https://api.anthropic.com` | Optional |
| `FPL_OPTA_TMCL` | `src/opta_feed.py:249` | Override the Opta tournament-calendar UUID; default `DEFAULT_TMCL` | Optional |

**No other configuration mechanism exists.** No config file, no `.env` loader, no settings module, no
CLI-config file. `PROJECT_GUIDE.md`'s claim that "there are no env variables" is stale.

**Non-secret, code-level constants that behave like configuration** (edit the source to change):

| Constant | File | Value / meaning |
|---|---|---|
| `DEFAULT_GAP_REL` | `src/optimizer_engine.py` | `1e-4` — MILP relative gap tolerance |
| `ROLLING_WINDOWS` | `src/feature_engine.py` | `[3, 5]` |
| `ROLLING_CLIP` | `src/feature_engine.py` | per-column ceilings |
| `UNSERVED_COLS` | `src/feature_engine.py` | features excluded from serving |
| `TRAIN/VAL/TEST_SEASONS` | `src/model.py` | `21-22..23-24` / `24-25` / `25-26` |
| `OPTA_WEIGHT`, `MIN_GAMES` | `src/opta_strength.py` | `0.25`, `4` |
| `CACHE_TTL_SECONDS` | `src/opta_feed.py` | `6 * 3600` |
| `BENCH_WEIGHT` | `src/wildcard_optimizer.py` | `0.1` |
| `BIG_HORIZON_*` | `src/transfer_planner.py` | `10` / `25` / `300` |
| `ELO_BASELINE`, `HOME_ADV` | `src/elos.py` | `1600.0`, `60.0` |
| `DEFAULT_TMCL`, `API_BASE`, `CLUB_PAGE` | `src/opta_feed.py` | Opta endpoints |
| `RAW_BASE`, `TRAINING_SEASONS`, `SEASON_FILES` | `src/data_loader.py` | historical source |

**Overrides file:** `data/overrides.json` maps a lowercased `web_name` to `{"xM": <minutes>, "status":
"fit"|"doubtful"|"injured"}`. Consumed by `src/inference.py` and `src/transfer_planner.py`. It is
currently **modified in the working tree** — treat it as live user data, not code.

---

## 13. Entry Points and Common Commands

### Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Primary workflow

```bash
# Full weekly pipeline: parity pre-flight, fresh forecast, transfer MILP,
# chip advice, HTML dashboard, storage sync
python3 src/weekly_report.py --team-id 8089312 --horizon 4

# Same, non-interactive, with explicit free transfers
python3 src/weekly_report.py --team-id 8089312 --horizon 4 --free-transfers 2

# Interactive menu (wraps the same tools)
python3 src/fpl_menu.py
```

`weekly_report.py` prompts for free transfers when `--free-transfers` is not supplied. A common
convention in this repo's notes is piping the answer:
`printf '2\n' | python3 -u src/weekly_report.py --horizon 16`.

### Verification (run these before trusting a forecast)

```bash
python3 scripts/verify_feature_parity.py          # 43-column parity, exits 0/1
python3 scripts/verify_feature_parity.py --fast   # validates persisted X_features.csv contract only
python3 scripts/verify_sorting.py                 # chronological leakage/ordering audit
```

### Prediction and planning

```bash
python3 src/inference.py                          # single-GW predictions + dashboard
python3 src/inference.py --gw 8 --top 30
python3 src/multi_gw_forecast.py --horizon 8
python3 src/transfer_planner.py --team-id 8089312 --free-transfers 1 --horizon 4
# Chip-horizon plan to the mid-season deadline: horizon becomes GW..19 and chip
# timing (bench boost + triple captain) is co-optimised inside the same MILP.
python3 src/transfer_planner.py --team-id 8089312 --free-transfers 1 --target-gw 19
python3 src/chip_planner.py --team-id 8089312 --free-transfers 1 --horizon 4
python3 src/wildcard_optimizer.py --team-id 8089312 --horizon 8
python3 src/chip_rebuild.py --mode wildcard --horizon 6
python3 src/lineup_optimizer.py --team-id 8089312
python3 src/squad_analysis.py --team-id 8089312

# Mini-league rival tracker: our rank vs the podium, template >50% owned,
# differentials <10% owned ranked by our own forecast. Non-fatal (API down
# or wrong id -> warning, empty table, exit 0).
python3 src/rival_tracker.py --league-id 1348874 --team-id 8089312 --top-n 100 --pages 40
```

### Training and backtesting

```bash
python3 src/model.py                              # retrain ensemble
python3 src/backtest.py                           # walk-forward backtest, GW2..GW6
python3 scripts/evaluate_accuracy.py
python3 scripts/analyze_models.py
```

### Opta

```bash
python3 src/opta_feed.py --snapshot --gw 8        # cache current-season Opta stats
python3 src/opta_feed.py --snapshot --gw 8 --force
python3 src/opta_snapshots.py --record            # log post-GW outcomes
python3 src/opta_snapshots.py --evaluate
python3 scripts/calibrate_elos.py
```

### Storage / backup

```bash
python3 scripts/backup_zip.py
# outputs are auto-copied to ~/storage/shared/fpl/<category>/ or /sdcard/fpl/<category>/
```

### List of full CLI options per module (verified from `argparse`)

| Module | Flags |
|---|---|
| `weekly_report.py` | `--team-id`, `--squad-override`, `--horizon`, `--gw`, `--free-transfers`, `--league-id`, `--rivals-top-n`, `--rival-pages`, `--no-rivals` |
| `inference.py` | `--gw`, `--top`, `--models` |
| `multi_gw_forecast.py` | `--gw`, `--horizon`, `--models`, `--top` |
| `transfer_planner.py` | `--team-id`, `--free-transfers` (required), `--horizon`, `--target-gw`, `--chips`, `--time-limit`, `--max-hit-per-gw`, `--gw`, `--squad-override` |
| `chip_planner.py` | `--team-id`, `--free-transfers` (required), `--horizon`, `--max-hit-per-gw`, `--gw`, `--squad-override` |
| `wildcard_optimizer.py` | `--team-id`, `--gw`, `--horizon`, `--forecast`, `--squad-override` |
| `chip_rebuild.py` | `--mode` (required), `--horizon`, `--team-id`, `--gw`, `--time-limit`, `--max-hit-per-gw`, `--squad-override`, `--forecast` |
| `squad_analysis.py` | `--team-id`, `--gw`, `--predictions`, `--squad-override` |
| `lineup_optimizer.py` | `--team-id`, `--gw`, `--squad-override` |
| `opta_feed.py` | `--snapshot`, `--gw`, `--force` |
| `opta_snapshots.py` | `--record`, `--evaluate`, `--gw` |
| `next-gw-summary.py` | `--team-id`, `--free-transfers` |
| `rival_tracker.py` | `--league-id` (default `1348874`), `--team-id` (default `8089312`), `--top-n` (default 100), `--pages` (default 40), `--gw`, `--no-save` |

---

## 14. Testing and Quality Gates

### Test inventory

`tests/` holds **14 modules, 108 tests**, all passing at time of writing:

`test_backtest.py`, `test_captain_guardrails.py`, `test_chip_allocation.py`, `test_chips.py`,
`test_congestion_factor.py`, `test_dgw_decay.py`, `test_feature_smoothing.py`, `test_menu_guards.py`,
`test_opta_feed.py`, `test_opta_snapshots.py`, `test_risk_mode.py`, `test_rival_tracker.py`,
`test_solver_logging.py`, `test_weekly_report_post_transfer.py`.

`test_risk_mode.py` (5 tests) pins the opt-in MILP risk mode added in commit `47f43f6`:
`risk_mode=None` is bit-identical to no-arg (a stale sigma table can never leak into safe play),
an unknown mode raises, and `chase` hands the armband to the higher-sigma twin. The mode itself is
gated OFF by the F2 backtest (SAFE beat CHASE by −113 on 2024-25 and −41 on 2025-26; see
`scripts/f2_backtest.py`).

`test_chips.py` (7 tests) pins the BB/TC chip co-optimisation added in commit `840d9ce`: the
linearisations are exact (TC adds exactly the captain's points, BB exactly the bench's), one chip
per GW, each chip once per horizon, `chips_enabled=False` is bit-identical to no-arg, and
unsupported chip types raise.

`test_chip_allocation.py` (8 tests) pins the burned-chip fix in commit `7e3656b`: the API's chip
names normalise to canonical ones (`freehit`→`free_hit`, **`3xc`→`triple_captain`**, `bboost`→
`bench_boost`), a burned TC consumes the Period-1 allocation (real state: WC@3, FH@5, TC@7 →
available = `['bench_boost']` only), an untouched chip type stays available, Period 2 refills all
four chips, and `solve_milp` raises on an unsupported chip type. Three more (commit `99f9fa8`) pin
the non-fatal rule: with the chips API raising, `run_chip_planner` returns `None` without ever
calling the MILP, and `run_plan(chips_enabled=True)` still solves — with `chip_types=()`, never
with a guessed `{}`, because "assume nothing burned" is the bug that re-offered the spent TC. A
positive control asserts a reachable API still drops the burned TC.

`test_rival_tracker.py` (14 tests) pins `rival_tracker.py`; every API call is mocked, so the suite
never touches the network. Covers ownership/EO math (captain ×2), the template/differential
thresholds, differentials ranked by forecast (and the unranked fallback when no forecast exists),
`my_rank`, the standings pagination quirk (`?page_standings=1` present, `?page=1` absent; a repeated
page stops the crawl; the crawl continues past `--top-n` to find our own rank), and the non-fatal
paths (API down → empty frame, wrong league id → empty frame, one dead manager → the other four
still produce ownership rows).

**Style:** stdlib `unittest` + `unittest.mock` (e.g. `test_menu_guards.py` mocks stdin and asserts
the menu range, `test_solver_logging.py` asserts the solver stays silent by default). Executed under
`pytest`.

### How to run them in this environment

The shell's default `python` is a system interpreter without the project dependencies, and the
committed `venv/` was created with `include-system-site-packages=false`, so `pytest` (in `venv/`) and
the runtime dependencies `pulp`/`lightgbm`/`requests` (in system site-packages) are not visible to
each other. Bridge them explicitly:

```bash
env PYTHONPATH=/usr/local/lib/python3.12/dist-packages:/usr/lib/python3/dist-packages \
  ./venv/bin/python -m pytest tests/ -q -p no:warnings
# → 108 passed
```

Verified result: `exit=0`, `108 passed in 16.78s`.

**Do not add `-I` to this command.** `-I` isolates the interpreter and defeats the `PYTHONPATH`
bridge, producing `ModuleNotFoundError: No module named 'pandas'`. (`-I` is the right flag for
running untrusted downloaded code; it is the wrong flag for in-repo test runs.) Note that
`-p no:warnings` is needed for the pytest summary line to survive in some shells.

For a fresh clone with `venv/bin/activate` sourced, plain `pytest tests/` should work; the bridge is a
consequence of this checkout's split install.

### Quality gates that actually exist

| Gate | Mechanism | Blocks what |
|---|---|---|
| Feature parity | `scripts/verify_feature_parity.py` (`run_parity()` → `(ok, failures, notes)`, exits 0/1) | Run standalone and as `_preflight` inside `weekly_report.py` |
| Chronological ordering | `scripts/verify_sorting.py` | Anti-leakage audit |
| Leakage guard in training | `LEAKY_COLS` check in `src/model.py` | Raises if a same-GW column reaches `X` |
| Forecast freshness | `_check_fresh_predictions` in `weekly_report.py` | Prevents mixing stale prediction bases |
| Single-GW vs multi-GW basis | `Basis-cek` print of `max \|single-GW − multi-GW\|` | Surfaces divergence between the two prediction paths |
| MILP tolerance | `optimizer_engine.cbc_solver` with `DEFAULT_GAP_REL = 1e-4` | Construction elsewhere silently drops the tolerance |
| Test suite | `pytest tests/` | 108 tests |

### Gates that do NOT exist

- No CI (`.github/` absent). Nothing runs tests on push.
- No linter or type checker config, despite `.ruff_cache/`/`.mypy_cache/` in `.gitignore`.
- No coverage measurement or threshold.
- No preprocessing/data validation framework.

**Before any change:** run the test suite, then `scripts/verify_feature_parity.py --fast`. If you
touched the feature pipeline, run the full parity check (no `--fast`).

---

## 15. Observability and Operations

### What exists

- **stdout is the interface.** Report scripts print human-readable summaries in Indonesian
  (`_print_ringkasan`, `Basis-cek`, solver status blocks). Tests assert against parts of this output,
  which is why `optimizer_engine`'s logger is off by default and why `transfer_planner.print_results`
  labels solver outcomes truthfully (`Optimal` vs `FEASIBLE — BELUM TERBUKTI OPTIMAL GLOBAL`).
- **Truthful solver status.** `optimizer_engine.honest_status` maps a PuLP result to `Optimal`,
  `Feasible`, or a failure string, accounting for timeouts, rather than reporting success blindly.
- **Opt-in solver logging.** `optimizer_engine.configure_logging(level)` turns on module-tree logging
  for diagnostics. Off by default.
- **Artifacts as record.** Every run writes CSVs/JSON/HTML into `data/processed/`, which act as the
  audit trail of what the system said.
- **Opta outcome log.** `data/raw/opta/outcomes.csv` records post-gameweek outcomes so feed accuracy
  can be assessed later.

### What does not exist

- No metrics endpoint, no dashboards beyond the generated HTML reports, no log files, no log
  aggregation, no alerting.
- No health checks, no readiness probes, no uptime concept.
- No structured (JSON) logging.
- No retry policy beyond `utils.fetch_json(url, retries=3)`.
- No crash reporting.

`Inferred:` Operationally this behaves like a CLI tool run by one person before a deadline. The
failure mode that matters is "the report printed a wrong plan and I acted on it", not "the service
went down". That is why the parity pre-flight is fail-fast and why storage-copy failures are
swallowed.

---

## 16. Deployment and Runtime

**There is no server deployment.** "Deployment" means: run the scripts, and the generated artifacts
get copied to Android shared storage.

```mermaid
flowchart LR
    A["python3 src/weekly_report.py"] --> B["data/processed/*.csv, *.json, *.html"]
    B --> C["src/utils.py copy_to_storage"]
    C --> D{"storage_fpl_root()"}
    D -->|"~/storage/shared/fpl"| E["Termux storage"]
    D -->|"/sdcard/fpl"| E
    D -->|None| F["skip silently"]
    E --> G["dashboard/ predictions/ 'top picks'/ 'weekly report'/ json/ zip/"]
```

- **Runtime environment:** Termux with a Proot Ubuntu distribution on Android (`Linux 6.17.0-PRoot-Distro`).
- **Process model:** foreground, interactive, one-shot per run.
- **Scheduling:** none. The operator runs it around gameweek deadlines.
- **State:** the filesystem only. No DB, no cache server, no queue. `data/raw/opta/` plus a 6-hour TTL
  in `opta_feed` are the only caching.
- **Environment separation:** none — no dev/staging/prod distinction, no feature flags.
- **Rollback:** git. Artifacts in `data/processed/` are regenerated, and several are currently
  committed and modified, so re-running the pipeline dirties the working tree.
- **Resource notes:** MILP solves are the heavy step; CBC time limits are 120 s by default and 300 s
  for horizons ≥ 10. At horizon 16 the candidate pool is auto-shrunk to top-25 per position and the
  docs note CBC previously found no feasible plan for a full 175-player pool within 120 s
  (`src/transfer_planner.py:33-40`).
- **Network dependency:** every run needs the FPL API. Offline runs must reuse existing
  `data/processed/` artifacts.

**A required caveat, verbatim from `transfer_planner.main()`:** a plan is computed from the last
*locked* gameweek's squad. If you already made manual changes in the FPL app (including a chip) for
the upcoming gameweek, the plan does not reflect them — wait for the deadline to pass, then re-run.

---

## 17. Coding Conventions and Agent Rules

### Conventions observed in the code

- **Module docstrings are load-bearing.** Most modules open with a docstring stating purpose,
  limitations, and usage command. Keep them accurate and update them with behavior.
- **`sys.path.insert(0, os.path.dirname(__file__))`** at the top of `src/` scripts so they can import
  siblings when run directly. Preserve this pattern.
- **Section banners** (`# ---- Helpers ----`, `# ---- Solve ----`) separate logical blocks in long
  modules.
- **Constants at module top**, uppercase, with a comment explaining the tradeoff, not just the value.
- **Comments explain *why*, often citing a diagnosed incident.** Example: the pool-shrinking guard in
  `transfer_planner.py` cites `scripts/core_insights/diagnose_transfer_milp.py` as its evidence.
- **Bilingual output.** Code, identifiers, and docstrings are English; user-facing terminal output and
  some log lines are Indonesian. Match the surrounding text when adding output.
- **Naming.** `snake_case` for functions/variables, `SCREAMING_SNAKE` for constants,
  `PascalCase` unused for classes (functions-dominant codebase).
- **`ponytail:`-style narrow comments** are used to mark deliberate simplifications with the ceiling
  named.

### Hard rules — do not break these

1. **Never break 43-column feature parity.** Any change to features or serving must be reflected in
   both `src/feature_engine.py` and `src/inference.py:get_feature_columns()`, then verified with
   `scripts/verify_feature_parity.py` (full run, not `--fast`).
2. **Never route around `optimizer_engine.cbc_solver`.** Do not construct `pulp.PULP_CBC_CMD`
   directly anywhere else. Passing `gapRel=None` is worse than it looks: PuLP keeps `fracGap=None`,
   never forwards a `ratio` flag to CBC, and the solve silently reverts to CBC's looser default.
3. **Never introduce leakage.** `SHIFT(1)` per `(player, season)` before rolling stats; no raw same-GW
   performance columns; no random shuffling of the season split.
4. **Never let serving approximate a training feature.** If the serving path cannot reproduce it,
   add it to `UNSERVED_COLS` and drop it from both sides.
5. **Never make a best-effort step fatal.** Press parsing, Opta snapshots, and storage copies are
   deliberately non-fatal. `copy_to_storage` must never raise.
6. **Do not enable `optimizer_engine` logging by default.** CLI contract tests assert against stdout;
   uninvited logging corrupts it.
7. **`src/opta_feed.py` must stay a flat module.** A `src/data/` package would shadow the top-level
   `data/` directory and break every path in the repo.
8. **Keep Opta out of training.** The feed is season-to-date aggregate only; it can enrich
   inference-time strength, never the training matrix.
9. **Do not commit secrets.** `.gitignore` covers `.env`, `.env.*`, `*.pem`, `*.key`. Never print or
   log an API key.
10. **Do not commit new large artifacts casually.** `*.pkl` and `*.joblib.tmp` are ignored, but
    `models/*.joblib`, `data/processed/*`, and `*.html` outputs **are tracked** — regenerating them
    dirties the working tree by design.
11. **Respect the pre-flight.** `weekly_report._preflight` is fail-fast on purpose. Do not soften it to
    warnings.

### Working agreements for agents

- Run the test suite before and after changes; use the bridged command in §14.
- Prefer the shortest diff that works. This codebase is already long; do not add abstraction layers,
  config systems, or scaffolding.
- If you change a constant that a comment justifies, update the comment.
- If you cannot verify a fact from the repository, say so — do not guess in code comments or docs.

---

## 18. Common Agent Playbooks

### P1 — Add or modify a feature

1. Read `src/feature_engine.py`: `ROLLING_SOURCE_COLS`, `CONTEXT_COLS`, `ROLLING_CLIP`,
   `UNSERVED_COLS`, `DROP_COLS`.
2. Add the computation upstream of the drop step. If it cannot be computed at serve time, add it to
   `UNSERVED_COLS` instead.
3. Mirror the column in `src/inference.py:get_feature_columns()`.
4. If the multi-GW path needs it, update `src/multi_gw_forecast.py`.
5. Run `python3 scripts/verify_feature_parity.py` (full).
6. Retrain with `python3 src/model.py` — the ensemble's input width changed.
7. Run tests with the bridged command.

### P2 — Change a solver constraint or objective term

1. Edit the formulation in `src/optimizer_engine.py:solve_milp`. Keep `cbc_solver` as the only solver
   constructor.
2. Preserve `honest_status` semantics — never report `Optimal` for a gap-open or timed-out solve.
3. Add a test under `tests/` in the `unittest` style (`test_captain_guardrails.py` and
   `test_solver_logging.py` are good models).
4. Note any output-format change: CLI contract tests assert stdout.

### P3 — Diagnose a wrong transfer plan

1. Re-run `python3 scripts/verify_feature_parity.py` — schema drift is the most common root cause.
2. Check the `Basis-cek` line from `weekly_report.py`; a large single-GW vs multi-GW divergence means
   the two prediction paths disagree.
3. Check fixture difficulty: the team-ID renumbering issue (§20) historically corrupted
   `fixture_difficulty`. Confirm `build_live_strength_lookup` name-matching is being used.
4. Inspect the solver status line. `Feasible` means the plan is not proven optimal.
5. Confirm `data/overrides.json` reflects reality — stale `xM` values silently distort minutes
   expectations.

### P4 — Update team strengths / Opta data

1. `python3 src/opta_feed.py --snapshot --gw <N>` (add `--force` to bypass the 6 h cache).
2. `python3 src/opta_snapshots.py --record` after the gameweek completes.
3. The blend in `src/opta_strength.py` is a no-op when the feed is unreachable — verify it actually
   applied before trusting the fixture difficulty values.

### P5 — Refresh historical data

1. `src/data_loader.py` downloads per-season CSVs from `vaastav/Fantasy-Premier-League` into
   `data/raw/<season>/`.
2. Rebuild features (`src/feature_engine.py`) → `data/processed/X_features.csv`.
3. Retrain (`src/model.py`), re-verify parity, backtest (`src/backtest.py`).

### P6 — Run the weekly cycle

1. Optionally refresh Opta: `python3 src/opta_feed.py --snapshot --gw <N>`.
2. `python3 src/weekly_report.py --team-id <id> --horizon 4`.
3. Read the summary; confirm the parity pre-flight passed and the solver status.
4. Execute in the FPL app.
5. Confirm artifacts landed in `/sdcard/fpl/<category>/`.

---

## 19. Glossary and Domain Terms

| Term | Meaning in this repo |
|---|---|
| **FPL** | Fantasy Premier League — the game being optimized |
| **GW** | Gameweek; the unit of time. Predictions and plans are indexed by GW |
| **element / element_id** | FPL's identifier for a player (`bootstrap["elements"]`) |
| **bootstrap** | The FPL API's static dataset: players, teams, prices, status |
| **XI** | The 11-player starting lineup from a 15-player squad |
| **Bench** | The 4 players outside the XI |
| **FT / free transfer** | A free squad change. Carries over: `FT[t+1] = min(5, max(0, FT[t] − TR[t]) + 1)`. A hit does not reduce next week's FT |
| **Hit** | A transfer beyond available FTs, costing −4 points |
| **xM** | Expected minutes. In `overrides.json` it is a manual override; derived from `chance_of_playing_this_round` otherwise |
| **xG / xA** | Expected goals / expected assists |
| **BPS** | Bonus Points System — the in-match score that determines bonus points |
| **ICT index** | FPL's Influence–Creativity–Threat composite metric |
| **DGW / BGW** | Double / blank gameweek (a team plays twice or not at all) |
| **Chip** | One-off booster: Bench Boost (BB), Triple Captain (TC), Free Hit (FH), Wildcard (WC) |
| **Bench Boost** | Chip scoring all 15 players |
| **Triple Captain** | Chip tripling the captain's points |
| **Free Hit** | Chip allowing unlimited one-week transfers, squad reverts after |
| **Wildcard** | Chip allowing unlimited permanent transfers |
| **Chip period** | Two per season, split at GW19 |
| **fixture_difficulty** | Engineered per-fixture difficulty rating; blends opponent attack/defence strength with Opta data |
| **strength lookup** | Team attack/defence ratings on FPL's 4-digit scale, matched **by name** across seasons |
| **parity** | The 43-column train/serve/forecast schema invariant |
| **serving path** | The code that produces features at prediction time (`src/inference.py`) |
| **basis check** | Comparison of single-GW vs multi-GW predictions for the same GW |
| **Opta / Stats Perform / The Analyst** | The tactical data provider and its WordPress `sdapi` feed. Season-to-date aggregates only |
| **PPDA** | Passes allowed per defensive action — pressing intensity |
| **Field Tilt** | Territorial dominance metric in the opponent's third |
| **MILP** | Mixed-Integer Linear Program; solved with PuLP + CBC |
| **CBC** | The bundled open-source MILP solver |
| **gap_rel** | Relative optimality tolerance; repo-wide default `1e-4` |
| **walk-forward** | Backtest style: predict GW *t* using data up to *t−1* |
| **sell price** | What FPL actually pays when you sell (half of any rise, plus purchase price) |
| **max-3-per-club** | FPL rule limiting a squad to 3 players from one club |
| **DTO / POD** | Differential / point-of-difference: low-ownership players (engineered as `differential_index`) |
| **Termux / Proot** | The Android Linux environment this runs in |

---

## 20. Known Limitations, Risks, and Open Questions

### Documentation drift (verified)

| Claim in repo docs | Reality in code | Action |
|---|---|---|
| `PROJECT_GUIDE.md`: "39 columns" | **43** (counted from `data/processed/X_features.csv`) | Trust the code |
| `PROJECT_GUIDE.md`: "no environment variables" | 4 env vars exist across 2 modules | Trust the code |
| `PROJECT_GUIDE.md`: "no `.gitignore`", "38 tracked `.pyc`" | `.gitignore` exists; caches untracked (commit `9b8ae5e`) | Stale |
| `PROJECT_GUIDE.md`: "pytest is not used" | pytest runs the suite; 108 tests pass | Stale |
| `PROJECT_KNOWLEDGE.md`: describes `src_bak_20261010_075742/` | Directory no longer exists | Stale |
| `src/elos.py` docstring: validation is in `scripts/validate_elos.py` | Actual file is `scripts/calibrate_elos.py` | One-line doc fix |
| `README.md` license badge: MIT | No `LICENSE` file found | `TODO: verify` |

`PROJECT_GUIDE.md` states "Last updated: 2026-09-28" and "Commit at time of writing: `81abacc`";
latest feature commit is `4a88268` (35 commits; doc-only bookkeeping commits after it are not counted).

### Modeling limitations (documented by the authors)

1. **Opta cannot feed training.** Season-to-date aggregates only; no per-match route. Player-level Opta
   retraining is an open roadmap item (`README.md:123`).
2. **Chips are evaluated independently** — except BB/TC. `solve_milp(chips_enabled=True)` co-optimises
   Bench Boost and Triple Captain timing exactly (commit `840d9ce`). Wildcard and Free Hit remain
   independent in `src/chip_planner.py` (their allocation would need chain-reset variables).
3. **Transfer plan ignores price changes.** Assumes fixed prices; the residual risk is real-world price
   drift between report generation and execution (`transfer_planner.print_results` LIMITATION block).
4. **Accuracy decays with horizon.** Stated as a Phase-3 limitation.
5. **Large horizons strain CBC.** At horizon 8–14 CBC finds a feasible but unproven plan; at 16 with a
   full pool it found none within 120 s. Mitigated by pool shrinking, not solved
   (`src/transfer_planner.py:33-40`). **Measured with chips (2026-10-18):** H=13 chips-ON and the
   identical chips-OFF run are BOTH Feasible at 300s (297.7s vs 306.0s); CBC best 755.5 vs LP bound
   990.6. The open gap is the horizon, not the chip binaries — a GW19 plan is honestly "Feasible",
   and chip gain reported on top of that plan (+19.98 pts in the measured run: BB GW9 +15.60,
   TC GW13 +4.38) is trustworthy as the chip delta, not as a global optimum.
6. **`src/backtest.py` is deliberately simplified.** It predicts each player's mean past
   `total_points` (NaN → `2.0`) rather than re-running the real model — far weaker than the Pillar 3
   plan doc describes.
7. **No success metric is defined or asserted.** `TODO: verify` what MAE/Spearman/Precision@K the owner
   considers acceptable.
8. **Overrides are manual.** `data/overrides.json` is hand-maintained (optionally LLM-assisted). Stale
   entries silently distort minutes expectations.
9. **Ensemble weights are not obviously tuned in-repo.** `scripts/tune_ensemble_weight.py` exists;
   `TODO: verify` whether the committed model artifacts were produced by the current tuning.
10. **Rival EO is a top-N sample, not the whole league.** Geromball 26/27 has ~5000 managers and one
    picks request costs ~0.7 s, so a full sweep is ~59 min; `rival_tracker.py` samples the top
    `--top-n` (default 100). Ownership percentages are therefore "of the top 100", not "of the
    league" — raise `--top-n` only with the time cost in mind.

### Risk register

| Risk | Severity | Why |
|---|---|---|
| Silent feature-schema drift between paths | **High** | Would invalidate every prediction; mitigated only by the parity gate |
| MILP tolerance silently loosened | **High** | A plan could be reported as optimal when it is not; the comment in `optimizer_engine.py` exists precisely because this happened |
| Stale or wrong `fixture_difficulty` from team-ID mismatch | **High** | Historically caused wrong plans; fixed by name-matching, but the fix depends on team-name stability |
| Acting on a stale plan | **Medium** | The plan is built from the last locked GW; manual app changes are invisible |
| Stale docs mislead an agent | **Medium** | `PROJECT_GUIDE.md` contradicts the code on four verified points |
| Stale Opta cache | **Low** | 6 h TTL; blend is a no-op when unusable, which fails silently rather than loudly |
| `colorama` missing from `requirements.txt` | **Low** | Fresh clone breaks `src/fpl_menu.py` |
| Committed virtualenv and large `data/processed/` files | **Low** | Repo bloat; regenerating artifacts dirties the tree |
| No CI | **Medium** | Parity and test regressions reach `main` unnoticed |

### Open questions

- `TODO: verify` — is there a `LICENSE` file, or is the MIT badge aspirational?
- `TODO: verify` — should `colorama` and `pytest` be added to `requirements.txt`?
- `TODO: verify` — intended fidelity of `src/backtest.py`: keep the mean-points stand-in, or implement
  the Pillar 3 walk-forward loop with real model retraining?
- `TODO: verify` — is the Elo work (`src/elos.py`, `scripts/train_with_elo_comparison.py`) meant to be
  adopted or abandoned? It has no caller in the production path.
- `TODO: verify` — what accuracy target defines success, and on which metric?
- `TODO: verify` — two-stage hurdle model and player-level Opta retraining are roadmap items with no
  design in-repo; confirm they are still planned.
- `TODO: verify` — the four current-season snapshot/outcome files under `data/raw/opta/`: is the
  evaluation in `src/opta_snapshots.py --evaluate` producing useful signal?

### Known-unfinished / experimental areas

`src/elos.py`, `src/backtest.py`, and most of `scripts/experiment_*` /
`scripts/reexperiment_oldschool_filtered.py` / `scripts/train_with_elo_comparison.py` /
`scripts/diagnose_lgbm_7season.py` are research code. `Inferred:` they are not in the production
path — nothing in `weekly_report.py` imports them.

---

## 21. Agent Quick-Start Checklist

Before changing anything:

- [ ] Read this file, then `README.md` for install/usage.
- [ ] **Ignore `PROJECT_GUIDE.md` where it contradicts the code** (43 not 39 columns; env vars do
      exist; `.gitignore` exists; pytest is used).
- [ ] Run the test suite:
      `env PYTHONPATH=/usr/local/lib/python3.12/dist-packages:/usr/lib/python3/dist-packages ./venv/bin/python -m pytest tests/ -q -p no:warnings`
      → expect `108 passed`. Never add `-I`.
- [ ] Run `python3 scripts/verify_feature_parity.py --fast` to confirm the current baseline.
- [ ] Confirm the working tree already has modified files under `data/` (overrides, GW7 artifacts) —
      those are the owner's live data. **Do not revert or commit them unless asked.**
- [ ] Note: the repo root contains `PROJECT_CONTEXT.md` (this file), `PROJECT_GUIDE.md`,
      `PROJECT_KNOWLEDGE.md`, `README.md`. Only `PROJECT_CONTEXT.md` is generated by an agent.

Before finishing:

- [ ] Tests pass with the same bridged command.
- [ ] `python3 scripts/verify_feature_parity.py` passes (full, if features changed).
- [ ] `python3 scripts/verify_sorting.py` passes if ordering/rolling logic changed.
- [ ] No `pulp.PULP_CBC_CMD` constructed outside `optimizer_engine.py`.
- [ ] No secret committed or printed; no new env var undocumented in §12.
- [ ] Any docstring or comment invalidated by the change is updated.
- [ ] `git status` reviewed — only intended files changed.

---

## 22. How to Maintain This Document

Update this file when any of the following changes:

| Trigger | Sections to update |
|---|---|
| A new module in `src/` or `scripts/` | §8, §9, §13 |
| A change to the feature schema | §10 (including the 43-column list), §14 |
| A new or renamed CLI flag | §13 |
| A new environment variable or constant | §12 |
| A new external integration or endpoint | §11 |
| A changed test count or runner | §14 |
| A deployment or runtime change | §16 |
| A resolved or newly discovered risk / limitation | §20 |
| A resolved `TODO: verify` | Remove the item; do not leave it stale |

Rules for maintainers:

1. **Evidence over assertion.** Every factual claim should trace to a file path, a command result, or
   an explicit `Inferred:`/`TODO: verify` marker. If you cannot verify it, mark it — never silently
   upgrade a guess to a fact.
2. **Update the date** in the header note when you make a substantive revision.
3. **Keep it in English.** Code, paths, commands verbatim; brief Indonesian is acceptable only in a
   short summary section.
4. **Never add secrets.** Environment variables by name only.
5. **Prefer tables and lists** over prose. This is a reference, not a narrative.
6. **Keep it honest about staleness.** If you cannot re-verify a section, say which parts are
   unverified rather than deleting the caveat.
7. **Do not let it become marketing.** No superlatives; state what the system does and what it does
   not.

---

## Source Files Inspected

Read directly while producing this document:

| Path | What it established |
|---|---|
| `README.md` | Product identity, install/run commands, feature claims, 43-column guarantee, roadmap, license badge |
| `requirements.txt` | Exact dependency pins |
| `.gitignore` | Ignored patterns; env-file and secret handling |
| `PROJECT_GUIDE.md` | Content of the stale agent guide; specific contradictions to flag |
| `PROJECT_KNOWLEDGE.md` | Stale folder summary referencing a deleted backup directory |
| `memory/summary.md` | Prior team-ID mismatch investigation and the storage-sync convention |
| `data/processed/X_features.csv` | Header counted → exactly 43 columns, with exact names and order |
| `src/feature_engine.py` | Rolling/context/clip definitions, `UNSERVED_COLS`, leakage docstring, `build_features` |
| `src/inference.py` | Serving feature contract, `FPL_API`, strength lookup, CLI flags |
| `src/model.py` | Train/val/test seasons, `LEAKY_COLS` guard, no-shuffle policy |
| `src/weekly_report.py` | Full orchestrator sequence (incl. step 14, the rival tracker), `main()` args, pre-flight, basis check, `chip_timing` gated on `chip["avail"]` |
| `src/multi_gw_forecast.py` | Horizon argument, non-recursive design, top-N argument |
| `src/optimizer_engine.py` | `DEFAULT_GAP_REL`, `cbc_solver`, `honest_status`, full MILP formulation, logging policy |
| `src/transfer_planner.py` | FT rule, big-horizon constants, pool construction, baseline, overrides handling, CLI |
| `src/chip_planner.py` | Chip semantics, independent-evaluation limitation, CLI |
| `src/chip_rebuild.py` | Modes and CLI flags |
| `src/wildcard_optimizer.py` | `BENCH_WEIGHT`, CLI flags |
| `src/lineup_optimizer.py` | CLI flags |
| `src/squad_analysis.py` | CLI flags |
| `src/next-gw-summary.py` | CLI flags |
| `src/opta_feed.py` | Season-to-date constraint, endpoints, `DEFAULT_TMCL`, cache TTL, env override, CLI |
| `src/opta_strength.py` | `OPTA_WEIGHT`, `MIN_GAMES`, metric directions, no-op behavior |
| `src/opta_snapshots.py` | Snapshot/outcome design, idempotence key, `outcomes.csv`, CLI |
| `src/press_conference_parser.py` | Anthropic env vars, base URL default, API version header |
| `src/data_loader.py` | `RAW_BASE`, training seasons, `SEASON_FILES` |
| `src/utils.py` | API helpers, sell-price logic, storage category rules and root resolution |
| `src/fpl_menu.py` | Menu structure, subprocess delegation policy, `colorama` import |
| `src/elos.py` | Elo constants; docstring pointing at a non-existent script |
| `src/backtest.py` | Simplified mean-points implementation |
| `src/check_team_mismatches.py` | Presence only |
| `scripts/verify_feature_parity.py` | `main()`, `--gw`, `--fast`, `run_parity()` return contract |
| `scripts/` directory listing | Which scripts are verification vs research |
| `tests/` directory listing | 14 test modules; runner style |
| `docs/superpowers/plans/2026-10-14-fpl-predictor-upgrade.md` | Origin of `transfer_velocity`, overrides, press parser |
| `docs/superpowers/plans/2026-10-15-pillar-3-backtesting-framework.md` | Pillar 3 backtesting intent vs current `backtest.py` |
| `.superpowers/sdd/progress.md`, `todos.md` | Scratch workspace markers (gitignored) |
| `git log --oneline` | 35 commits; latest feature commit `4a88268`; commit history context |
| `.github/`, `Dockerfile`, `Makefile`, `pyproject.toml`, `setup.py` | Confirmed absent |

Commands executed (read-only): `ls` over root/`src`/`scripts`/`tests`/`data`/`models`, `git log
--oneline | wc -l`, `grep -rn "os.environ\|getenv" src/ scripts/`, `grep -n "add_argument"` across
`src/*.py`, and the bridged pytest run
`env PYTHONPATH=/usr/local/lib/python3.12/dist-packages:/usr/lib/python3/dist-packages ./venv/bin/python -m pytest tests/ -q -p no:warnings`
→ `108 passed`.

No file other than `PROJECT_CONTEXT.md` was created or modified while producing this document.
