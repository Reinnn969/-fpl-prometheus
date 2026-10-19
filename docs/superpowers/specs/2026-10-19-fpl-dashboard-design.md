# FPL Dashboard — Design

Date: 2026-10-19
Status: awaiting approval
Owner: single-user FPL project (`/root/fpl-predictor`, team 8089312)

## Intent

The weekly HTML report (`data/processed/weekly_report_gw{N}.html`) is a
vertical stack of tables. It answers "what does the model say" but not
"where do I stand" — account stats, mini-league position, and points trend
live in three other places (FPL app, LiveFPL, the terminal).

Build one offline, single-file dashboard that answers all of it in one
screen, in the visual language of LiveFPL: a pitch for the XI, tidy tables
for the numbers, tabs to switch between concerns.

## Goals

1. One `.html` file, opens offline on a phone, no network needed after
   generation.
2. Four tabs: Account Info, Leaderboard, Points History, Transfer Plan &
   Chips.
3. Read the solved plan from the existing export JSON — **never re-solve
   the MILP, never touch the 43-column parity contract**.
4. Responsive: designed at 390px width first. Tables scroll horizontally
   rather than wrap into mush.
5. Non-fatal: every API fetch may fail; the dashboard still renders with
   whatever data exists, and says plainly what is missing.

## Non-goals

- Not replacing `weekly_report.py`'s HTML. Both exist; the old one is
  untouched.
- No build step, no npm, no bundler, no React/Streamlit.
- No live/auto-refresh. The file is a snapshot as of generation.
- No new Python dependencies.

## Anti-goals (these make it a failure even if it renders)

- Dashboard numbers disagreeing with `weekly_report_gw{N}.html` — both
  must describe the same solved plan.
- A blank page, or a chart that silently disappears, when the FPL API is
  down.
- Generic chart-library default blue on a page that is otherwise FPL green.

## Constraints (decided with the owner)

| Choice | Decision |
|---|---|
| Chart library | Chart.js 4.4.1, **vendored inline** into the HTML (~200KB) so it works offline. Fetched once at build time and cached in `src/assets/`. |
| Relationship to existing report | New module, opt-in. `weekly_report.py` is not modified. |
| Language | UI in Indonesian; FPL terms stay English (Overall Rank, Free Transfers, Bench Boost, captain, xP). |
| Rival data | Standings live (1 request). Template/differential from `rival_tracker` cache if present; otherwise the section states it is not available. No 100-request scan. |
| Data source | `data/processed/fpl_export_gw{N}.json` for plan/squad/chips; FPL API for account + history + league. |
| Theme | Light/dark from `prefers-color-scheme`, plus a manual toggle persisted per browser. |
| Transfer tab content | Transfer plan + chip advice, pitch XI/bench/captain, xP-per-GW bars, full 15-player table. |
| Visual reference | LiveFPL.net — pitch-first, dense tables, colour-coded by position. |

## Architecture

One new module: **`src/html_dashboard.py`** (~500 lines). No changes to
`solver`, `transfer_planner`, `chip_planner`, `optimizer_engine`, or
`feature_engine`.

```
entry point
  python src/html_dashboard.py --team-id 8089312 [--gw 8] [--league 1348874]
          [--export PATH] [--out PATH] [--open]

flow
  1. load_export()          read fpl_export_gw{N}.json        (required)
  2. fetch_account()        GET /entry/{id}/                  (optional)
  3. fetch_history()        GET /entry/{id}/history/          (optional)
  4. fetch_league()         GET /leagues-classic/{lid}/standings/ (optional)
  5. load_rivals()          data/rivals/*.json if present     (optional)
  6. render_*()             pure string builders per tab
  7. write                 data/processed/dashboard_gw{N}.html
```

Every fetch returns `None` on any failure and logs one line to stderr. The
renderers accept `None` and emit a muted "data tidak tersedia" row.

### Reuse (do not rewrite)

- `src/utils.py::fetch_json` — retry + User-Agent, already the project's
  fetch helper. **It raises on failure; the dashboard wraps each call** so
  a failed fetch becomes `None` + one stderr line, per the flow below.
- `src/dashboard_style.py::DASHBOARD_CSS` — existing token set (`--bg`,
  `--card`, `--accent`, `--gk/--def/--mid/--fwd`, light+dark blocks).
  Extend with dashboard-only additions appended to a local `DASH_CSS`,
  not by editing the shared file. Note: the shared CSS has
  `@media (prefers-color-scheme: dark)` blocks but **no `:root[data-theme]`
  selectors** — the manual toggle needs `DASH_CSS` to redefine the shared
  tokens under `:root[data-theme="dark"]` and
  `:root[data-theme="light"]`.
- `src/dashboard_style.py::svg_pitch` — renders the XI in FPL app
  orientation (GK bottom) but only name/pts/C/VC, not the LiveFPL-style
  player card the owner asked for. **Build a new pitch renderer in
  `html_dashboard.py`** (LiveFPL-style cards); leave `svg_pitch` untouched
  for the old report.
- `svg_plan_bars` needs `before`/`after` series the export doesn't carry —
  the xP-per-GW chart is single-series and hand-rolled (plain SVG bars,
  no library).
- `svg_chip_bars` is unused here; chip advice renders as cards, per the
  mockup the owner approved.

### Known data shapes (verified against repo)

- Rival cache: **CSV, not JSON** — `rival_tracker.run()` writes
  `data/experimental/rival_ownership_gw{gw}.csv` (columns
  `element_id,owned_by,ownership_pct,eff_owned,eo_pct,template,differential,n_managers,name,pos`).
  Glob for the newest such file; a stray `data/rival_ownership_gw7.csv`
  also exists. `differential` means <10% of sampled managers — to get
  *my* differentials, intersect cache rows with export `squad[]`.
- Export `squad[].captain` / `vice_captain` are **always false** (the
  export writer never sets them); the captain comes from
  `transfer_plan[].captain` for the next GW. The pitch renderer must take
  the captain from there, not from the squad rows.
- Export `position` is `"GKP"/"DEF"/"MID"/"FWD"`; `svg_pitch` wants
  `pos: 1-4`. Map in the new renderer.
- `chip_timing` rows: `{chip, best_gw: "gw9"|null, est_gain: float|null}`.

### Tab contracts

**1. Account Info** — team name, manager name, Overall Rank, total points,
team value, bank, free transfers, chips left this period.

- Team value and bank: **API only** — `/entry/{id}/` fields
  `last_deadline_value` and `last_deadline_bank`. The export's `meta` has
  neither, and summing `squad[].price_m` would use `now_cost` while the
  report uses sell price (`value_total`), which breaks the
  numbers-must-agree anti-goal. API down → render `—` plus
  "perlu koneksi internet". Never substitute a computed number.
- Free transfers: export `meta.free_transfers` (already solved).
- OR / total points: `summary_overall_rank` / `summary_overall_points`,
  fall back to `history.current[-1]`.

**Chip status rule** (fixes a real misstatement): `best_gw: null` in the
export collapses two different states.`history.chips` (already fetched)
distinguishes them:

| Condition | Render |
|---|---|
| `best_gw` non-null | `⏸ Ditahan — GW9 +6.01` |
| `best_gw` null **and** chip appears in `history.chips` | `⛔ Sudah dipakai GW7` |
| `best_gw` null **and** chip absent from `history.chips` | `💤 Tidak disarankan periode ini` |
| history unavailable | `? Tidak disarankan periode ini` (do not claim burned) |

**2. Leaderboard** — my rank in league 1348874, points behind the leader,
top 10 rows (rank, team, manager, GW pts, total). Rival tracker block:
template players (owned by ≥50% of cached managers), my differentials
(owned by me, <10%), from `rival_tracker` cache. Cache absent → block
shows "jalankan `rival_tracker.run` dulu".

**3. Points History** — two Chart.js charts:
- bar: points per GW (`history.current[].points`)
- line (inverted Y): overall rank per GW (`history.current[].overall_rank`)

**4. Transfer Plan & Chips** — in order:
- chip advice cards (from export `chip_timing`; `best_gw: null` renders as
  "tidak disarankan periode ini")
- transfer table per GW: out → in, hit, captain
- pitch (XI + bench) with xP and captain badge
- xP per GW bar chart (sum of starters per GW, from `squad[].predicted_points_per_gw`)
- full 15-player table: name, pos, team, price, ownership, xP per GW, role

### Layout / visual

- Sticky top bar: team name + GW badge on the left, theme toggle on the
  right. Below it, a horizontally scrollable tab strip.
- Tabs are `<button data-tab>`, panels are `<section>`, toggled by 6 lines
  of vanilla JS. No hash routing.
- Pitch: green gradient surface, position-coloured pills, white cards with
  name / team / xP. Captain gets a `C` badge, vice `V`.
- Tables: `font-variant-numeric: tabular-nums`, sticky header, right-aligned
  numerics, zebra striping, 1px borders from `--border`.
- Numbers formatted with `Intl.NumberFormat` (`.`, thousands) so 1,204,883
  reads correctly in Indonesian locale.
- Mobile: single column; tables get `overflow-x:auto` with `-webkit-overflow-scrolling:touch`.
  Touch targets ≥44px on the tab strip and toggle.

### Theme toggle

`data-theme` on `<html>`, initial value from `localStorage` else
`prefers-color-scheme`. Both redefinitions exist: `@media (prefers-color-scheme: dark)`
guarded by `:root:not([data-theme="light"])`, and `:root[data-theme="dark"]`.
Toggle writes localStorage inside `try/catch`; failure is ignored.

### Chart.js vendoring

At generation: if `src/assets/chart.umd.min.js` exists use it; else fetch
`https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js` once,
write it to that path, and inline it. If the fetch also fails, the page
renders **without** charts and the history tab shows the numbers as a
table instead — never a broken `<script>` reference. The asset is
committed so later runs are fully offline.

## What I'm deciding without asking

- **Chart.js version pinned** to 4.4.1 and committed in-repo; no CDN at
  view time. First generation needs network (run unsandboxed).
- **Tab order** Account → Leaderboard → History → Plan; the plan is the
  reason the page exists, but it is the longest tab, so it goes last.
  Tab labels translated to Indonesian (Akun, Liga, Riwayat, Rencana).
- **CLI defaults**: `--gw` and `--team-id` default to `meta.next_gw` /
  `meta.team_id` from the export; `--league-id` defaults to 1348874.
  `--open` launches `xdg-open`, no-op if unavailable.
- **No per-GW squad history**: the export only holds the next-GW plan, so
  the pitch is the solved squad. Historical points come from the API only.
- **Number formatting**: `Intl.NumberFormat('id-ID')` for ranks/points,
  prices as `£{x:.1f}m`.

## What is left to the builder

- Exact Rival Tracker cache field names — read `src/rival_tracker.py` first
  and adapt; the design only fixes what the block must display.
- Whether to place the xP bar chart above or below the pitch (start below).
- Copy for empty states; keep it short and Indonesian.

## Verification

- `python src/html_dashboard.py --team-id 8089312` writes one file, opens
  in a browser, all four tabs render.
- Numbers in the plan tab identical to `weekly_report_gw8.html` (same
  solved plan, read from the same export).
- Disconnect network (or block the FPL host): page still renders, with
  "data tidak tersedia" in account/league/history.
- Delete `src/assets/chart.umd.min.js` and block the CDN: history tab falls
  back to a table, no JS error in console.
- 390px viewport: no horizontal page scroll; tables scroll inside their box.
- Existing suite still green: `112 passed` (dashboard touches no solver
  code, so this is a regression guard, not new coverage).
- One new test file `tests/test_html_dashboard.py`: export with missing
  optional keys renders; `None` API results render; HTML has no unescaped
  `</script>` from player names; all four tab ids present.
