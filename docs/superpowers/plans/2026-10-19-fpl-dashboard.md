# FPL Dashboard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generate one offline single-file HTML dashboard (`data/processed/dashboard_gw{N}.html`) with four tabs — Akun, Liga, Riwayat, Rencana — reading the already-solved plan from the export JSON.

**Architecture:** One new module `src/html_dashboard.py` holding loader, fetch wrappers, and per-tab string renderers. All data comes from `data/processed/fpl_export_gw{N}.json`; the FPL API supplies only account/history/league and every call is optional. No solver code is touched.

**Tech Stack:** Python 3.12 stdlib + existing `requests`/`pandas`; Chart.js 4.4.1 vendored into `src/assets/`; vanilla CSS/JS.

**Spec:** `docs/superpowers/specs/2026-10-19-fpl-dashboard-design.md`

## Global Constraints

- Never modify `optimizer_engine.py`, `transfer_planner.py`, `chip_planner.py`, `feature_engine.py`, or the 43-column feature contract.
- Never modify `weekly_report.py`. The dashboard is a separate opt-in module.
- Never re-solve the MILP. Read `data/processed/fpl_export_gw{N}.json`.
- No new Python dependencies; stdlib + `requests` + `pandas` only.
- Every API fetch is non-fatal: failure → `None` + one line to stderr; page still renders.
- Charts must work offline: Chart.js inlined, never a CDN `<script src>` at view time.
- UI copy Indonesian; FPL terms stay English (Overall Rank, Free Transfers, Bench Boost, captain, xP).
- Escape **all** data-derived strings before HTML interpolation.
- Responsive down to 390px with no horizontal page scroll.
- Test command: `env PYTHONPATH=/usr/local/lib/python3.12/dist-packages:/usr/lib/python3/dist-packages ./venv/bin/python -m pytest tests/ -q -p no:warnings`
- Baseline suite is `112 passed`; it must stay at or above that.

## Review Focus

1. **Missing export file / unreadable JSON** — a reasonable person expects a clear message naming the path and the command to produce it, not a traceback or a half-written dashboard.
2. **API total failure (no network)** — expected: account fields show `—`, league and history tabs say data unavailable, **plan tab still fully renders** from the export.
3. **Player names containing `&`, `<`, `"` or `'`** — expected: rendered literally, no broken markup, no script injection.
4. **Chip already spent** — expected: `⛔ Sudah dipakai GWn`, not `Tidak disarankan periode ini`.
5. **Chart.js asset missing and CDN unreachable** — expected: history tab falls back to a table, console clean, no dangling script tag.

---

### Task 1: Data loaders and safe fetch wrappers

**Files:**
- Create: `src/html_dashboard.py`
- Test: `tests/test_html_dashboard.py`

**Interfaces:**
- Produces:
  - `load_export(path: str | None, gw: int | None) -> dict` — raises `FileNotFoundError` with the expected path in the message.
  - `safe_fetch(url: str) -> dict | None` — never raises.
  - `pick_export_path(processed_dir: str, gw: int | None) -> str` — explicit gw wins, else newest `fpl_export_gw*.json`.

- [ ] **Step 1: Write the failing tests**

```python
import json, os
import pytest
from html_dashboard import load_export, safe_fetch, pick_export_path

def test_load_export_missing_file_names_the_path(tmp_path):
    with pytest.raises(FileNotFoundError) as e:
        load_export(str(tmp_path / "nope.json"), None)
    assert "nope.json" in str(e.value)
    assert "weekly_report" in str(e.value)

def test_pick_export_path_newest_and_explicit(tmp_path):
    for gw in (7, 8):
        (tmp_path / f"fpl_export_gw{gw}.json").write_text("{}")
    os.utime(tmp_path / "fpl_export_gw7.json", (1, 1))
    os.utime(tmp_path / "fpl_export_gw8.json", (2, 2))
    assert pick_export_path(str(tmp_path), None).endswith("fpl_export_gw8.json")
    assert pick_export_path(str(tmp_path), 7).endswith("fpl_export_gw7.json")

def test_safe_fetch_returns_none_on_connection_error(monkeypatch):
    import html_dashboard as hd
    def boom(*a, **k):
        raise ConnectionError("no net")
    monkeypatch.setattr(hd, "fetch_json", boom)
    assert safe_fetch("https://example.invalid") is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_html_dashboard.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'html_dashboard'`

- [ ] **Step 3: Implement the three functions in `src/html_dashboard.py`**

`pick_export_path` globs `fpl_export_gw*.json`, parses the gw out of the name, returns the max; explicit `gw` short-circuits. `load_export` calls it, opens the file, and on `FileNotFoundError` re-raises with a message naming the path and the command `python src/weekly_report.py`. `safe_fetch(url)` calls `fetch_json(url)` in `try/except Exception`, prints `f"  ⚠️  {url}: {e}"` to stderr, returns `None`. Import `fetch_json` at module top via `from utils import fetch_json` guarded by the same `sys.path` bootstrap `weekly_report.py` already uses (copy its first ~15 lines of path setup).

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_html_dashboard.py -q`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add src/html_dashboard.py tests/test_html_dashboard.py
git commit -m "feat(dashboard): add export loader and non-fatal fetch wrapper"
```

---

### Task 2: Chart.js vendoring with graceful absence

**Files:**
- Create: `src/assets/` (directory) and `src/assets/chart.umd.min.js` (downloaded)
- Modify: `src/html_dashboard.py`
- Test: `tests/test_html_dashboard.py`

**Interfaces:**
- Produces: `chart_js_inline(assets_dir: str | None = None) -> str` — returns the full `<script>…</script>` block, or `""` when unavailable.

- [ ] **Step 1: Write the failing test**

```python
def test_chart_js_inline_reads_local_asset(tmp_path):
    from html_dashboard import chart_js_inline
    p = tmp_path / "chart.umd.min.js"
    p.write_text("window.Chart=function(){};")
    out = chart_js_inline(str(p))
    assert out.startswith("<script>") and "window.Chart" in out and out.endswith("</script>")

def test_chart_js_inline_empty_when_missing(tmp_path):
    from html_dashboard import chart_js_inline
    assert chart_js_inline(str(tmp_path / "absent.js")) == ""
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_html_dashboard.py -q`
Expected: FAIL with `ImportError: cannot import name 'chart_js_inline'`

- [ ] **Step 3: Download the asset once and implement `chart_js_inline`**

Fetch `https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js` (unsandboxed bash) into `src/assets/chart.umd.min.js`; verify it is >100KB and starts with `/*!`.

`chart_js_inline(path)` returns `""` when the file is absent or unreadable; otherwise returns `"<script>" + src + "</script>"`. It must **not** attempt a network fetch — vendoring happens in this task, not at render time.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_html_dashboard.py -q`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add src/assets/chart.umd.min.js src/html_dashboard.py tests/test_html_dashboard.py
git commit -m "feat(dashboard): vendor Chart.js 4.4.1 for offline charts"
```

---

### Task 3: Shell, tabs, theme toggle, escaping

**Files:**
- Modify: `src/html_dashboard.py` (append `DASH_CSS` in this same module — no new CSS file)
- Test: `tests/test_html_dashboard.py`

**Interfaces:**
- Produces:
  - `esc(s: object) -> str` — `html.escape(str(s), quote=True)`.
  - `render_shell(title: str, active: str, panels: dict[str, str], css: str, chart_js: str) -> str`
  - `DASH_CSS: str` — dashboard-only rules appended after `DASHBOARD_CSS`, including `:root[data-theme="dark"]` and `:root[data-theme="light"]` redefinitions of the shared tokens and the pitch/table/tab styles.

- [ ] **Step 1: Write the failing tests**

```python
def test_shell_has_four_tabs_and_escapes_names():
    from html_dashboard import render_shell
    panels = {k: f"<p>{k}</p>" for k in ("akun", "liga", "riwayat", "rencana")}
    html = render_shell('A & B <script>alert(1)</script>', "akun", panels, "", "")
    for t in panels:
        assert f'data-tab="{t}"' in html
        assert f'id="panel-{t}"' in html
    assert "A &amp; B &lt;script&gt;" in html
    assert "<script>alert(1)</script>" not in html

def test_shell_has_theme_toggle_and_media_query():
    from html_dashboard import render_shell, DASH_CSS
    html = render_shell("t", "akun", {"akun": ""}, DASH_CSS, "")
    assert 'id="theme-toggle"' in html
    assert ':root[data-theme="dark"]' in html
    assert "prefers-color-scheme" in html
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_html_dashboard.py -q`
Expected: FAIL with `ImportError: cannot import name 'render_shell'`

- [ ] **Step 3: Implement `esc`, `DASH_CSS`, `render_shell`**

`render_shell` emits `<!doctype html>`, viewport meta, `<title>` from `esc(title)`, `<style>` = `DASHBOARD_CSS + DASH_CSS`, a sticky header with the title and `<button id="theme-toggle">`, a `<nav>` of `<button data-tab="k">` (labels from a module-level `TAB_LABELS = {"akun": "Akun", "liga": "Liga", "riwayat": "Riwayat", "rencana": "Rencana"}`), one `<section id="panel-k">` per panel, `chart_js` before the closing body, and a small inline script that toggles `.active`, writes `data-theme` to `documentElement`, and persists via `localStorage` inside `try/catch`.

`DASH_CSS`: reuse `--bg/--card/--text/--muted/--border/--accent/--gk/--def/--mid/--fwd` from `DASHBOARD_CSS`; add `:root[data-theme="dark"]` (and `"light"`) redefinitions for the tokens the shared CSS only redefines under the media query; add `.tabs`, `.tab.active`, `.panel{display:none}.panel.active{display:block}`, `.pitch`, `.pcard`, `.card`-style tables with `font-variant-numeric: tabular-nums` and `overflow-x:auto`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_html_dashboard.py -q`
Expected: 7 passed

- [ ] **Step 5: Commit**

```bash
git add src/html_dashboard.py tests/test_html_dashboard.py
git commit -m "feat(dashboard): add page shell, tabs and theme toggle"
```

---

### Task 4: Akun and Riwayat tabs

**Files:**
- Modify: `src/html_dashboard.py`
- Test: `tests/test_html_dashboard.py`

**Interfaces:**
- Consumes: `esc`, `safe_fetch`, export `meta`, `squad`.
- Produces:
  - `render_akun(entry: dict | None, export: dict) -> str`
  - `render_riwayat(history: dict | None) -> str`
  - `render_history_table(history: dict | None) -> str` — the no-JS fallback table.

- [ ] **Step 1: Write the failing tests**

```python
def test_akun_uses_api_value_and_bank_never_computed():
    from html_dashboard import render_akun
    export = {"meta": {"free_transfers": 1, "team_id": 8089312}}
    entry = {"name": "Reinnn FC", "player_first_name": "Rafi",
             "summary_overall_rank": 1204883, "summary_overall_points": 512,
             "last_deadline_value": 1005, "last_deadline_bank": 3}
    out = render_akun(entry, export)
    assert "Reinnn FC" in out and "1.204.883" in out and "£100.5m" in out and "£0.3m" in out

def test_akun_without_api_shows_dash_not_a_number():
    from html_dashboard import render_akun
    out = render_akun(None, {"meta": {"free_transfers": 1}})
    assert "—" in out and "perlu koneksi" in out

def test_riwayat_falls_back_to_table():
    from html_dashboard import render_history_table
    hist = {"current": [{"event": 1, "points": 44, "overall_rank": 900000},
                        {"event": 2, "points": 61, "overall_rank": 700000}]}
    out = render_history_table(hist)
    assert "<td>2</td>" in out and "<td>1</td>" in out   # newest GW first
    assert "900.000" in out and "61" in out

def test_riwayat_none_says_unavailable():
    from html_dashboard import render_riwayat
    assert "tidak tersedia" in render_riwayat(None)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_html_dashboard.py -q`
Expected: FAIL with `ImportError: cannot import name 'render_akun'`

- [ ] **Step 3: Implement the three renderers**

`render_akun`: a definition grid; `_num(v)` formats with `f"{v:,}".replace(",", ".")`; price `f"£{v/10:.1f}m"` from API tenths; `None` → `"—"` plus one muted line `⚠️ perlu koneksi internet`. Free transfers from `export["meta"]["free_transfers"]`.

`render_riwayat`: returns a `<canvas id="chart-points">` + `<canvas id="chart-rank">`, **then** the fallback table from `render_history_table` wrapped in `<div id="history-fallback">`, then a `<script>` reading a JSON blob (`json.dumps` of `[[event, points, rank], ...]`, emitted with `</` escaped as `<\/`) that builds a bar chart (points) and a line chart with `scales.y.reverse = true` (rank), and on success sets `document.getElementById('history-fallback').style.display = 'none'`. The script must be inside `if (window.Chart) { ... }`; when Chart is absent the table simply stays visible. When `history` is `None`, return the unavailable paragraph only.

`render_history_table`: `<table>` with columns GW, Poin, OR; newest GW first; `None` → unavailable paragraph.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_html_dashboard.py -q`
Expected: 11 passed

- [ ] **Step 5: Commit**

```bash
git add src/html_dashboard.py tests/test_html_dashboard.py
git commit -m "feat(dashboard): render Akun and Riwayat tabs"
```

---

### Task 5: Liga tab (standings + rival cache)

**Files:**
- Modify: `src/html_dashboard.py`
- Test: `tests/test_html_dashboard.py`

**Interfaces:**
- Produces:
  - `load_rival_cache(experimental_dir: str) -> pandas.DataFrame | None` — newest `rival_ownership_gw*.csv`, `None` if absent.
  - `render_liga(standings: dict | None, team_id: int, rival_df, squad: list[dict]) -> str`

- [ ] **Step 1: Write the failing tests**

```python
def test_liga_shows_my_rank_and_top10():
    from html_dashboard import render_liga
    standings = {"league": {"name": "Geromball"},
                 "standings": {"results": [
                     {"rank": i, "entry": 1000 + i, "entry_name": f"T{i}",
                      "player_name": f"M{i}", "event_total": 50 + i, "total": 600 - i}
                     for i in range(1, 12)]}}
    out = render_liga(standings, 1005, None, [])
    assert "Geromball" in out and "T5" in out
    assert "T11" not in out          # top 10 only

def test_liga_without_cache_says_run_rival_tracker():
    from html_dashboard import render_liga
    out = render_liga(None, 8089312, None, [])
    assert "tidak tersedia" in out and "rival_tracker" in out

def test_liga_differentials_intersect_with_my_squad(tmp_path):
    import pandas as pd
    from html_dashboard import render_liga
    df = pd.DataFrame([{"element_id": 1, "name": "Mine", "ownership_pct": 4.0,
                        "template": True, "differential": True, "n_managers": 50},
                       {"element_id": 2, "name": "Theirs", "ownership_pct": 4.0,
                        "template": False, "differential": True, "n_managers": 50}])
    out = render_liga(None, 8089312, df, [{"element_id": 1, "name": "Mine"}])
    assert "Mine" in out and "Theirs" not in out
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_html_dashboard.py -q`
Expected: FAIL with `ImportError: cannot import name 'render_liga'`

- [ ] **Step 3: Implement `load_rival_cache` and `render_liga`**

`load_rival_cache`: `glob` newest `rival_ownership_gw*.csv` in `data/experimental/`, read with `pd.read_csv`; any failure → `None`.

`render_liga`: league name, my row (match `entry == team_id`) with rank and points behind leader, top-10 table (`rank, entry_name, player_name, event_total, total`). Rival block: template rows (`template == True`) as "Template lawan" and my differentials (cache rows with `differential == True` whose `element_id` is in the export squad ids) as "Differential lu". No cache → paragraph naming `python -m src.rival_tracker` (or `rival_tracker.run`) as the command. No standings → unavailable paragraph.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_html_dashboard.py -q`
Expected: 14 passed

- [ ] **Step 5: Commit**

```bash
git add src/html_dashboard.py tests/test_html_dashboard.py
git commit -m "feat(dashboard): render Liga tab with standings and rival cache"
```

---

### Task 6: Rencana tab — chip cards, transfer table, pitch, xP bars, squad table

**Files:**
- Modify: `src/html_dashboard.py`
- Test: `tests/test_html_dashboard.py`

**Interfaces:**
- Consumes: export `squad`, `squad_fixtures`, `transfer_plan`, `chip_timing`; `history` for burned detection.
- Produces:
  - `chip_state(chip_row: dict, history: dict | None) -> tuple[str, str]` — `(kind, label)` where `kind ∈ {"hold","burned","unavailable","unknown"}`.
  - `render_rencana(export: dict, history: dict | None) -> str`
  - `render_pitch(squad: list[dict], captain: str | None) -> str`
  - `render_bench(squad: list[dict]) -> str` — the 4-card bench strip (called by `render_rencana`).

- [ ] **Step 1: Write the failing tests**

```python
def test_chip_state_distinguishes_burned_from_unadvised():
    from html_dashboard import chip_state
    hist = {"chips": [{"name": "3xc", "event": 7}]}
    assert chip_state({"chip": "Triple Captain", "best_gw": None}, hist)[0] == "burned"
    assert chip_state({"chip": "Free Hit", "best_gw": None}, hist)[0] == "unavailable"
    assert chip_state({"chip": "Triple Captain", "best_gw": None}, None)[0] == "unknown"
    assert chip_state({"chip": "Bench Boost", "best_gw": "gw9", "est_gain": 6.01}, hist)[0] == "hold"

def test_pitch_takes_captain_from_plan_not_squad():
    from html_dashboard import render_pitch
    squad = [{"element_id": 1, "name": "Raya", "position": "GKP", "team": "ARS",
              "price_m": 0.61, "captain": False, "squad_role": "starter",
              "predicted_points_per_gw": {"gw8": 2.5}}]
    out = render_pitch(squad, "Raya")
    assert 'class="pcard cap"' in out and "Raya" in out

def test_rencana_renders_transfer_rows_and_xp():
    from html_dashboard import render_rencana
    export = {"meta": {"next_gw": 8, "horizon": 1}, "squad": [], "squad_fixtures": [],
              "transfer_plan": [{"gw": "gw8", "transfers_out": ["De Cuyper"],
                                 "transfers_in": ["Bogle"], "hit_cost": 0,
                                 "captain": "Haaland"}],
              "chip_timing": [{"chip": "Bench Boost", "best_gw": "gw9", "est_gain": 6.01}]}
    out = render_rencana(export, {"chips": []})
    assert "De Cuyper" in out and "Bogle" in out and "Haaland" in out and "gw9" in out

def test_pitch_escapes_bad_names():
    from html_dashboard import render_pitch, render_bench
    squad = [
        {"element_id": 1, "name": 'A&"B"', "position": "GKP", "team": "ARS",
         "price_m": 0.6, "squad_role": "starter",
         "predicted_points_per_gw": {"gw8": 2.0}},
        {"element_id": 2, "name": "Bench Guy", "position": "MID", "team": "MUN",
         "price_m": 4.5, "squad_role": "bench",
         "predicted_points_per_gw": {"gw8": 0.9}},
    ]
    pitch = render_pitch(squad, 'A&"B"')
    assert 'A&amp;"B"' in pitch and "<svg" in pitch
    assert "Bench Guy" not in pitch
    assert "Bench Guy" in render_bench(squad)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_html_dashboard.py -q`
Expected: FAIL with `ImportError: cannot import name 'chip_state'`

- [ ] **Step 3: Implement `chip_state`, `render_pitch`, `render_rencana`**

`chip_state` maps the FPL chip codes to the export names: `{"3xc": "Triple Captain", "bboost": "Bench Boost", "freehit": "Free Hit", "wildcard": "Wildcard"}` then applies the spec's four-row table.

`render_pitch`: group **starters** by `position` (`GKP/DEF/MID/FWD`, GK at the bottom), emit an SVG with a green gradient rect and one `<g class="pcard [cap]">` per player containing name, `team`, `£{price_m:.1f}m`, and xP for `meta.next_gw`; the captain (matched by name from `transfer_plan`) gets class `cap` and a `C` badge. `render_bench`: separate 4-card horizontal strip, plain `<div class="pcard bench">` cards.

`render_rencana`: chip cards → transfer table (GW, Keluar, Masuk, Hit, Captain) → pitch → bench strip → xP bar chart (sum of starters' `predicted_points_per_gw[gw]` per GW, plain SVG `<rect>`) → full 15-player table (Nama, Pos, Tim, Harga, Own%, xP per GW, Peran).

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_html_dashboard.py -q`
Expected: 17 passed   (Task 1: 3, Task 2: 2, Task 3: 2, Task 4: 4, Task 5: 3, Task 6: 3)

- [ ] **Step 5: Commit**

```bash
git add src/html_dashboard.py tests/test_html_dashboard.py
git commit -m "feat(dashboard): render Rencana tab with chips, transfers and pitch"
```

---

### Task 7: CLI entry point and full-document integration test

**Files:**
- Modify: `src/html_dashboard.py`
- Test: `tests/test_html_dashboard.py`

**Interfaces:**
- Produces: `main(argv=None) -> int`; `build_dashboard(export_path, gw=None, team_id=None, league_id=1348874, out_path=None) -> str`

- [ ] **Step 1: Write the failing tests**

```python
def test_build_dashboard_end_to_end(tmp_path, monkeypatch):
    import json, html_dashboard as hd
    export = {"meta": {"next_gw": 8, "horizon": 1, "team_id": 1, "free_transfers": 1},
              "squad": [{"element_id": 1, "name": "A & B", "position": "GKP",
                         "team": "ARS", "price_m": 0.5, "ownership_pct": 1.0,
                         "squad_role": "starter", "captain": False,
                         "predicted_points_per_gw": {"gw8": 1.0}}],
              "squad_fixtures": [], "transfer_plan": [],
              "chip_timing": [{"chip": "Free Hit", "best_gw": None, "est_gain": None}],
              "all_players": []}
    p = tmp_path / "fpl_export_gw8.json"
    p.write_text(json.dumps(export))
    monkeypatch.setattr(hd, "safe_fetch", lambda url: None)
    monkeypatch.setattr(hd, "load_rival_cache", lambda d: None)
    out = hd.build_dashboard(str(p), out_path=str(tmp_path / "dash.html"))
    text = open(out, encoding="utf-8").read()
    assert "A &amp; B" in text and "<!doctype html>" in text
    for t in ("akun", "liga", "riwayat", "rencana"):
        assert f'id="panel-{t}"' in text

def test_cli_exit_code_on_missing_export(tmp_path, capsys):
    import html_dashboard as hd
    rc = hd.main(["--export", str(tmp_path / "missing.json")])
    assert rc == 2 and "missing.json" in capsys.readouterr().err
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_html_dashboard.py -q`
Expected: FAIL with `ImportError: cannot import name 'build_dashboard'`

- [ ] **Step 3: Implement `build_dashboard` and `main`**

`build_dashboard` calls `load_export`, `safe_fetch` for the three endpoints (only when `team_id`/league defaults resolve), assembles `panels = {"akun": ..., "liga": ..., "riwayat": ..., "rencana": ...}`, calls `render_shell`, inlines `chart_js_inline(...)`, writes UTF-8 to `out_path or f"data/processed/dashboard_gw{next_gw}.html"`, prints the path, returns it.

`main` uses `argparse` with `--export`, `--gw`, `--team-id`, `--league-id` (default 1348874), `--out`, `--open`; returns 0 on success, 2 on `FileNotFoundError`.

- [ ] **Step 4: Run tests to verify they pass, then the whole suite**

Run: `pytest tests/test_html_dashboard.py -q`
Expected: 19 passed

Run: `env PYTHONPATH=/usr/local/lib/python3.12/dist-packages:/usr/lib/python3/dist-packages ./venv/bin/python -m pytest tests/ -q -p no:warnings`
Expected: `131 passed` or more, 0 failed

- [ ] **Step 5: Generate and eyeball the real dashboard**

Run: `python src/html_dashboard.py --team-id 8089312` (unsandboxed; needs API)
Expected: writes `data/processed/dashboard_gw8.html`; open it and confirm all four tabs render, the plan matches `weekly_report_gw8.html`, and at 390px there is no horizontal page scroll.

- [ ] **Step 6: Commit**

```bash
git add src/html_dashboard.py tests/test_html_dashboard.py data/processed/dashboard_gw8.html
git commit -m "feat(dashboard): add CLI entry point and generate GW8 dashboard"
```
