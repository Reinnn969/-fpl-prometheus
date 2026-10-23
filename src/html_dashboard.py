"""html_dashboard.py — offline single-file FPL dashboard.

Reads the already-solved plan from data/processed/fpl_export_gw{N}.json and
adds live-but-optional FPL API data (account, history, league standings).
Never re-solves the MILP, never touches the feature pipeline.

Usage:  python src/html_dashboard.py --team-id 8089312
Output: data/processed/dashboard_gw{N}.html (fully offline single file)
"""
import glob
import html as _html
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))

from utils import fetch_json, FPL_API  # noqa: E402
from dashboard_style import DASHBOARD_CSS  # noqa: E402

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets")
CHARTJS_LOCAL = os.path.join(ASSETS_DIR, "chart.umd.min.js")
LEAGUE_ID_DEFAULT = 1348874  # Geromball

TAB_LABELS = {"akun": "Akun", "liga": "Liga", "riwayat": "Riwayat", "rencana": "Rencana"}

# FPL chip codes used by /entry/{id}/history/chips -> export chip names.
CHIP_CODES = {"3xc": "Triple Captain", "bboost": "Bench Boost",
              "freehit": "Free Hit", "wildcard": "Wildcard"}


def esc(s):
    """Escape any value for HTML text/attribute context."""
    return _html.escape(str(s), quote=True)


def pick_export_path(processed_dir, gw=None):
    """Explicit gw wins; otherwise the newest fpl_export_gw*.json by gw number."""
    if gw is not None:
        return os.path.join(processed_dir, f"fpl_export_gw{gw}.json")
    candidates = []
    for p in glob.glob(os.path.join(processed_dir, "fpl_export_gw*.json")):
        m = re.search(r"fpl_export_gw(\d+)\.json$", p)
        if m:
            candidates.append((int(m.group(1)), p))
    if not candidates:
        raise FileNotFoundError(os.path.join(processed_dir, "fpl_export_gw*.json"))
    return max(candidates)[1]


def load_export(path=None, gw=None):
    """Read the export JSON written by weekly_report.py. Required input."""
    if path is None:
        path = pick_export_path(PROCESSED_DIR, gw)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} tidak ada. Jalankan `python src/weekly_report.py` dulu "
            "untuk membuat export plan terbaru.")
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        raise FileNotFoundError(
            f"{path} tidak bisa dibaca ({e}). Jalankan `python src/weekly_report.py` "
            "dulu untuk membuat export plan terbaru.") from e


def safe_fetch(url):
    """fetch_json that never raises: failure -> None + one stderr line."""
    try:
        return fetch_json(url)
    except Exception as e:  # noqa: BLE001 — any failure must degrade, not crash
        print(f"  ⚠️  {url}: {e}", file=sys.stderr)
        return None


def chart_js_inline(path=CHARTJS_LOCAL):
    """Inline the vendored Chart.js build, or "" when unavailable.

    Vendoring happens at build time (download once into src/assets/); this
    never fetches from the network, so the generated page stays offline-safe.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            src = f.read()
    except OSError:
        return ""
    if not src.strip():
        return ""
    return "<script>" + src + "</script>"


# ---------------------------------------------------------------------------
# Styling — dashboard-only rules on top of the shared token set.
#
# The shared CSS redefines its dark tokens only inside
# @media (prefers-color-scheme: dark), so the manual toggle needs explicit
# :root[data-theme] blocks. Those duplicate the shared dark values on purpose:
# a single source would require editing dashboard_style.py, which the weekly
# report also consumes.
# ---------------------------------------------------------------------------

_DARK_TOKENS = """
  --bg: #14171c; --card: #20242b; --card-2: #262b33;
  --text: #e8ecf1; --muted: #9aa7b6; --border: #333a44; --head-bg: #2c323b;
  --accent: #7fce84; --accent-text: #0d1f0e; --accent-soft: #203324;
  --gk: #8fc8ff; --def: #a4d9a7; --mid: #ffb35c; --fwd: #ff9b95;
  --pitch-a: #20583c; --pitch-b: #1c4f36; --pitch-line: rgba(255,255,255,.45);
"""

_LIGHT_TOKENS = """
  --bg: #eef1f5; --card: #ffffff; --card-2: #f7f9fb;
  --text: #1a1a1a; --muted: #5f6b7a; --border: #dbe0e6; --head-bg: #eceff3;
  --accent: #2e7d32; --accent-text: #ffffff; --accent-soft: #e4f0e5;
  --gk: #1565c0; --def: #2e7d32; --mid: #c2410c; --fwd: #c62828;
  --pitch-a: #3f9c58; --pitch-b: #378a4d; --pitch-line: rgba(255,255,255,.55);
"""

DASH_CSS = ("""
:root[data-theme="dark"] {__DARK__}
:root[data-theme="light"] {__LIGHT__}

* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text);
       font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
                    Helvetica, Arial, sans-serif; }

.topbar { position: sticky; top: 0; z-index: 20; display: flex;
          align-items: center; justify-content: space-between; gap: 12px;
          padding: 10px 16px; background: var(--card);
          border-bottom: 1px solid var(--border); }
.topbar h1 { font-size: 1rem; margin: 0; font-weight: 650; }
#theme-toggle { min-width: 44px; min-height: 44px; border-radius: 10px;
                border: 1px solid var(--border); background: var(--card-2);
                color: var(--text); font-size: 1.1rem; cursor: pointer; }

nav.tabs { position: sticky; top: 65px; z-index: 19; display: flex;
           gap: 6px; padding: 8px 12px; background: var(--bg);
           border-bottom: 1px solid var(--border); overflow-x: auto;
           scrollbar-width: none; }
nav.tabs::-webkit-scrollbar { display: none; }
.tab { flex: 0 0 auto; min-height: 44px; padding: 0 18px; border-radius: 999px;
       border: 1px solid var(--border); background: var(--card);
       color: var(--muted); font-size: .9rem; font-weight: 600; cursor: pointer; }
.tab.active { background: var(--accent); color: var(--accent-text);
              border-color: var(--accent); }

main { padding: 14px 16px 48px; max-width: 1100px; margin: 0 auto; }
.panel { display: none; }
.panel.active { display: block; }

.card { background: var(--card); border: 1px solid var(--border);
        border-radius: 14px; padding: 14px 16px; margin-bottom: 14px; }
.card > h2 { font-size: .95rem; margin: 0 0 12px; color: var(--muted);
             text-transform: uppercase; letter-spacing: .04em; }

.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
        gap: 10px; }
.stat { background: var(--card-2); border: 1px solid var(--border);
        border-radius: 12px; padding: 10px 12px; }
.stat .k { font-size: .72rem; color: var(--muted); text-transform: uppercase;
           letter-spacing: .04em; }
.stat .v { font-size: 1.25rem; font-weight: 700; margin-top: 4px;
           font-variant-numeric: tabular-nums; }
.stat .v.dash { color: var(--muted); font-weight: 400; }

.table-wrap { overflow-x: auto; -webkit-overflow-scrolling: touch; }
table { width: 100%; border-collapse: collapse; font-size: .86rem;
        font-variant-numeric: tabular-nums; }
th, td { padding: 8px 10px; border-bottom: 1px solid var(--border);
         text-align: left; white-space: nowrap; }
th { background: var(--head-bg); color: var(--muted); font-size: .74rem;
     text-transform: uppercase; letter-spacing: .03em; }
td.n, th.n { text-align: right; }
tbody tr:nth-child(even) { background: var(--card-2); }

.pitch { border-radius: 14px; overflow: hidden; background: var(--pitch-b);
         padding: 10px 6px; }
.pitch svg { display: block; width: 100%; height: auto; }
.pcard-name { font-size: 12px; font-weight: 650; }
.pcard-meta { font-size: 10px; opacity: .85; }

.bench { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px;
         margin-top: 10px; }
@media (max-width: 520px) { .bench { grid-template-columns: repeat(2, 1fr); } }
.pcard { background: var(--card); border: 1px solid var(--border);
         border-radius: 10px; padding: 8px 10px; text-align: center; }
.pcard .n { font-size: .82rem; font-weight: 650; }
.pcard .m { font-size: .7rem; color: var(--muted); }

.chipgrid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
            gap: 10px; }
.chipcard { border-radius: 12px; padding: 12px; border: 1px solid var(--border);
            background: var(--card-2); }
.chipcard .t { font-weight: 650; font-size: .88rem; }
.chipcard .s { font-size: .78rem; color: var(--muted); margin-top: 4px; }
.chipcard.hold { border-color: var(--accent); background: var(--accent-soft); }
.chipcard.burned { opacity: .6; }

.muted { color: var(--muted); font-size: .84rem; }
""").replace("__DARK__", _DARK_TOKENS).replace("__LIGHT__", _LIGHT_TOKENS)


def render_shell(title, active, panels, css="", chart_js=""):
    """Full standalone document: sticky header, tab strip, one section per panel."""
    tabs = "".join(
        f'<button class="tab{" active" if k == active else ""}" data-tab="{k}">'
        f"{esc(TAB_LABELS.get(k, k))}</button>"
        for k in panels)
    sections = "".join(
        f'<section class="panel{" active" if k == active else ""}" id="panel-{k}">'
        f"{html}</section>"
        for k, html in panels.items())

    js = """
(function () {
  var root = document.documentElement;
  var saved = null;
  try { saved = localStorage.getItem('fpl-theme'); } catch (e) {}
  if (saved) root.setAttribute('data-theme', saved);

  // With no stored choice the page follows the OS, so `data-theme` is unset.
  // Resolve the current theme from matchMedia or the first click does nothing
  // on a dark-preference device.
  function currentTheme() {
    var attr = root.getAttribute('data-theme');
    if (attr) { return attr; }
    return (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches)
      ? 'dark' : 'light';
  }

  document.getElementById('theme-toggle').addEventListener('click', function () {
    var next = currentTheme() === 'dark' ? 'light' : 'dark';
    root.setAttribute('data-theme', next);
    try { localStorage.setItem('fpl-theme', next); } catch (e) {}
  });

  var tabs = document.querySelectorAll('.tab');
  for (var i = 0; i < tabs.length; i++) {
    tabs[i].addEventListener('click', function () {
      var id = this.getAttribute('data-tab');
      var all = document.querySelectorAll('.tab, .panel');
      for (var j = 0; j < all.length; j++) { all[j].classList.remove('active'); }
      this.classList.add('active');
      document.getElementById('panel-' + id).classList.add('active');
    });
  }
})();
"""
    return (
        "<!doctype html><html lang='id'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{esc(title)}</title><style>{DASHBOARD_CSS}{css}</style></head><body>"
        f"<header class='topbar'><h1>{esc(title)}</h1>"
        "<button id=\"theme-toggle\" aria-label='Ganti tema'>◐</button></header>"
        f"<nav class='tabs'>{tabs}</nav><main>{sections}</main>"
        f"{chart_js}<script>{js}</script></body></html>"
    )


# ---------------------------------------------------------------------------
# Tab: Akun
# ---------------------------------------------------------------------------

def _num(v):
    """1000 -> '1.000' (Indonesian thousands separator)."""
    try:
        return f"{int(v):,}".replace(",", ".")
    except (TypeError, ValueError):
        return None


def _price_m(tenths):
    """API prices are in tenths of a million: 1005 -> '£100.5m'."""
    try:
        return f"£{float(tenths) / 10.0:.1f}m"
    except (TypeError, ValueError):
        return None


def _stat(label, value, dash=False):
    cls = "v dash" if dash else "v"
    return (f'<div class="stat"><div class="k">{esc(label)}</div>'
            f'<div class="{cls}">{value}</div></div>')


def _export_money(v):
    """Export money is already in £m (100.3), unlike the API's tenths."""
    try:
        return f"£{float(v):.1f}m"
    except (TypeError, ValueError):
        return None


def _ft_note(meta, ft_html):
    """Flag a disagreement between the FT the plan used and the API's count.

    The plan is driven by whatever FT number the operator supplied (a CLI flag
    or a prompt), and that number decides real recommendations: with FT=1 the
    solver sells Saka, with FT=0 it does not. The API's own roll rule can
    disagree — it did on GW8 — so the panel must show both rather than
    presenting a hand-typed figure as fact.
    """
    api_ft = meta.get("api_free_transfers")
    used = meta.get("free_transfers")
    try:
        api_ft = int(api_ft) if api_ft is not None else None
        used = int(used) if used is not None else None
    except (TypeError, ValueError):
        return ""
    if api_ft is None or used is None or api_ft == used:
        return ""
    return (f'<p class="muted">⚠️ FT dipakai untuk plan: <b>{used}</b>, '
            f'tapi API FPL menyebut <b>{api_ft}</b> — beda. Cek aplikasi FPL '
            f'sebelum eksekusi.</p>')


def render_akun(entry, export):
    """Account summary. Value/bank prefer the SOLVED squad in the export.

    `last_deadline_value` is the value at the last deadline, so a transfer made
    after it (Wissa -> Evanilson on GW8) leaves the API figure stale: it showed
    £101.7m while the plan, correctly priced at sell value, worked from
    £100.7m. One dashboard must not display two budgets, so the export wins
    and the API is only the fallback for legacy/offline exports.
    """
    meta = export.get("meta") or {}
    ft = _num(meta.get("free_transfers"))
    ft_html = ft if ft is not None else "—"

    export_value = _export_money(meta.get("squad_value_m"))
    export_bank = _export_money(meta.get("bank_m"))
    has_export_money = export_value is not None

    if not entry and not has_export_money:
        cards = (_stat("Overall Rank", "—", True) + _stat("Total Poin", "—", True)
                 + _stat("Team Value", "—", True) + _stat("Bank", "—", True)
                 + _stat("Free Transfers", ft_html))
        return (f'<div class="card"><h2>Informasi Akun</h2><div class="grid">{cards}</div>'
                '<p class="muted">⚠️ perlu koneksi internet untuk data akun.</p>'
                f'{_ft_note(meta, ft_html)}</div>')

    if not entry:
        rank = pts = "—"
        value = export_value
        bank = export_bank or "—"
        manager = ""
        title = "Informasi Akun"
        note = _ft_note(meta, ft_html)
    else:
        rank = _num(entry.get("summary_overall_rank")) or "—"
        pts = _num(entry.get("summary_overall_points")) or "—"
        value = export_value or _price_m(entry.get("last_deadline_value"))
        bank = export_bank or _price_m(entry.get("last_deadline_bank"))
        manager = " ".join(x for x in (entry.get("player_first_name"),
                                       entry.get("player_last_name")) if x)
        title = esc(entry.get("name") or "—")
        if manager:
            title += f' <span class="muted">({esc(manager)})</span>'
        note = _ft_note(meta, ft_html)

    cards = (_stat("Overall Rank", rank) + _stat("Total Poin", pts)
             + _stat("Team Value", value or "—") + _stat("Bank", bank or "—")
             + _stat("Free Transfers", ft_html))
    return (f'<div class="card"><h2>{title}</h2><div class="grid">{cards}</div>'
            f'{note}</div>')


# ---------------------------------------------------------------------------
# Tab: Riwayat
# ---------------------------------------------------------------------------

_UNAVAILABLE = ('<div class="card"><p class="muted">Data tidak tersedia '
                '(API FPL tidak terjangkau).</p></div>')


def _history_rows(history):
    """[[event, points, rank], ...] ascending by GW, from history.current."""
    if not history:
        return []
    rows = []
    for g in history.get("current") or []:
        try:
            rows.append([int(g.get("event")), int(g.get("points") or 0),
                         g.get("overall_rank")])
        except (TypeError, ValueError):
            continue
    return sorted(rows, key=lambda r: r[0])


def render_history_table(history):
    """No-JS fallback: the same numbers as the charts, newest GW first."""
    rows = _history_rows(history)
    if not rows:
        return _UNAVAILABLE
    body = "".join(
        f"<tr><td>{gw}</td><td class='n'>{pts}</td>"
        f"<td class='n'>{(rank and _num(rank)) or '—'}</td></tr>"
        for gw, pts, rank in reversed(rows))
    return ('<div class="card"><h2>Riwayat Poin</h2><div class="table-wrap"><table>'
            "<thead><tr><th>GW</th><th class='n'>Poin</th><th class='n'>Overall Rank</th>"
            f"</tr></thead><tbody>{body}</tbody></table></div></div>")


def render_riwayat(history):
    """Points trend + OR trend. Charts hide the fallback table when they draw."""
    rows = _history_rows(history)
    if not rows:
        return _UNAVAILABLE

    payload = json.dumps(rows).replace("</", "<\\/")
    js = """
(function () {
  // Chart.js is inlined at the end of <body>, i.e. AFTER this panel. Defer
  // drawing to DOMContentLoaded or window.Chart is still undefined here.
  function draw() {
  var data = __DATA__;
  var fb = document.getElementById('history-fallback');
  if (!window.Chart || !data.length) { return; }
  if (fb) { fb.style.display = 'none'; }
  var labels = data.map(function (r) { return 'GW' + r[0]; });

  new window.Chart(document.getElementById('chart-points'), {
    type: 'bar',
    data: { labels: labels, datasets: [{ label: 'Poin', data: data.map(function (r) { return r[1]; }) }] },
    options: { responsive: true, plugins: { legend: { display: false } } }
  });

  new window.Chart(document.getElementById('chart-rank'), {
    type: 'line',
    data: { labels: labels, datasets: [{ label: 'Overall Rank', data: data.map(function (r) { return r[2]; }), tension: .3 }] },
    options: { responsive: true, plugins: { legend: { display: false } },
               scales: { y: { reverse: true } } }
  });
  }
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', draw);
  } else { draw(); }
})();
""".replace("__DATA__", payload)

    return ('<div class="card"><h2>Riwayat Poin per GW</h2>'
            '<canvas id="chart-points" height="180"></canvas></div>'
            '<div class="card"><h2>Riwayat Overall Rank</h2>'
            '<canvas id="chart-rank" height="180"></canvas></div>'
            f'<div id="history-fallback">{render_history_table(history)}</div>'
            f"<script>{js}</script>")


# ---------------------------------------------------------------------------
# Tab: Liga
# ---------------------------------------------------------------------------

EXPERIMENTAL_DIR = os.path.join(os.path.dirname(__file__), "..",
                                "data", "experimental")


def load_rival_cache(experimental_dir=None):
    """Newest rival_ownership_gw*.csv from rival_tracker.run(), or None."""
    d = experimental_dir or EXPERIMENTAL_DIR
    candidates = []
    for p in glob.glob(os.path.join(d, "rival_ownership_gw*.csv")):
        m = re.search(r"rival_ownership_gw(\d+)\.csv$", p)
        if m:
            candidates.append((int(m.group(1)), p))
    if not candidates:
        return None
    try:
        import pandas as pd
        return pd.read_csv(max(candidates)[1])
    except Exception:  # noqa: BLE001 — a corrupt cache must not kill the page
        return None


def render_liga(standings, team_id, rival_df, squad, entry=None, league_id=None):
    """Mini-league standings + rival template/differential from the cache.

    The standings endpoint returns ONE page (50 rows). A league larger than
    that may not contain the manager at all, so the personal rank falls back
    to entry["leagues"]["classic"][..]["entry_rank"] — already fetched, no
    paging.
    """
    out = []

    if standings:
        league_name = ((standings.get("league") or {}).get("name")) or "Mini-league"
        results = (standings.get("standings") or {}).get("results") or []
        me = next((r for r in results if r.get("entry") == team_id), None)
        league_meta = None
        for c in ((entry or {}).get("leagues") or {}).get("classic") or []:
            if league_id is None or c.get("id") == league_id:
                league_meta = c
                break

        head = f'<div class="card"><h2>{esc(league_name)}</h2>'
        my_rank = (me or {}).get("rank") or (league_meta or {}).get("entry_rank")
        my_total = ((me or {}).get("total") or (league_meta or {}).get("total")
                    or (entry or {}).get("summary_overall_points"))
        prev_rank = (league_meta or {}).get("entry_last_rank")

        if my_rank:
            leader_total = max((r.get("total") or 0) for r in results) if results else 0
            gap = (leader_total - my_total) if my_total is not None else None
            delta = (prev_rank - my_rank) if prev_rank else None
            head += ('<div class="grid">'
                     + _stat("Posisi", _num(my_rank) or "—")
                     + _stat("Total Poin", _num(my_total) or "—")
                     + _stat("Selisih dari Puncak", _num(gap) or "—")
                     + _stat("Rank Sebelumnya", _num(prev_rank) or "—")
                     + _stat("Perubahan", ("▲ " if delta and delta > 0 else
                                           "▼ " if delta and delta < 0 else "—")
                             + (_num(abs(delta)) if delta else ""))
                     + "</div>")
        else:
            head += '<p class="muted">Posisi tim lu tidak tersedia.</p>'

        rows = "".join(
            f"<tr><td>{_num(r.get('rank'))}</td>"
            f"<td>{esc(r.get('entry_name') or '—')}</td>"
            f"<td>{esc(r.get('player_name') or '—')}</td>"
            f"<td class='n'>{_num(r.get('event_total')) or '—'}</td>"
            f"<td class='n'>{_num(r.get('total')) or '—'}</td></tr>"
            for r in results[:10])
        head += ('<div class="table-wrap"><table><thead><tr><th>#</th><th>Tim</th>'
                 "<th>Manajer</th><th class='n'>GW</th><th class='n'>Total</th>"
                 f"</tr></thead><tbody>{rows}</tbody></table></div></div>")
        out.append(head)
    else:
        out.append('<div class="card"><p class="muted">Data mini-league tidak '
                   "tersedia (API FPL tidak terjangkau).</p></div>")

    if rival_df is not None and len(rival_df):
        tpl = rival_df[rival_df["template"] == True] if "template" in rival_df else rival_df.iloc[0:0]  # noqa: E712
        my_ids = {p.get("element_id") for p in (squad or [])}
        diff = (rival_df[(rival_df["differential"] == True)  # noqa: E712
                         & (rival_df["element_id"].isin(my_ids))]
                if "differential" in rival_df else rival_df.iloc[0:0])

        def _rows(df):
            return "".join(
                f"<tr><td>{esc(r.get('name') or '?')}</td>"
                f"<td class='n'>{_num(r.get('owned_by')) or '—'}</td>"
                f"<td class='n'>{float(r.get('ownership_pct') or 0):.1f}%</td></tr>"
                for _, r in df.sort_values("ownership_pct", ascending=False).iterrows())

        n = _num(rival_df["n_managers"].iloc[0]) if "n_managers" in rival_df else "?"
        out.append(
            '<div class="card"><h2>Rival Tracker</h2>'
            f'<p class="muted">Dari {esc(n)} manajer di mini-league.</p>'
            '<h3 class="muted">Template lawan</h3><div class="table-wrap"><table>'
            "<thead><tr><th>Pemain</th><th class='n'>Dimiliki</th>"
            f"<th class='n'>%</th></tr></thead><tbody>{_rows(tpl)}</tbody></table></div>"
            '<h3 class="muted">Differential lu</h3><div class="table-wrap"><table>'
            "<thead><tr><th>Pemain</th><th class='n'>Dimiliki</th>"
            f"<th class='n'>%</th></tr></thead><tbody>{_rows(diff) or '<tr><td colspan=3>—</td></tr>'}</tbody></table></div></div>")
    elif rival_df is None:
        out.append('<div class="card"><h2>Rival Tracker</h2><p class="muted">'
                   "Cache rival belum ada. Jalankan <code>python -m "
                   "src.rival_tracker</code> (atau <code>rival_tracker.run</code>) "
                   "dulu untuk mengisi template &amp; differential.</p></div>")
    else:
        out.append('<div class="card"><h2>Rival Tracker</h2><p class="muted">'
                   "Cache rival kosong.</p></div>")

    return "".join(out)


# ---------------------------------------------------------------------------
# Tab: Rencana
# ---------------------------------------------------------------------------

_POS_ORDER = {"GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}


def chip_state(chip_row, history):
    """(kind, label) for one export chip_timing row.

    best_gw=null collapses two different states — spent vs simply not advised.
    The API history.chips (already fetched) tells them apart; without it we
    never claim a chip was burned.
    """
    chip = chip_row.get("chip") or "?"
    best = chip_row.get("best_gw")
    gain = chip_row.get("est_gain")

    if best:
        label = f"⏸ Ditahan — {best.upper()}"
        if gain is not None:
            label += f" (+{float(gain):.2f} chip pts)"
        return "hold", label

    used = {CHIP_CODES.get((c or {}).get("name")) for c in ((history or {}).get("chips") or [])}
    if history is not None and chip in used:
        gws = [int(c["event"]) for c in (history.get("chips") or [])
               if CHIP_CODES.get((c or {}).get("name")) == chip and c.get("event")]
        return "burned", f"⛔ Sudah dipakai GW{min(gws)}" if gws else "⛔ Sudah dipakai"

    if history is None:
        return "unknown", "💤 Tidak disarankan periode ini"
    return "unavailable", "💤 Tidak disarankan periode ini"


def render_chip_cards(chip_timing, history):
    cards = []
    for row in chip_timing or []:
        kind, label = chip_state(row, history)
        cards.append(f'<div class="chipcard {kind}"><div class="t">{esc(row.get("chip"))}</div>'
                     f'<div class="s">{esc(label)}</div></div>')
    if not cards:
        return ""
    return '<div class="card"><h2>Saran Chip</h2><div class="chipgrid">' \
           + "".join(cards) + "</div></div>"


def _fmt_prices(prices):
    """'£11.8m' / '£11.8m, £8.0m' / '' when unknown."""
    try:
        vals = [float(x) for x in (prices or [])]
    except (TypeError, ValueError):
        return ""
    if not vals:
        return ""
    return ", ".join(f"£{v:.1f}m" for v in vals)


def render_transfer_table(transfer_plan):
    if not transfer_plan:
        return ('<div class="card"><h2>Rencana Transfer</h2>'
                '<p class="muted">Tidak ada transfer yang direkomendasikan.</p></div>')

    def _cell(names, prices):
        names = names or []
        if not names:
            return "—"
        shown = _fmt_prices(prices)
        if not shown:
            return esc(", ".join(names))
        # Pair each name with its price when the counts line up.
        ps = [p for p in (prices or [])]
        if len(ps) == len(names):
            return esc(", ".join(
                f"{n} ({float(p):.1f}m)" for n, p in zip(names, ps)))
        return esc(", ".join(names)) + f" <span class='muted'>({shown})</span>"

    rows = "".join(
        f"<tr><td>{esc((p.get('gw') or '').upper())}</td>"
        f"<td>{_cell(p.get('transfers_out'), p.get('out_prices_m'))}</td>"
        f"<td>{_cell(p.get('transfers_in'), p.get('in_prices_m'))}</td>"
        f"<td class='n'>{int(p.get('hit_cost') or 0)}</td>"
        f"<td>{esc(p.get('captain') or '—')} 🧢</td></tr>"
        for p in transfer_plan)
    return ('<div class="card"><h2>Rencana Transfer</h2><div class="table-wrap"><table>'
            "<thead><tr><th>GW</th><th>Keluar (jual)</th><th>Masuk (beli)</th>"
            f"<th class='n'>Hit</th><th>Captain</th></tr></thead><tbody>{rows}</tbody>"
            "</table></div></div>")


def _xP_for(p, gw_col):
    try:
        return float((p.get("predicted_points_per_gw") or {}).get(gw_col) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def render_pitch(squad, captain=None, gw_col=None):
    """LiveFPL-style pitch: green surface, one card per starter, GK at bottom."""
    starters = [p for p in (squad or []) if p.get("squad_role") == "starter"]
    if not starters:
        return ""
    gw_col = gw_col or next(iter(starters[0].get("predicted_points_per_gw") or {}), "")

    # pitch coordinates: GK row at the bottom, then DEF, MID, FWD upward
    def _ring(pos):
        return sorted((p for p in starters if p.get("position") == pos),
                      key=lambda p: p.get("element_id") or 0)

    bands = [("FWD", _ring("FWD")), ("MID", _ring("MID")),
             ("DEF", _ring("DEF")), ("GKP", _ring("GKP"))]
    bands = [(lbl, ps) for lbl, ps in bands if ps]

    W, H = 680, 100 + len(bands) * 110
    box_w, box_h = 118, 58
    g = []

    for bi, (lbl, players) in enumerate(bands):
        y = 40 + bi * 110
        n = len(players)
        for i, p in enumerate(players):
            x = (W - n * box_w - (n - 1) * 10) / 2 + i * (box_w + 10)
            name = esc(p.get("name") or "?")
            team = esc(p.get("team") or "")
            price = f"£{float(p.get('price_m') or 0):.1f}m"
            xp = f"xP {_xP_for(p, gw_col):.2f}"
            cap = ' class="pcard cap"' if captain and p.get("name") == captain else ""
            badge = '<circle cx="12" cy="12" r="10" fill="#111" opacity=".85"/><text x="12" y="16.5" font-size="12" font-weight="700" fill="#fff" text-anchor="middle">C</text>' if cap else ""
            g.append(
                f'<g{cap} transform="translate({x:.0f},{y})">'
                f'<rect width="{box_w}" height="{box_h}" rx="9" fill="rgba(0,0,0,.45)" '
                f'stroke="rgba(255,255,255,.25)"/>'
                f'<text x="{box_w / 2}" y="21" text-anchor="middle" class="pcard-name" fill="#fff">{name}</text>'
                f'<text x="{box_w / 2}" y="36" text-anchor="middle" class="pcard-meta" fill="#fff">{team} &middot; {price}</text>'
                f'<text x="{box_w / 2}" y="50" text-anchor="middle" class="pcard-meta" fill="#bfe9c8">{xp}</text>'
                f"{badge}</g>")

    return (f'<div class="pitch"><svg viewBox="0 0 {W} {H}" role="img" '
            f'aria-label="Starting XI">'
            f'<defs><linearGradient id="pg" x1="0" y1="0" x2="0" y2="1">'
            f'<stop offset="0" stop-color="var(--pitch-a)"/>'
            f'<stop offset="1" stop-color="var(--pitch-b)"/></linearGradient></defs>'
            f'<rect width="{W}" height="{H}" fill="url(#pg)"/>'
            # halfway line + centre circle, LiveFPL-style decoration
            f'<line x1="0" y1="{H / 2}" x2="{W}" y2="{H / 2}" stroke="var(--pitch-line)" stroke-dasharray="4 6"/>'
            f'<circle cx="{W / 2}" cy="{H / 2}" r="52" fill="none" stroke="var(--pitch-line)"/>'
            + "".join(g) + "</svg></div>")


def render_bench(squad):
    bench = [p for p in (squad or []) if p.get("squad_role") == "bench"]
    if not bench:
        return ""
    cards = "".join(
        f'<div class="pcard benchcard"><div class="n">{esc(p.get("name") or "?")}</div>'
        f'<div class="m">{esc(p.get("position") or "")} &middot; '
        f'£{float(p.get("price_m") or 0):.1f}m</div></div>'
        for p in bench)
    return f'<div class="bench">{cards}</div>'


def render_xp_bars(squad, gw_cols):
    """Total xP of the starting XI per GW of the horizon, plain SVG bars."""
    starters = [p for p in (squad or []) if p.get("squad_role") == "starter"]
    totals = [sum(_xP_for(p, c) for p in starters) for c in gw_cols]
    if not gw_cols or not any(totals):
        return ""
    W, H, pad = 680, 150, 34
    bw = (W - 2 * pad) / len(totals) * 0.6
    step = (W - 2 * pad) / len(totals)
    peak = max(totals) or 1.0
    bars = []
    for i, (c, t) in enumerate(zip(gw_cols, totals)):
        h = (H - 2 * pad) * t / peak
        x = pad + i * step + (step - bw) / 2
        bars.append(
            f'<rect x="{x:.1f}" y="{H - pad - h:.1f}" width="{bw:.1f}" height="{h:.1f}" '
            f'rx="5" fill="var(--accent)"/>'
            f'<text x="{x + bw / 2:.1f}" y="{H - pad - h - 6:.1f}" text-anchor="middle" '
            f'font-size="12" fill="var(--text)">{t:.1f}</text>'
            f'<text x="{x + bw / 2:.1f}" y="{H - 12:.1f}" text-anchor="middle" '
            f'font-size="12" fill="var(--muted)">{c.upper()}</text>')
    return (f'<div class="card"><h2>Total xP Starting XI per GW</h2>'
            f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="xP per gameweek">'
            + "".join(bars) + "</svg></div>")


def render_squad_table(squad, gw_cols):
    """Squad table. "Harga" is the SELL price — the same basis as the Akun
    panel — with the current price alongside it for context.

    Showing only now_cost here made the column sum to 101.5m while the panel
    above said 100.3m: the 1.2m gap reappearing inside a single document.
    """
    has_sell = any(p.get("sell_price_m") is not None for p in (squad or []))

    def _price_cells(p):
        cur = float(p.get("price_m") or 0)
        sell = p.get("sell_price_m")
        if not has_sell:
            return f"<td class='n'>£{cur:.1f}m</td>"
        sell_txt = (f"£{float(sell):.1f}m" if sell is not None else "—")
        # Flag a player who would lose money on a sale.
        diff = (cur - float(sell)) if sell is not None else 0.0
        warn = " <span class='muted'>▼</span>" if diff > 0.001 else ""
        return (f"<td class='n'>{sell_txt}{warn}</td>"
                f"<td class='n muted'>£{cur:.1f}m</td>")

    rows = "".join(
        f"<tr><td>{esc(p.get('name') or '?')}</td>"
        f"<td>{esc(p.get('position') or '')}</td><td>{esc(p.get('team') or '')}</td>"
        + _price_cells(p)
        + f"<td class='n'>{float(p.get('ownership_pct') or 0):.1f}%</td>"
        + "".join(f"<td class='n'>{_xP_for(p, c):.2f}</td>" for c in gw_cols)
        + f"<td>{esc(p.get('squad_role') or '')}</td></tr>"
        for p in squad or [])
    cols = "".join(f"<th class='n'>{c.upper()}</th>" for c in gw_cols)
    price_head = ("<th class='n'>Harga Jual</th><th class='n'>Harga Kini</th>"
                  if has_sell else "<th class='n'>Harga</th>")
    return ('<div class="card"><h2>Skuad Lengkap (15)</h2><div class="table-wrap"><table>'
            f"<thead><tr><th>Nama</th><th>Pos</th><th>Tim</th>{price_head}"
            f"<th class='n'>Own%</th>{cols}<th>Peran</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div></div>")


def render_rencana(export, history):
    meta = export.get("meta") or {}
    next_gw = int(meta.get("next_gw") or 0)
    horizon = int(meta.get("horizon") or 1)
    gw_cols = [f"gw{next_gw + i}" for i in range(horizon)]

    squad = export.get("squad") or []
    captain = next((p.get("captain") for p in (export.get("transfer_plan") or [])
                    if p.get("captain")), None)

    return (render_chip_cards(export.get("chip_timing"), history)
            + render_transfer_table(export.get("transfer_plan"))
            + '<div class="card"><h2>Starting XI</h2>'
            + render_pitch(squad, captain, gw_cols[0] if gw_cols else None)
            + render_bench(squad) + "</div>"
            + render_xp_bars(squad, gw_cols)
            + render_squad_table(squad, gw_cols))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def build_dashboard(export_path, gw=None, team_id=None, league_id=LEAGUE_ID_DEFAULT,
                    out_path=None):
    """Assemble every tab and write one self-contained HTML file."""
    export = load_export(export_path, gw)
    meta = export.get("meta") or {}
    next_gw = int(meta.get("next_gw") or gw or 0)
    team_id = int(team_id or meta.get("team_id") or 0)

    entry = safe_fetch(f"{FPL_API}/entry/{team_id}/") if team_id else None
    history = safe_fetch(f"{FPL_API}/entry/{team_id}/history/") if team_id else None
    standings = (safe_fetch(f"{FPL_API}/leagues-classic/{league_id}/standings/")
                 if league_id else None)
    rival_df = load_rival_cache(EXPERIMENTAL_DIR)

    squad = export.get("squad") or []
    panels = {
        "akun": render_akun(entry, export),
        "liga": render_liga(standings, team_id, rival_df, squad,
                            entry=entry, league_id=league_id),
        "riwayat": render_riwayat(history),
        "rencana": render_rencana(export, history),
    }

    title = (entry or {}).get("name") or f"FPL Dashboard — GW{next_gw}"
    html_out = render_shell(f"{title} · GW{next_gw}", "akun", panels,
                            DASH_CSS, chart_js_inline())

    out_path = out_path or os.path.join(PROCESSED_DIR, f"dashboard_gw{next_gw}.html")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html_out)
    print(f"Dashboard: {out_path}")
    return out_path


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description="Offline single-file FPL dashboard.")
    p.add_argument("--export", default=None, help="path to fpl_export_gw{N}.json")
    p.add_argument("--gw", type=int, default=None, help="gameweek of the export")
    p.add_argument("--team-id", type=int, default=None)
    p.add_argument("--league-id", type=int, default=LEAGUE_ID_DEFAULT)
    p.add_argument("--out", default=None)
    p.add_argument("--open", action="store_true", help="buka hasilnya di browser")
    args = p.parse_args(argv)

    try:
        out = build_dashboard(args.export, args.gw, args.team_id,
                              args.league_id, args.out)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    if args.open:
        try:
            import subprocess
            subprocess.run(["xdg-open", out], check=False)
        except Exception:  # noqa: BLE001 — opening is a convenience, never fatal
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
