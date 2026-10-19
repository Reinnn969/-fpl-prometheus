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

from utils import fetch_json  # noqa: E402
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
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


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

  document.getElementById('theme-toggle').addEventListener('click', function () {
    var next = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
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


def render_akun(entry, export):
    """Account summary. Team value / bank come from the API ONLY.

    Computing them from export squad prices would use now_cost while the
    weekly report uses sell price, so the two documents would disagree.
    """
    meta = export.get("meta") or {}
    ft = _num(meta.get("free_transfers"))
    ft_html = ft if ft is not None else "—"

    if not entry:
        cards = (_stat("Overall Rank", "—", True) + _stat("Total Poin", "—", True)
                 + _stat("Team Value", "—", True) + _stat("Bank", "—", True)
                 + _stat("Free Transfers", ft_html))
        return (f'<div class="card"><h2>Informasi Akun</h2><div class="grid">{cards}</div>'
                '<p class="muted">⚠️ perlu koneksi internet untuk data akun.</p></div>')

    rank = _num(entry.get("summary_overall_rank"))
    pts = _num(entry.get("summary_overall_points"))
    value = _price_m(entry.get("last_deadline_value"))
    bank = _price_m(entry.get("last_deadline_bank"))
    manager = " ".join(x for x in (entry.get("player_first_name"),
                                   entry.get("player_last_name")) if x)
    title = entry.get("name") or "—"
    if manager:
        title += f' <span class="muted">({esc(manager)})</span>'

    cards = (_stat("Overall Rank", rank or "—") + _stat("Total Poin", pts or "—")
             + _stat("Team Value", value or "—") + _stat("Bank", bank or "—")
             + _stat("Free Transfers", ft_html))
    return (f'<div class="card"><h2>{title}</h2><div class="grid">{cards}</div></div>')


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


def render_liga(standings, team_id, rival_df, squad):
    """Mini-league standings + rival template/differential from the cache."""
    out = []

    if standings:
        league_name = ((standings.get("league") or {}).get("name")) or "Mini-league"
        results = (standings.get("standings") or {}).get("results") or []
        me = next((r for r in results if r.get("entry") == team_id), None)

        head = f'<div class="card"><h2>{esc(league_name)}</h2>'
        if me:
            leader_total = max((r.get("total") or 0) for r in results) if results else 0
            gap = leader_total - (me.get("total") or 0)
            head += ('<div class="grid">'
                     + _stat("Posisi", _num(me.get("rank")) or "—")
                     + _stat("Total Poin", _num(me.get("total")) or "—")
                     + _stat("Selisih dari Puncak", _num(gap) or "—")
                     + "</div>")
        else:
            head += '<p class="muted">Tim lu tidak ada di halaman standings ini.</p>'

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
