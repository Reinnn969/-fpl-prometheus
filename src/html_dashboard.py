"""html_dashboard.py — offline single-file FPL dashboard.

Reads the already-solved plan from data/processed/fpl_export_gw{N}.json and
adds live-but-optional FPL API data (account, history, league standings).
Never re-solves the MILP, never touches the feature pipeline.

Usage:  python src/html_dashboard.py --team-id 8089312
Output: data/processed/dashboard_gw{N}.html (fully offline single file)
"""
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))

from utils import fetch_json  # noqa: E402

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets")
CHARTJS_LOCAL = os.path.join(ASSETS_DIR, "chart.umd.min.js")
LEAGUE_ID_DEFAULT = 1348874  # Geromball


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
