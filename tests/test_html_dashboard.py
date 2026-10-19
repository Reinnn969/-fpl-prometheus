"""Tests for the offline FPL HTML dashboard (src/html_dashboard.py).

The dashboard must never re-solve the MILP: it reads the already-solved export
JSON and treats every FPL API call as optional.
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "src")))

from html_dashboard import (  # noqa: E402
    load_export, safe_fetch, pick_export_path,
)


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


def test_chart_js_inline_reads_local_asset(tmp_path):
    from html_dashboard import chart_js_inline
    p = tmp_path / "chart.umd.min.js"
    p.write_text("window.Chart=function(){};")
    out = chart_js_inline(str(p))
    assert out.startswith("<script>") and "window.Chart" in out and out.endswith("</script>")


def test_chart_js_inline_empty_when_missing(tmp_path):
    from html_dashboard import chart_js_inline
    assert chart_js_inline(str(tmp_path / "absent.js")) == ""
