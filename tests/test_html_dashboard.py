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


def test_riwayat_charts_defer_until_chartjs_is_loaded():
    """Chart.js is inlined at the end of <body>, after the panels. Drawing
    immediately would run before window.Chart exists and silently never draw."""
    from html_dashboard import render_riwayat
    hist = {"current": [{"event": 1, "points": 44, "overall_rank": 900000}]}
    out = render_riwayat(hist)
    assert "DOMContentLoaded" in out
    assert out.index("DOMContentLoaded") < out.index("new window.Chart")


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
    assert "De Cuyper" in out and "Bogle" in out and "Haaland" in out and "GW9" in out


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
    assert "A&amp;&quot;B&quot;" in pitch and "<svg" in pitch
    assert "Bench Guy" not in pitch
    assert "Bench Guy" in render_bench(squad)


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


def test_liga_my_rank_comes_from_entry_leagues_when_not_on_page():
    """A league with >50 teams only returns page 1 from the standings call.
    /entry/{id}/ already carries my league rank, so no paging is needed."""
    from html_dashboard import render_liga
    entry = {"leagues": {"classic": [
        {"id": 1348874, "name": "Geromball", "entry_rank": 702, "entry_last_rank": 1171}]}}
    standings = {"league": {"name": "Geromball"},
                 "standings": {"results": [
                     {"rank": i, "entry": 1000 + i, "entry_name": f"T{i}",
                      "player_name": f"M{i}", "event_total": 50, "total": 600 - i}
                     for i in range(1, 11)]}}
    out = render_liga(standings, 8089312, None, [], entry=entry, league_id=1348874)
    assert "702" in out and "1.171" in out


def test_liga_total_falls_back_to_summary_points():
    """league entry_rank carries no `total`; the account summary does."""
    from html_dashboard import render_liga
    entry = {"summary_overall_points": 475,
             "leagues": {"classic": [{"id": 1348874, "entry_rank": 702,
                                      "entry_last_rank": 1171}]}}
    standings = {"league": {"name": "G"}, "standings": {"results": [
        {"rank": 1, "entry": 1, "entry_name": "L", "player_name": "L",
         "event_total": 82, "total": 568}]}}
    out = render_liga(standings, 8089312, None, [], entry=entry, league_id=1348874)
    assert "475" in out and "93" in out   # 568 - 475 gap


def test_dashboard_has_no_cdn_reference(tmp_path, monkeypatch):
    """Offline requirement: the page must never point at a CDN."""
    import json, html_dashboard as hd
    export = {"meta": {"next_gw": 8, "horizon": 1, "team_id": 1, "free_transfers": 1},
              "squad": [], "squad_fixtures": [], "transfer_plan": [], "chip_timing": [],
              "all_players": []}
    p = tmp_path / "e.json"
    p.write_text(json.dumps(export))
    monkeypatch.setattr(hd, "safe_fetch", lambda url: None)
    monkeypatch.setattr(hd, "load_rival_cache", lambda d: None)
    text = open(hd.build_dashboard(str(p), out_path=str(tmp_path / "d.html")),
                encoding="utf-8").read()
    assert "cdn.jsdelivr.net" not in text and "cdnjs.cloudflare.com" not in text
    assert "<script src=" not in text          # no external script tag
    assert "window.Chart" in text              # bundled build is present


def test_history_table_still_visible_when_chartjs_missing():
    """If Chart.js is absent, the fallback table is the only view — it must
    exist in the markup, not be built by JS."""
    from html_dashboard import render_riwayat
    out = render_riwayat({"current": [{"event": 1, "points": 44, "overall_rank": 900} ]})
    assert 'id="history-fallback"' in out
    assert "<table>" in out.split('id="history-fallback"')[1]


def test_chip_hold_label_uses_uppercase_gw():
    """The approved mockup renders 'GW9', matching the rest of the UI."""
    from html_dashboard import chip_state
    kind, label = chip_state({"chip": "Bench Boost", "best_gw": "gw9",
                              "est_gain": 6.01}, {"chips": []})
    assert "GW9" in label and "gw9" not in label


def test_akun_escapes_team_name():
    """Team name is user-controlled API data; it must not emit live markup."""
    from html_dashboard import render_akun
    entry = {"name": "<img src=x onerror=alert(1)>",
             "summary_overall_rank": 1, "summary_overall_points": 1}
    out = render_akun(entry, {"meta": {"free_transfers": 1}})
    assert "<img src=x" not in out
    assert "&lt;img src=x" in out


def test_load_export_corrupt_json_names_the_path(tmp_path):
    """Review Focus #1: a bad file must produce the actionable message, not a
    JSONDecodeError traceback out of main()."""
    p = tmp_path / "fpl_export_gw9.json"
    p.write_text("{ truncated")
    with pytest.raises(FileNotFoundError) as e:
        load_export(str(p), None)
    assert "fpl_export_gw9.json" in str(e.value)
    assert "weekly_report" in str(e.value)


def test_theme_toggle_honours_system_preference():
    """First click must work when data-theme was never set: the current theme
    has to come from matchMedia, not from the (absent) attribute."""
    from html_dashboard import render_shell
    html = render_shell("t", "akun", {"akun": ""}, "", "")
    assert "matchMedia" in html
