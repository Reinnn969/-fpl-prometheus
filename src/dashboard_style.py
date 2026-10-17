"""
dashboard_style.py — single design system shared by ALL dashboard generators.

  * dashboard_gwN.html      (src/inference.py)
  * weekly_report_gwN.html  (src/weekly_report.py)

Everything colors through CSS custom properties (--bg, --text, --card, ...)
defined for BOTH prefers-color-scheme modes. Every element (including the
position / PK-FK / chance / C-VC badges and the inline SVG pitch & bar charts)
only ever uses var(--...) or theme-aware classes — no hardcoded hex in markup,
so the page follows the device colour scheme without any toggle or browser
color-scheme inversion.

Inline SVG only, no external JS/CSS/CDN — 100% offline.
"""

import html


def _x(v):
    """Escape a value for safe embedding inside HTML / SVG attributes."""
    if v is None:
        return ""
    return html.escape(str(v), quote=True)


# ---------------------------------------------------------------------------
# Shared CSS (both themes via custom properties)
# ---------------------------------------------------------------------------

DASHBOARD_CSS = r"""
:root {
  color-scheme: light dark;
  --font: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  --radius: 14px;

  /* light (default) */
  --bg: #eef1f5;
  --card: #ffffff;
  --card-2: #f7f9fb;
  --text: #1a1a1a;
  --muted: #5f6b7a;
  --border: #dbe0e6;
  --head-bg: #eceff3;
  --strip: #f4f6f9;
  --input-bg: #ffffff;

  --accent: #2e7d32;
  --accent-text: #ffffff;
  --accent-soft: #e4f0e5;
  --danger: #c0392b;
  --danger-text: #ffffff;
  --danger-soft: #fbeae9;
  --warn: #e65100;
  --warn-soft: #fff3e0;

  --cap: #1565c0;
  --vc: #c2410c;

  --gk: #1565c0;
  --def: #2e7d32;
  --mid: #c2410c;
  --fwd: #c62828;
  --setp: #455a64;
  --risk: #c0392b;
  --pill-text: #ffffff;

  --home-bg: #d7ecd7;
  --home-text: #1f5c2a;
  --away-bg: #f7d9d6;
  --away-text: #8e3a30;

  --pitch-a: #2f8f5b;
  --pitch-b: #2a8555;
  --pitch-line: rgba(255, 255, 255, .55);
  --pbox-bg: #ffffff;
  --pbox-border: #c9d3dc;
  --pbox-pts: #0b6e4f;

  --bar-before: #b6c2cc;
  --bar-after: #2e7d32;
  --shadow: 0 1px 3px rgba(20, 30, 40, .10);
}

@media (prefers-color-scheme: light) {
  :root {
    --bg: #eef1f5; --card: #ffffff; --card-2: #f7f9fb;
    --text: #1a1a1a; --muted: #5f6b7a; --border: #dbe0e6;
    --head-bg: #eceff3; --strip: #f4f6f9; --input-bg: #ffffff;
    --accent: #2e7d32; --accent-text: #ffffff; --accent-soft: #e4f0e5;
    --danger: #c0392b; --danger-text: #ffffff; --danger-soft: #fbeae9;
    --warn: #e65100; --warn-soft: #fff3e0;
    --cap: #1565c0; --vc: #c2410c;
    --gk: #1565c0; --def: #2e7d32; --mid: #c2410c; --fwd: #c62828;
    --setp: #455a64; --risk: #c0392b; --pill-text: #ffffff;
    --home-bg: #d7ecd7; --home-text: #1f5c2a;
    --away-bg: #f7d9d6; --away-text: #8e3a30;
    --pitch-a: #2f8f5b; --pitch-b: #2a8555;
    --pitch-line: rgba(255, 255, 255, .55);
    --pbox-bg: #ffffff; --pbox-border: #c9d3dc; --pbox-pts: #0b6e4f;
    --bar-before: #b6c2cc; --bar-after: #2e7d32;
    --shadow: 0 1px 3px rgba(20, 30, 40, .10);
  }
}

@media (prefers-color-scheme: dark) {
  :root {
    --bg: #14171c;
    --card: #20242b;
    --card-2: #262b33;
    --text: #e8ecf1;
    --muted: #9aa7b6;
    --border: #333a44;
    --head-bg: #2c323b;
    --strip: #242930;
    --input-bg: #20242b;

    --accent: #7fce84;
    --accent-text: #0d1f0e;
    --accent-soft: #203324;
    --danger: #ff8f85;
    --danger-text: #2a0f0d;
    --danger-soft: #3a211f;
    --warn: #ffb35c;
    --warn-soft: #3a2c1c;

    --cap: #8fc8ff;
    --vc: #ffb35c;

    --gk: #8fc8ff;
    --def: #a4d9a7;
    --mid: #ffb35c;
    --fwd: #ff9b95;
    --setp: #9fb2c2;
    --risk: #ff8f85;
    --pill-text: #0d1117;

    --home-bg: #214b28; --home-text: #a4d9a7;
    --away-bg: #52231f; --away-text: #ffb0ab;

    --pitch-a: #20583c; --pitch-b: #1c4f36;
    --pitch-line: rgba(255, 255, 255, .45);
    --pbox-bg: #2c333d; --pbox-border: #414b58; --pbox-pts: #8ee3b4;

    --bar-before: #4c5a68; --bar-after: #7fce84;
    --shadow: 0 2px 6px rgba(0, 0, 0, .45);
  }
}

* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body {
  font-family: var(--font);
  background: var(--bg);
  color: var(--text);
  padding: 14px;
  font-size: 16px;
  line-height: 1.45;
}
header h1 { margin: 0 0 6px 0; font-size: 24px; letter-spacing: -.3px; }
header .sub { color: var(--muted); font-size: 14px; margin-bottom: 18px; }

.card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 16px;
  margin-bottom: 16px;
  box-shadow: var(--shadow);
}
.card h2 { font-size: 17px; margin: 0 0 12px 0; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.card h2 .tag {
  font-size: 12px; font-weight: 600; color: var(--muted);
  background: var(--card-2); border: 1px solid var(--border);
  padding: 2px 8px; border-radius: 999px; white-space: nowrap;
}

.metric { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 14px; }
.metric .stat {
  background: var(--card-2); border: 1px solid var(--border);
  border-radius: 10px; padding: 8px 12px; font-size: 13px; color: var(--muted);
}
.metric .stat b { color: var(--text); font-size: 15px; }

.chip-callout {
  border-radius: var(--radius); padding: 14px 16px; margin-bottom: 16px;
  font-size: 16px; font-weight: 700; line-height: 1.4;
  border: 1px solid var(--border); box-shadow: var(--shadow);
}
.chip-callout.recommend { background: var(--accent-soft); border-color: var(--accent); }
.chip-callout.next { background: var(--warn-soft); border-color: var(--warn); }
.chip-callout .sub { display: block; font-weight: 400; font-size: 13px; margin-top: 4px; color: var(--muted); }

table { border-collapse: collapse; width: 100%; font-size: 15px; }
th {
  background: var(--head-bg); text-align: left; padding: 9px 10px;
  font-size: 13px; color: var(--muted); white-space: nowrap; position: sticky; top: 0;
}
td { padding: 9px 10px; border-bottom: 1px solid var(--border); white-space: nowrap; }
tr:nth-child(even) td { background: var(--strip); }
td.num, th.num { text-align: right; }

.pill {
  display: inline-block; padding: 2px 9px; border-radius: 999px;
  font-size: 12px; font-weight: 800; color: var(--pill-text); white-space: nowrap;
}
.pill.GK { background: var(--gk); }
.pill.DEF { background: var(--def); }
.pill.MID { background: var(--mid); }
.pill.FWD { background: var(--fwd); }
.pill.H { background: var(--home-bg); color: var(--home-text); }
.pill.A { background: var(--away-bg); color: var(--away-text); }
.pill.setp { background: var(--setp); }
.pill.risk { background: var(--risk); }
.pill.tier {
  background: var(--card-2); border: 1px solid var(--border);
  color: var(--muted); font-weight: 700; font-size: 10px;
}

.badge-c {
  display: inline-block; min-width: 20px; text-align: center;
  background: var(--cap); color: var(--pill-text); border-radius: 6px;
  padding: 1px 5px; font-size: 11px; font-weight: 800;
}
.badge-vc { background: var(--vc); }

ul { margin: 6px 0; padding-left: 20px; }
li { margin: 4px 0; }
code { background: var(--card-2); border: 1px solid var(--border); padding: 1px 6px; border-radius: 5px; font-size: 13px; }

.grid { display: grid; gap: 16px; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); }

.pitch-wrap { display: block; width: 100%; overflow-x: auto; }
.pitch { width: 100%; height: auto; display: block; }
.pbench { display: flex; flex-wrap: wrap; gap: 10px; }
.bcard {
  background: var(--card-2); border: 1px solid var(--border);
  border-radius: 10px; padding: 7px 11px; font-size: 13px;
  display: flex; gap: 8px; align-items: center;
}
.bcard .pts { font-weight: 800; color: var(--pbox-pts); }
.bench-head {
  font-size: 12px; font-weight: 700; letter-spacing: .5px; text-transform: uppercase;
  color: var(--muted); margin: 14px 0 8px 0;
}

.bars { margin-top: 12px; }
.legend { display: flex; flex-wrap: wrap; gap: 14px; margin-bottom: 8px; font-size: 12px; color: var(--muted); }
.legend i { display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 6px; vertical-align: -2px; }
svg text { font-family: var(--font); }
"""


# ---------------------------------------------------------------------------
# SVG: football pitch with the Starting XI
# ---------------------------------------------------------------------------

def _pos_color_var(pos):
    return {1: "var(--gk)", 2: "var(--def)", 3: "var(--mid)", 4: "var(--fwd)"}.get(pos, "var(--setp)")


def _row_slots(n, inner, pad, box_w, gap):
    """Evenly spaced (cx, card_width) pairs for one pitch row, index 0 leftmost.
    Cards shrink (never overlap) when the row is crowded; centres stay mirrored
    about the pitch centre."""
    avail = inner / n
    width = min(box_w, avail - gap)
    return [(pad + avail * (k + 0.5), width) for k in range(n)]


def svg_pitch(players, width=680):
    """
    players: list of dicts {name, pos(1-4), pts, cap(bool), vc(bool),
    opponent(str, optional)}.
    Renders GK at the bottom, DEF/MID/FWD stacked above — same orientation as
    the FPL app. Returns a fully self-contained SVG string.
    """
    ring = {1: [], 2: [], 3: [], 4: []}
    for p in players:
        ring.setdefault(p.get("pos") or 0, []).append(p)

    rows = [("FWD", ring.get(4, [])), ("MID", ring.get(3, [])),
            ("DEF", ring.get(2, [])), ("GK", ring.get(1, []))]
    rows = [(lbl, ps) for lbl, ps in rows if ps]
    if not rows:
        return "<svg></svg>"

    pad = 14
    band_h = 118
    box_w = 140
    box_h = 66
    gap = 8
    top = 16
    height = top + len(rows) * band_h + 18
    inner = width - pad * 2

    fwd_n = len(ring.get(4, []))
    mid_n = len(ring.get(3, []))
    def_n = len(ring.get(2, []))
    formation = f"{def_n}-{mid_n}-{fwd_n}" if rows else ""

    s = []
    s.append(f'<svg class="pitch" xmlns="http://www.w3.org/2000/svg" '
             f'viewBox="0 0 {width} {height}" role="img" aria-label="Starting XI 1-{formation}">')

    # ---- grass + stripes ----
    s.append(f'<rect width="{width}" height="{height}" fill="var(--pitch-a)"/>')
    st = 0
    while st < height:
        s.append(f'<rect x="0" y="{st}" width="{width}" height="34" fill="var(--pitch-b)"/>')
        st += 68
    # ---- pitch lines ----
    cy = height / 2.0
    s.append(f'<line x1="0" y1="{cy:.1f}" x2="{width}" y2="{cy:.1f}" stroke="var(--pitch-line)" stroke-width="2"/>')
    s.append(f'<circle cx="{width/2:.1f}" cy="{cy:.1f}" r="36" fill="none" stroke="var(--pitch-line)" stroke-width="2"/>')
    s.append(f'<circle cx="{width/2:.1f}" cy="{cy:.1f}" r="3" fill="var(--pitch-line)"/>')
    for bx, by, bh in ((pad, 0, 92), (pad, height - 92, 92)):
        s.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{width - 2*pad:.1f}" height="{bh}" '
                 f'fill="none" stroke="var(--pitch-line)" stroke-width="2"/>')
        s.append(f'<rect x="{bx + 40:.1f}" y="{by:.1f}" width="{width - 2*pad - 80:.1f}" height="{bh/3:.1f}" '
                 f'fill="none" stroke="var(--pitch-line)" stroke-width="2"/>')

    # ---- player boxes ----
    yrow = 0
    for label, ps in rows:
        y = top + yrow * band_h
        slots = _row_slots(len(ps), inner, pad, box_w, gap)
        for i, pl in enumerate(ps):
            cx, w = slots[i]
            x = cx - w / 2
            name = _x(pl.get("name", ""))
            name_short = (name[:14] + "…") if len(name) > 15 else name
            pts = pl.get("pts")
            pts_txt = "–" if pts is None else f"{float(pts):.2f}"
            posline = _pos_color_var(pl.get("pos"))
            s.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w}" height="{box_h}" rx="12" '
                     f'fill="var(--pbox-bg)" stroke="var(--pbox-border)" stroke-width="1.5"/>')
            s.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w}" height="5" rx="2.5" fill="{posline}"/>')
            s.append(f'<text x="{cx:.1f}" y="{y + 22}" text-anchor="middle" font-size="11.5" '
                     f'font-weight="600" fill="var(--text)">{name_short}</text>')
            # Opponent sub-line if present
            opp = pl.get("opponent")
            if opp:
                s.append(f'<text x="{cx:.1f}" y="{y + 36}" text-anchor="middle" font-size="9.5" '
                         f'font-weight="600" fill="var(--muted)">{_x(opp)}</text>')
            s.append(f'<text x="{cx:.1f}" y="{y + box_h - 11}" text-anchor="middle" font-size="13" '
                     f'font-weight="800" fill="var(--pbox-pts)">{pts_txt}</text>')
            # C / VC badge top-right
            badge = "C" if pl.get("cap") else ("VC" if pl.get("vc") else None)
            if badge:
                bc = cx + w / 2 - 11
                by = y + 12
                bfill = "var(--cap)" if badge == "C" else "var(--vc)"
                s.append(f'<circle cx="{bc:.1f}" cy="{by:.1f}" r="9.5" fill="{bfill}"/>')
                s.append(f'<text x="{bc:.1f}" y="{by + 3.2}" text-anchor="middle" font-size="9.5" '
                         f'font-weight="800" fill="var(--pill-text)">{badge}</text>')
            # ownership tier tag bottom-left (differential layer)
            tier = pl.get("ownership_tier")
            if tier and tier != "unknown":
                opct = pl.get("ownership_pct")
                tier_lbl = tier.upper()[:4]
                tcol = {"template": "var(--pbox-border)",
                        "popular": "var(--mid)", "differential": "var(--cap)",
                        "punt": "var(--fwd)"}.get(tier, "var(--pbox-border)")
                ttxt = tier_lbl
                if opct is not None:
                    ttxt = f"{tier_lbl} {float(opct):.0f}%"
                s.append(f'<rect x="{x + 5:.1f}" y="{y + box_h - 20:.1f}" width="48" '
                         f'height="13.5" rx="6.7" fill="none" stroke="{tcol}" stroke-width="1"/>')
                s.append(f'<text x="{x + 29:.1f}" y="{y + box_h - 10:.1f}" '
                         f'text-anchor="middle" font-size="8" font-weight="700" '
                         f'fill="{tcol}">{_x(ttxt)}</text>')
        s.append(f'<text x="{pad}" y="{y - 4}" font-size="11" font-weight="700" '
                 f'fill="var(--pill-text)" opacity="0.85">{_x(label)}</text>')
        yrow += 1

    s.append('</svg>')
    return "\n".join(s)


# ---------------------------------------------------------------------------
# SVG: horizontal bar charts (plan before/after + chip gains)
# ---------------------------------------------------------------------------

def svg_plan_bars(rows, width=680):
    """
    rows: list of dicts {gw: "GW4", before: float, after: float}.
    Two horizontal bars per GW: before (neutral) vs after (accent), plus delta.
    """
    if not rows:
        return "<svg></svg>"
    label_w = 52
    val_w = 86
    row_h = 46
    bar_h = 12
    pad = 12
    height = 30 + len(rows) * row_h + 8
    plot_x0 = label_w + pad
    plot_x1 = width - val_w - pad
    plot_w = plot_x1 - plot_x0

    maxv = max([r.get("before") or 0 for r in rows] + [r.get("after") or 0 for r in rows])
    maxv = max(maxv, 1e-9)

    s = []
    s.append(f'<svg class="bars" xmlns="http://www.w3.org/2000/svg" '
             f'viewBox="0 0 {width} {height}" role="img" aria-label="Total XI sebelum vs sesudah per GW">')
    for i, r in enumerate(rows):
        y = 16 + i * row_h
        before = r.get("before") or 0
        after = r.get("after") or 0
        bw = plot_w * before / maxv
        aw = plot_w * after / maxv
        gap = 6
        by1 = y
        by2 = y + bar_h + gap
        s.append(f'<rect x="{plot_x0:.1f}" y="{by1:.1f}" width="{bw:.1f}" height="{bar_h}" rx="4" fill="var(--bar-before)"/>')
        s.append(f'<rect x="{plot_x0:.1f}" y="{by2:.1f}" width="{aw:.1f}" height="{bar_h}" rx="4" fill="var(--bar-after)"/>')
        s.append(f'<text x="{label_w - 8:.1f}" y="{by1 + bar_h - 2:.1f}" font-size="12" '
                 f'font-weight="700" fill="var(--text)" text-anchor="end">{_x(r.get("gw", ""))}</text>')
        s.append(f'<text x="{plot_x1 + 4:.1f}" y="{by1 + bar_h - 2:.1f}" font-size="11" '
                 f'fill="var(--muted)">{before:.2f}</text>')
        delta = after - before
        dcol = "var(--accent)" if delta >= 0 else "var(--danger)"
        s.append(f'<text x="{plot_x1 + 4:.1f}" y="{by2 + bar_h - 2:.1f}" font-size="11" '
                 f'font-weight="800" fill="var(--bar-after)">{after:.2f}</text>')
        s.append(f'<text x="{plot_x1 + 46:.1f}" y="{by2 + bar_h - 2:.1f}" font-size="10" '
                 f'font-weight="800" fill="{dcol}">{"+" if delta >= 0 else ""}{delta:.2f}</text>')
    s.append('</svg>')
    return "\n".join(s)


def svg_chip_bars(chips, width=680):
    """
    chips: list of dicts {name, gw, gain (float or None)} — already sorted.
    Draws one horizontal bar per chip, longest = highest gain.
    """
    if not chips:
        return "<svg></svg>"
    label_w = 150
    val_w = 70
    row_h = 40
    bar_h = 20
    pad = 12
    plot_x0 = label_w + pad
    plot_x1 = width - val_w - pad
    plot_w = plot_x1 - plot_x0

    gains = [c.get("gain") for c in chips if c.get("gain") is not None]
    maxv = max(gains) if gains else 1e-9

    rows = [c for c in chips if c.get("gain") is not None]
    nrows = len(chips) if not rows else len(rows)
    height = 24 + len([c for c in chips if c.get("gain") is not None]) * row_h + 8

    s = []
    s.append(f'<svg class="bars" xmlns="http://www.w3.org/2000/svg" '
             f'viewBox="0 0 {width} {height}" role="img" aria-label="Estimasi gain chip per gameweek">')
    yy = 0
    for r in filter(lambda c: c.get("gain") is not None, chips):
        y = 20 + yy * row_h
        gain = float(r["gain"])
        bw = plot_w * gain / maxv
        gw_s = f"@{_x(r.get('gw', ''))}" if r.get("gw") else ""
        label = f"{_x(r.get('name', ''))} {gw_s}"
        s.append(f'<rect x="{plot_x0:.1f}" y="{y + 2:.1f}" width="{bw:.1f}" height="{bar_h}" rx="6" fill="var(--accent)"/>')
        s.append(f'<text x="{plot_x0 - 8:.1f}" y="{y + bar_h - 4:.1f}" font-size="12" '
                 f'font-weight="700" fill="var(--text)" text-anchor="end">{label}</text>')
        s.append(f'<text x="{plot_x1 + 6:.1f}" y="{y + bar_h - 4:.1f}" font-size="12" '
                 f'font-weight="800" fill="var(--accent)">+{gain:.2f}</text>')
        yy += 1
    # unavailable chips (e.g. wildcard already used) as muted note
    for c in filter(lambda c: c.get("gain") is None, chips):
        y = 20 + yy * row_h
        line = f"{_x(c.get('name', ''))}  — n/a"
        s.append(f'<text x="{plot_x0:.1f}" y="{y + bar_h - 4:.1f}" font-size="12" '
                 f'fill="var(--muted)" font-style="italic">{line}</text>')
        yy += 1
    s.append('</svg>')
    return "\n".join(s)