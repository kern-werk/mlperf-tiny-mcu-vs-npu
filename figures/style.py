"""Palette, type sizes and drawing helpers shared by the kernwerk.org blog figures."""

import os

BG, GRID = "#eceff1", "#dfe4e7"
INK, MUTED, FAINT, RULE = "#1a1a1a", "#6b7280", "#9aa0a6", "#c3cad0"
SAND, SLATE, GREEN = "#c0a97c", "#8fa6bc", "#8aab7f"
BAND_BG = "#e5eaed"
BRAND = "#00b894"       # --select, the green the site sets the mark in
FONT = "ui-monospace, 'SF Mono', Menlo, Consolas, 'Courier New', monospace"
ADV = 0.60
BODY, SMALL, BAND, TITLE, SUB = 15, 12, 13, 21, 13

def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

def width_of(s, size):
    return len(s) * size * ADV

def fits(label, x, size, right):
    end = x + width_of(label, size)
    if end > right:
        raise SystemExit(f"overflow: {label!r} ends at {end:.0f}, past {right}")
    return label

def text(x, y, s, size=BODY, fill=INK, anchor="start", italic=False, weight=None):
    st = ' font-style="italic"' if italic else ""
    st += f' font-weight="{weight}"' if weight else ""
    return (f'<text x="{x:.0f}" y="{y:.0f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}"{st}>{esc(s)}</text>')

def logo(x, y, size=BODY, anchor="middle"):
    """The site's wordmark: a green mark, then the name in ink. Drawn as two
    runs rather than one string so the mark keeps its colour, and positioned
    from the pair's total width so it centres like a single label."""
    mark, name = "\u203b", "Kernwerk"
    w = width_of(mark + " " + name, size)
    left = x if anchor == "start" else (x - w if anchor == "end" else x - w / 2)
    return [text(left, y, mark, size, BRAND),
            text(left + width_of(mark + " ", size), y, name, size, INK)]

def head(w, h, grid_id):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}" font-family="{FONT}">',
        f'<defs><pattern id="{grid_id}" width="40" height="40" '
        f'patternUnits="userSpaceOnUse"><path d="M40 0 L0 0 0 40" fill="none" '
        f'stroke="{GRID}" stroke-width="1"/></pattern>'
        f'<marker id="arr14" viewBox="0 0 10 10" refX="9" refY="5" '
        f'markerWidth="5" markerHeight="5" orient="auto">'
        f'<path d="M0 0 L10 5 L0 10 z" fill="{FAINT}"/></marker></defs>',
        f'<rect width="{w}" height="{h}" fill="{BG}"/>',
        f'<rect width="{w}" height="{h}" fill="url(#{grid_id})"/>',
    ]

def write(name, lines):
    # this module sits in figures/, so the repo root is one level up
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dest = os.path.join(root, "docs", "img", name)
    with open(dest, "w", encoding="utf8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{dest}  {os.path.getsize(dest) / 1000:.1f} KB")
