"""Figures of the post "What small chips can do" (kernwerk.org/blog/small-chips).

    python make_figures.py   -> 029-1-tasks.svg / -sm   the five MLPerf Tiny jobs, drawn
                             -> 029-2-time.svg / -sm    time per inference, NPU against MCU
                             -> 029-3-fit.svg / -sm     flash and RAM each model needs, against the sketch limits
                             -> 029-og.png

Data: results/results.json, from the runs of 19-20 Nov 2026. Output: docs/img/.
cifar_thumbs.json: the first CIFAR-10 test images, as the image classifier saw them.
"""

import json
import math
import os
import random
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import style as S  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
R = json.load(open(os.path.join(ROOT, "results", "results.json")))
M5 = R["models"]                       # sorted by work per inference
BY = {m["key"]: m for m in M5}
THUMBS = json.load(open(os.path.join(ROOT, "results", "cifar_thumbs.json")))

GREEN, GREEN_INK = S.BRAND, "#00785a"
BLUE, BLUE_INK, BLUE_SOFT = "#3a6ea5", "#2c5585", "#c9d8ea"
ORANGE = "#d9822b"
PANEL, CELL, WHITE = "#f6f8f9", "#dfe4e7", "#ffffff"
KB = 1024


def mfmt(macs):
    return f"{macs / 1e6:.1f} M" if macs >= 1e6 else f"{macs / 1e6:.2f} M"


def tms(v):
    return f"{v:.2f} ms" if v < 1 else (f"{v:.1f} ms" if v < 20 else f"{v:.0f} ms")


def rect(x, y, w, h, fill, rx=0, stroke=None, extra=""):
    st = f' stroke="{stroke}"' if stroke else ""
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}"{st}{extra}/>'


def chip(out, x, y, label, size, fill, ink, bold=False):
    """A rounded label; returns its width. y is the text baseline."""
    w = S.width_of(label, size) + 12
    out.append(rect(x, y - size - 2, w, size + 8, fill, 4))
    out.append(S.text(x + w / 2, y + 1, label, size, ink, anchor="middle", weight="bold" if bold else None))
    return w


def chips(out, x, y, labels, size, right):
    for i, (lab, hot) in enumerate(labels):
        w = S.width_of(lab, size) + 12
        if x + w > right:
            break
        chip(out, x, y, lab, size, GREEN if hot else CELL, WHITE if hot else S.INK, bold=hot)
        x += w + 5


# ------------------------------------------------------------ illustrations
# each draws the job inside the box (x, y, w, h) of its card

def wave(out, x, y, w, h, env, rng, color, bars=None, bw=2.0):
    n = bars or int(w / 3.2)
    for i in range(n):
        t = i / (n - 1)
        a = env(t) * (0.35 + 0.65 * rng.random())
        hh = max(1.5, a * h)
        cx = x + t * w
        out.append(f'<line x1="{cx:.1f}" y1="{y + h / 2 - hh / 2:.1f}" x2="{cx:.1f}" y2="{y + h / 2 + hh / 2:.1f}" '
                   f'stroke="{color}" stroke-width="{bw}" stroke-linecap="round"/>')


def ill_kws(out, x, y, w, h):
    rng = random.Random(7)
    word = lambda t: math.exp(-((t - 0.45) / 0.17) ** 2)
    wave(out, x + 14, y + 10, w - 28, 44, word, rng, S.INK)
    out.append(S.text(x + w / 2, y + 70, "↓ 49 × 10 features", 10, S.MUTED, anchor="middle"))
    # the features the model reads: 49 time steps of 10 coefficients
    cols, rows = 49, 10
    gx, gy, gw, gh = x + 14, y + 78, w - 28, h - 88
    cw, ch = gw / cols, gh / rows
    for c in range(cols):
        e = word(c / (cols - 1))
        for r_ in range(rows):
            v = min(1, e * (0.5 + 0.6 * rng.random()) * (1 - r_ / 14) + 0.06 * rng.random())
            out.append(rect(gx + c * cw, gy + r_ * ch, cw + 0.3, ch + 0.3, GREEN, extra=f' fill-opacity="{0.08 + 0.85 * v:.2f}"'))


def ill_sww(out, x, y, w, h):
    rng = random.Random(3)
    bursts = [(0.12, 0.05), (0.36, 0.06), (0.62, 0.055), (0.86, 0.05)]
    env = lambda t: 0.08 + max(math.exp(-((t - c) / s) ** 2) for c, s in bursts)
    wy = y + 44
    wave(out, x + 10, wy, w - 20, 50, env, rng, S.INK, bars=int((w - 20) / 2.6), bw=1.5)
    # the wake word, found in the stream
    cx = x + 10 + 0.62 * (w - 20)
    out.append(rect(cx - 20, wy - 8, 40, 66, GREEN, 5, extra=' fill-opacity="0.14" stroke="#00b894" stroke-width="1.5"'))
    out.append(S.text(cx, wy - 15, "“Marvin”", 12, GREEN_INK, anchor="middle", weight="bold"))
    out.append(f'<line x1="{x + 10}" y1="{y + h - 22}" x2="{x + w - 16}" y2="{y + h - 22}" stroke="{S.FAINT}" '
               f'stroke-width="1.2" marker-end="url(#arr14)"/>')
    out.append(S.text(x + w / 2, y + h - 8, "a continuous stream", 10, S.MUTED, anchor="middle"))


def ill_ad(out, x, y, w, h):
    # a toy car, the machine ToyADMOS records
    cx, cy = x + w / 2, y + 40
    out.append(f'<path d="M{cx - 42} {cy + 8} L{cx - 42} {cy - 4} Q{cx - 40} {cy - 10} {cx - 30} {cy - 11} '
               f'L{cx - 20} {cy - 24} Q{cx - 16} {cy - 28} {cx - 8} {cy - 28} L{cx + 14} {cy - 28} '
               f'Q{cx + 20} {cy - 28} {cx + 24} {cy - 22} L{cx + 32} {cy - 11} Q{cx + 42} {cy - 10} {cx + 44} {cy - 2} '
               f'L{cx + 44} {cy + 8} Z" fill="{S.INK}"/>')
    out.append(f'<path d="M{cx - 15} {cy - 12} L{cx - 9} {cy - 22} L{cx + 2} {cy - 22} L{cx + 2} {cy - 12} Z" fill="{PANEL}"/>')
    out.append(f'<path d="M{cx + 7} {cy - 12} L{cx + 7} {cy - 22} L{cx + 16} {cy - 22} L{cx + 22} {cy - 12} Z" fill="{PANEL}"/>')
    for wx in (cx - 24, cx + 26):
        out.append(f'<circle cx="{wx}" cy="{cy + 9}" r="8" fill="{S.INK}" stroke="{PANEL}" stroke-width="2.5"/>')
        out.append(f'<circle cx="{wx}" cy="{cy + 9}" r="2.5" fill="{PANEL}"/>')
    for i, dx in enumerate((50, 57, 64)):
        out.append(f'<path d="M{cx + dx} {cy - 10 - i * 3} q 5 {8 + i * 3} 0 {16 + i * 6}" fill="none" stroke="{S.FAINT}" '
                   f'stroke-width="1.4" stroke-linecap="round"/>')
    # its sound: steady, then something wrong
    sx, sy, sw = x + 12, y + h - 38, w - 24
    rng = random.Random(5)
    pts_ok, pts_bad = [], []
    for i in range(90):
        t = i / 89
        v = math.sin(t * 46) * 7 + rng.uniform(-2, 2)
        if t > 0.66:
            v *= 1.0 + 1.8 * math.sin((t - 0.66) * 9.2) ** 2 + (rng.random() > 0.8) * 1.2
        p = f"{sx + t * sw:.1f},{sy - v:.1f}"
        (pts_bad if t > 0.66 else pts_ok).append(p)
    pts_bad.insert(0, pts_ok[-1])
    out.append(f'<polyline points="{" ".join(pts_ok)}" fill="none" stroke="{S.INK}" stroke-width="1.4"/>')
    out.append(f'<polyline points="{" ".join(pts_bad)}" fill="none" stroke="{ORANGE}" stroke-width="1.6"/>')
    out.append(S.text(sx + sw, sy - 26, "?", 14, ORANGE, anchor="end", weight="bold"))


def ill_ic(out, x, y, w, h, phone=False):
    pick = [0, 1, 4, 6, 3, 7]
    cols = 3
    gap = 8
    size = min((w - 24 - gap * (cols - 1)) / cols, (h - 16 - 2 * 14 - gap) / 2)
    gx = x + (w - (cols * size + (cols - 1) * gap)) / 2
    for k, i in enumerate(pick):
        t = THUMBS[i]
        r_, c = divmod(k, cols)
        ix, iy = gx + c * (size + gap), y + 6 + r_ * (size + 14 + gap)
        out.append(f'<image x="{ix:.1f}" y="{iy:.1f}" width="{size:.1f}" height="{size:.1f}" '
                   f'style="image-rendering:pixelated" preserveAspectRatio="none" '
                   f'href="data:image/png;base64,{t["png"]}"/>')
        out.append(rect(ix, iy, size, size, "none", 2, S.RULE))
        short = {"automobile": "car", "airplane": "plane"}.get(t["label"], t["label"])
        out.append(S.text(ix + size / 2, iy + size + 11, short, 9, S.MUTED, anchor="middle"))


def ill_vww(out, x, y, w, h):
    s = min(w - 52, h - 40)
    fx, fy = x + (w - s) / 2, y + 12
    out.append(rect(fx, fy, s, s, "#e3e9ec", 3))
    # a horizon and a person, as a 96x96 camera sees them
    out.append(rect(fx, fy + s * 0.68, s, s * 0.32, "#d3dbe0"))
    px, py = fx + s * 0.56, fy + s * 0.3
    out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{s * 0.085:.1f}" fill="{S.INK}"/>')
    out.append(f'<path d="M{px - s * 0.15:.1f} {fy + s * 0.84:.1f} L{px - s * 0.15:.1f} {py + s * 0.24:.1f} '
               f'Q{px - s * 0.15:.1f} {py + s * 0.13:.1f} {px - s * 0.05:.1f} {py + s * 0.13:.1f} '
               f'L{px + s * 0.05:.1f} {py + s * 0.13:.1f} Q{px + s * 0.15:.1f} {py + s * 0.13:.1f} '
               f'{px + s * 0.15:.1f} {py + s * 0.24:.1f} L{px + s * 0.15:.1f} {fy + s * 0.84:.1f} Z" fill="{S.INK}"/>')
    out.append(f'<circle cx="{fx + s * 0.22:.1f}" cy="{fy + s * 0.2:.1f}" r="{s * 0.07:.1f}" fill="#f2c46d"/>')
    # viewfinder corners
    L, o = s * 0.14, 5
    for cx, cy, dx, dy in ((fx - o, fy - o, 1, 1), (fx + s + o, fy - o, -1, 1),
                           (fx - o, fy + s + o, 1, -1), (fx + s + o, fy + s + o, -1, -1)):
        out.append(f'<path d="M{cx + dx * L:.1f} {cy:.1f} L{cx:.1f} {cy:.1f} L{cx:.1f} {cy + dy * L:.1f}" '
                   f'fill="none" stroke="{GREEN}" stroke-width="2.4" stroke-linecap="round"/>')
    out.append(S.text(x + w / 2, fy + s + 18, "96 × 96 pixels", 10, S.MUTED, anchor="middle"))


JOBS = [  # key, illustration, what goes in, what comes out
    ("kws", ill_kws, "1 s of speech", [("yes", True), ("no", False), ("stop", False), ("…", False)], "12 classes"),
    ("sww", ill_sww, "live audio", [("Marvin", True), ("other", False), ("silence", False)], "3 classes"),
    ("ad", ill_ad, "a machine's sound", [("anomaly", True), ("normal", False)], "a score"),
    ("ic", ill_ic, "a 32 × 32 photo", [("cat", True), ("ship", False), ("…", False)], "10 classes"),
    ("vww", ill_vww, "a camera frame", [("person", True), ("no person", False)], "2 classes"),
]


def tasks(W, name, gid, phone):
    M = 22 if phone else 28
    out = [S.text(M, 40, "Five small jobs", S.TITLE, weight="bold"),
           S.text(M, 63, "the MLPerf Tiny benchmark: one small int8 model per job" if not phone
                  else "MLPerf Tiny: one small int8 model per job", S.SUB, S.MUTED)]
    top = 86
    if not phone:
        gap = 14
        cw = (W - 2 * M - 4 * gap) / 5
        ch = 330
        for i, (k, draw, din, douts, ncls) in enumerate(JOBS):
            m = BY[k]
            x = M + i * (cw + gap)
            out.append(rect(x, top, cw, ch, WHITE, 8, S.RULE))
            out.append(rect(x + 8, top + 8, cw - 16, 158, PANEL, 6))
            draw(out, x + 8, top + 8, cw - 16, 158)
            ty = top + 192
            out.append(S.text(x + 12, ty, m["task"], 13, S.INK, weight="bold"))
            out.append(S.text(x + 12, ty + 20, "in:  " + din, 11, S.MUTED))
            out.append(S.text(x + 12, ty + 44, "out:", 11, S.MUTED))
            chips(out, x + 12 + S.width_of("out: ", 11), ty + 44, douts, 10, x + cw - 8)
            out.append(f'<line x1="{x + 12}" y1="{ty + 64}" x2="{x + cw - 12}" y2="{ty + 64}" stroke="{CELL}"/>')
            out.append(S.text(x + 12, ty + 84, f'{m["model"]} · {round(m["kb"])} KB', 11, S.INK))
            out.append(S.text(x + 12, ty + 102, f'{mfmt(m["macs"])} multiply-adds', 11, S.MUTED))
            out.append(S.text(x + 12, ty + 120, f'{m["layers"]} ops · {ncls}', 11, S.MUTED))
        y = top + ch + 26
    else:
        ch, gap = 168, 10
        for i, (k, draw, din, douts, ncls) in enumerate(JOBS):
            m = BY[k]
            y0 = top + i * (ch + gap)
            out.append(rect(M, y0, W - 2 * M, ch, WHITE, 8, S.RULE))
            iw = 150
            out.append(rect(M + 8, y0 + 8, iw, ch - 16, PANEL, 6))
            draw(out, M + 8, y0 + 8, iw, ch - 16)
            tx = M + iw + 20
            out.append(S.text(tx, y0 + 28, m["task"], 12, S.INK, weight="bold"))
            out.append(S.text(tx, y0 + 48, din, 10, S.MUTED))
            chips(out, tx, y0 + 72, douts[:2], 10, W - M - 6)
            out.append(S.text(tx, y0 + 104, f'{m["model"]}', 10, S.INK))
            out.append(S.text(tx, y0 + 120, f'{round(m["kb"])} KB', 10, S.INK))
            out.append(S.text(tx, y0 + 140, f'{mfmt(m["macs"])} mult-adds', 10, S.MUTED))
        y = top + 5 * (ch + gap) + 14
    out += S.logo(W - M, y, 11 if phone else 12, anchor="end")
    S.write(name, S.head(W, y + 12, gid) + out + ["</svg>"])


# ------------------------------------------------------------ time
def marker(out, x, y, kind, r=6.5):
    if kind == "npu":
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{GREEN}" stroke="{WHITE}" stroke-width="1.5"/>')
    elif kind == "busy":
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r - 1}" fill="{WHITE}" stroke="{GREEN}" stroke-width="1.8"/>')
    elif kind == "mcu":
        out.append(rect(x - r, y - r, 2 * r, 2 * r, BLUE, 2, WHITE))
    else:   # mcu at -Os
        out.append(rect(x - r + 1, y - r + 1, 2 * r - 2, 2 * r - 2, WHITE, 2, BLUE, ' stroke-width="1.6"'))


def time_fig(W, name, gid, phone):
    M = 22 if phone else 28
    out = [S.text(M, 40, "Time per inference", S.TITLE, weight="bold"),
           S.text(M, 63, "same five models, log scale; lower work at the top" if not phone
                  else "same models, log scale", S.SUB, S.MUTED)]
    # legend
    ly = 92
    items = [("npu", "SL2619 NPU, one call"), ("busy", "NPU busy"), ("mcu", "STM32H5, -O3"), ("os", "STM32H5, -Os")]
    lx = M
    for i, (k, lab) in enumerate(items):
        if phone and i == 2:
            lx, ly = M, ly + 20
        marker(out, lx + 6, ly - 4, k, 5.5)
        out.append(S.text(lx + 18, ly, lab, 11 if not phone else 10, S.INK))
        lx += 18 + S.width_of(lab, 11 if not phone else 10) + 26
    x0 = M + (0 if phone else 210)
    x1 = W - M - (34 if phone else 60)
    lo, hi = math.log10(0.08), math.log10(1000)
    X = lambda v: x0 + (math.log10(v) - lo) / (hi - lo) * (x1 - x0)
    top = ly + 24
    rh = 62 if not phone else 74
    bottom = top + rh * len(M5)
    # guide lines and the 100 ms mark
    for v, lab in ((0.1, "0.1 ms"), (1, "1 ms"), (10, "10 ms"), (100, "100 ms"), (1000, "1 s")):
        out.append(f'<line x1="{X(v):.1f}" y1="{top}" x2="{X(v):.1f}" y2="{bottom}" stroke="{CELL}"/>')
        out.append(S.text(X(v), bottom + 18, lab, 11 if not phone else 10, S.MUTED, anchor="middle"))
    out.append(rect(X(100), top, X(1000) - X(100), bottom - top, ORANGE, extra=' fill-opacity="0.06"'))
    if not phone:
        out.append(S.text(X(1000) - 4, top + 13, "under 10 per second", 10, ORANGE, anchor="end"))
    for i, m in enumerate(M5):
        cy = top + i * rh + rh / 2 + (8 if phone else 0)
        if not phone:
            out.append(S.text(M, cy - 2, m["task"], 13, S.INK, weight="bold"))
            out.append(S.text(M, cy + 15, f'{mfmt(m["macs"])} multiply-adds', 11, S.MUTED))
        else:
            out.append(S.text(x0, cy - 20, m["task"], 11, S.INK, weight="bold"))
            out.append(S.text(x0 + S.width_of(m["task"] + " ", 11), cy - 20, f'· {mfmt(m["macs"])}', 10, S.MUTED))
        if i:
            out.append(f'<line x1="{M}" y1="{top + i * rh:.1f}" x2="{W - M}" y2="{top + i * rh:.1f}" stroke="{CELL}" stroke-dasharray="2 3"/>')
        xn = X(m["npu_ms"]) if m["npu_ms"] else None
        xs, xo = X(m["o3_ms"]), X(m["os_ms"])
        if xn:
            out.append(f'<line x1="{xn:.1f}" y1="{cy:.1f}" x2="{xs:.1f}" y2="{cy:.1f}" stroke="{BLUE_SOFT}" stroke-width="3"/>')
            marker(out, X(m["npu_busy_ms"]), cy, "busy", 5.5)
            marker(out, xn, cy, "npu")
            out.append(S.text(xn, cy + 22, tms(m["npu_ms"]), 10, GREEN_INK, anchor="middle"))
            if m.get("npu_note"):
                out.append(S.text(xn, cy + 35, "after a rewrite", 9, S.MUTED, anchor="middle"))
            ratio = m["o3_ms"] / m["npu_ms"]
            out.append(S.text((xn + xs) / 2, cy - 7, f"×{ratio:.0f}", 11, BLUE_INK, anchor="middle", weight="bold"))
        else:
            xc = X(0.6)
            out.append(f'<line x1="{xc - 5:.1f}" y1="{cy - 5:.1f}" x2="{xc + 5:.1f}" y2="{cy + 5:.1f}" stroke="{ORANGE}" stroke-width="2.2"/>')
            out.append(f'<line x1="{xc - 5:.1f}" y1="{cy + 5:.1f}" x2="{xc + 5:.1f}" y2="{cy - 5:.1f}" stroke="{ORANGE}" stroke-width="2.2"/>')
            out.append(S.text(xc, cy + 22, "compiler crash", 10, ORANGE, anchor="middle"))
        marker(out, xo, cy, "os", 5.5)
        marker(out, xs, cy, "mcu")
        out.append(S.text(xs, cy + 22, tms(m["o3_ms"]), 10, BLUE_INK, anchor="middle"))
    y = bottom + 46
    out.append(S.text(M, y, "×: STM32H5 at -O3 against one NPU call; NPU busy: the time the NPU itself works" if not phone
                      else "×: STM32H5 -O3 against one NPU call", 10 if phone else 11, S.MUTED))
    out += S.logo(W - M, y + 22, 11 if phone else 12, anchor="end")
    S.write(name, S.head(W, y + 34, gid) + out + ["</svg>"])


# ------------------------------------------------------------ memory
def fit_fig(W, name, gid, phone):
    M = 22 if phone else 28
    lim = R["limits"]
    out = [S.text(M, 40, "Does it fit on the microcontroller?" if not phone else "Does it fit on the MCU?", S.TITLE, weight="bold"),
           S.text(M, 63, "what each model takes from an Arduino sketch on the STM32H5" if not phone
                  else "what each model takes from a sketch", S.SUB, S.MUTED)]
    panels = [("Flash", "weights + TFLite Micro", lim["sketch_flash"], "1 MB per sketch",
               lambda m: [(m["kb"] * 1000, BLUE), (runtime(m), BLUE_SOFT)]),
              ("RAM", "working memory (arena)", lim["sketch_ram"], "128 KB per sketch",
               lambda m: [(m["arena"], BLUE)])]
    lw = 0 if phone else 190
    rh = 26
    y = 96
    if phone:
        pw, gapx = W - 2 * M, 0
    else:
        pw, gapx = (W - 2 * M - lw - 40) / 2, 40
    for p, (title, sub, cap, caplab, parts) in enumerate(panels):
        if phone:
            px, py = M, y + p * (rh * 5 + 110)
        else:
            px, py = M + lw + p * (pw + gapx), y
        out.append(S.text(px, py, title, 14, S.INK, weight="bold"))
        out.append(S.text(px + S.width_of(title + " ", 14), py, sub, 11, S.MUTED))
        bx0, bx1 = px, px + pw - (0 if phone else 10)
        scale = (bx1 - bx0) / (cap * 1.12)
        by = py + 24
        for i, m in enumerate(M5):
            yy = by + i * rh
            if phone:
                out.append(S.text(bx0, yy + 13, m["task"], 10, S.INK))
                bx = bx0 + 128
                sc = (bx1 - bx) / (cap * 1.12)
            else:
                bx, sc = bx0, scale
                if p == 0:
                    out.append(S.text(M, yy + 13, m["task"], 12, S.INK, weight="bold"))
            out.append(rect(bx, yy + 2, cap * sc, 14, CELL, 2))
            x = bx
            for v, col in parts(m):
                out.append(rect(x, yy + 2, v * sc, 14, col))
                x += v * sc
            tot = sum(v for v, _ in parts(m))
            pct = tot / cap * 100
            lab = f"{tot / KB:.0f} KB · {pct:.0f}%"
            inside = x + 6 + S.width_of(lab, 10) > bx + cap * sc - 4
            out.append(S.text(x - 6 if inside else x + 6, yy + 13, lab, 10,
                              WHITE if inside else S.INK, anchor="end" if inside else "start"))
        # the limit
        lx = bx + cap * sc
        out.append(f'<line x1="{lx:.1f}" y1="{by - 6}" x2="{lx:.1f}" y2="{by + 5 * rh + 4}" stroke="{ORANGE}" '
                   f'stroke-width="2" stroke-dasharray="4 3"/>')
        out.append(S.text(lx, by + 5 * rh + 20, caplab, 10, ORANGE, anchor="end" if phone else "middle"))
    # key
    ky = (y + 2 * (rh * 5 + 110) - 40) if phone else y + 24 + 5 * rh + 52
    kx = M + lw
    for col, lab in ((BLUE, "the model's own"), (BLUE_SOFT, "TFLite Micro and the Arduino core")):
        out.append(rect(kx, ky - 10, 12, 12, col, 2))
        out.append(S.text(kx + 18, ky, lab, 10 if phone else 11, S.INK))
        kx += 18 + S.width_of(lab, 11) + 26
        if phone:
            kx, ky = M, ky + 18
    yb = ky + (6 if phone else 30)
    out += S.logo(W - M, yb, 11 if phone else 12, anchor="end")
    S.write(name, S.head(W, yb + 12, gid) + out + ["</svg>"])


def runtime(m):
    """The sketch's flash minus the model and the embedded test data: the
    TFLite Micro code, CMSIS-NN and the Arduino core, at -O3."""
    ins = {"kws": 490, "sww": 1200, "ad": 640, "ic": 3072, "vww": 27648}[m["key"]]
    outs = {"kws": 12, "sww": 3, "ad": 640, "ic": 10, "vww": 2}[m["key"]]
    return m["flash_o3"] - m["kb"] * 1000 - m["n"] * (ins + outs)


# ------------------------------------------------------------ the wake-word rewrite
def cells(out, x, y, nx, ny, c, fill, stroke=WHITE, op=1.0, hi=None, hi_fill=None):
    """A grid of nx by ny squares of side c; hi: set of (i, j) drawn in hi_fill."""
    for j in range(ny):
        for i in range(nx):
            f = hi_fill if hi and (i, j) in hi else fill
            out.append(rect(x + i * c, y + j * c, c - 1, c - 1, f, 1, extra=f' fill-opacity="{op}"'))


def mark(out, x, y, ok):
    if ok:
        out.append(f'<circle cx="{x}" cy="{y}" r="9" fill="{GREEN}"/>')
        out.append(f'<path d="M{x - 4} {y} l3 3.5 l5.5 -6.5" fill="none" stroke="{WHITE}" stroke-width="2.2" '
                   f'stroke-linecap="round" stroke-linejoin="round"/>')
    else:
        out.append(f'<circle cx="{x}" cy="{y}" r="9" fill="{ORANGE}"/>')
        out.append(f'<path d="M{x - 3.5} {y - 3.5} l7 7 M{x + 3.5} {y - 3.5} l-7 7" stroke="{WHITE}" '
                   f'stroke-width="2.2" stroke-linecap="round"/>')


def rewrite_fig(W, name, gid, phone):
    M = 22 if phone else 28
    out = [S.text(M, 40, "Making the wake word run on the NPU", S.TITLE if not phone else 17, weight="bold"),
           S.text(M, 63, "three rewrites of the graph; each computes exactly the same numbers on a CPU" if not phone
                  else "three rewrites, the same numbers", S.SUB, S.MUTED)]
    # each step: title, (problem draw, problem text), (fix draw, fix text)
    def p1(out, x, y, w):          # a column 30 x 1
        c = 3.4
        cells(out, x + 6, y, 1, 30, c, S.INK, op=0.75)
        out.append(S.text(x + 22, y + 10, "30 × 1", 12, S.INK, weight="bold"))
        out.append(S.text(x + 22, y + 26, "time on the height,", 10, S.MUTED))
        out.append(S.text(x + 22, y + 40, "one pixel wide", 10, S.MUTED))
        return 104

    def f1(out, x, y, w):
        c = min(7, (w - 4) / 30)
        cells(out, x, y + 20, 30, 1, c, GREEN)
        out.append(S.text(x, y + 10, "1 × 30: time on the width", 12, S.INK, weight="bold"))
        out.append(S.text(x, y + 46, "a free reshape: same bytes", 10, S.MUTED))
        return 60

    def p2(out, x, y, w):
        c = 11
        cells(out, x, y + 20, 10, 1, c, BLUE)
        out.append(S.text(x, y + 10, "kernel 10 wide", 12, S.INK, weight="bold"))
        out.append(S.text(x, y + 50, "rejected; padded to 11, it", 10, S.MUTED))
        out.append(S.text(x, y + 64, "compiles but computes wrong", 10, S.MUTED))
        return 70

    def f2(out, x, y, w):
        c = 11
        cells(out, x, y + 20, 5, 1, c, BLUE)
        cells(out, x, y + 20 + c + 2, 5, 1, c, BLUE, op=0.55)
        out.append(S.text(x + 5 * c + 8, y + 29, "weights 1–5", 10, S.MUTED))
        out.append(S.text(x + 5 * c + 8, y + 42, "weights 6–10, input 5 later", 10, S.MUTED))
        out.append(S.text(x, y + 10, "two 5-wide halves", 12, S.INK, weight="bold"))
        out.append(S.text(x, y + 64, "side by side as 256 channels", 10, S.MUTED))
        return 70

    def p3(out, x, y, w):
        c = 9
        cells(out, x, y + 20, 15, 4, c, S.INK, op=0.75)
        out.append(rect(x - 3, y + 17, 15 * c + 5, 4 * c + 5, "none", 3, ORANGE, ' stroke-width="2"'))
        out.append(S.text(x, y + 10, "kernel covers all 15 steps", 12, S.INK, weight="bold"))
        out.append(S.text(x, y + 76, "15 × 128 in, 1 × 128 out: crash", 10, S.MUTED))
        return 84

    def f3(out, x, y, w):
        c = 9
        cells(out, x, y + 20, 15, 4, c, S.INK, op=0.75)
        ax = x + 15 * c + 8
        out.append(f'<line x1="{ax}" y1="{y + 38}" x2="{ax + 22}" y2="{y + 38}" stroke="{S.FAINT}" stroke-width="1.3" marker-end="url(#arr14)"/>')
        sx = ax + 30
        n = int(max(8, min(26, (x + w - sx) / 5)))
        for i in range(n):
            out.append(rect(sx + i * 5, y + 20, 4, 36, GREEN, 1, extra=f' fill-opacity="{0.45 + 0.55 * (i % 4 == 0)}"'))
        out.append(S.text(x, y + 10, "flatten, then a 1 × 1 conv", 12, S.INK, weight="bold"))
        out.append(S.text(x, y + 76, "1920 channels in, 128 out: compiles", 10, S.MUTED))
        return 84

    steps = [("1", "Turn it sideways", "the NPU hangs", p1, "runs", f1),
             ("2", "Split the wide kernel", "wrong", p2, "exact", f2),
             ("3", "Rewrite the last layer", "compiler crash", p3, "compiles", f3)]
    y = 92
    if not phone:
        cx = [M + 250, M + 250 + 345]
        out.append(S.text(cx[0], y, "AS DELIVERED", 11, S.MUTED, weight="bold"))
        out.append(S.text(cx[1], y, "REWRITTEN", 11, GREEN_INK, weight="bold"))
        y += 22
        for num, title, bad, pd, good, fd in steps:
            out.append(rect(M, y, W - 2 * M, 128 if num == "1" else 110, WHITE, 8, S.RULE))
            out.append(f'<circle cx="{M + 24}" cy="{y + 26}" r="12" fill="{S.INK}"/>')
            out.append(S.text(M + 24, y + 31, num, 13, WHITE, anchor="middle", weight="bold"))
            out.append(S.text(M + 46, y + 31, title, 13, S.INK, weight="bold"))
            h = pd(out, cx[0], y + 18, 250)
            mark(out, cx[1] - 52, y + 30, False)
            out.append(S.text(cx[1] - 52, y + 54, bad, 10, ORANGE, anchor="middle"))
            out.append(f'<line x1="{cx[1] - 38}" y1="{y + 30}" x2="{cx[1] - 10}" y2="{y + 30}" stroke="{S.FAINT}" stroke-width="1.5" marker-end="url(#arr14)"/>')
            fd(out, cx[1], y + 18, 255)
            mark(out, W - M - 30, y + 30, True)
            out.append(S.text(W - M - 30, y + 52, good, 10, GREEN_INK, anchor="middle"))
            y += (128 if num == "1" else 110) + 12
    else:
        for num, title, bad, pd, good, fd in steps:
            hb = {"1": 108, "2": 70, "3": 84}[num]
            hf = {"1": 60, "2": 70, "3": 84}[num]
            H = 44 + hb + 20 + hf + 14
            out.append(rect(M, y, W - 2 * M, H, WHITE, 8, S.RULE))
            out.append(f'<circle cx="{M + 22}" cy="{y + 22}" r="11" fill="{S.INK}"/>')
            out.append(S.text(M + 22, y + 27, num, 12, WHITE, anchor="middle", weight="bold"))
            out.append(S.text(M + 42, y + 27, title, 12, S.INK, weight="bold"))
            pd(out, M + 14, y + 44, W - 2 * M - 60)
            mark(out, W - M - 22, y + 56, False)
            fd(out, M + 14, y + 44 + hb + 20, W - 2 * M - 60)
            mark(out, W - M - 22, y + 44 + hb + 32, True)
            y += H + 10
    out.append(S.text(M, y + 14, "Result: every layer on the NPU, 0.68 ms; the reference's answer on all 282 steps of a real recording"
                      if not phone else "Result: all on the NPU, 0.68 ms, same answers", 11, S.INK))
    out += S.logo(W - M, y + 38, 11 if phone else 12, anchor="end")
    S.write(name, S.head(W, y + 50, gid) + out + ["</svg>"])


BUMP = {"9": "10", "10": "11", "11": "12"}


def bump(stem):
    path = os.path.join(ROOT, "docs", "img", f"{stem}-sm.svg")
    svg = open(path).read()
    svg = re.sub(r'font-size="(\d+)"', lambda m: f'font-size="{BUMP.get(m.group(1), m.group(1))}"', svg)
    open(path, "w").write(svg)


def main():
    tasks(1000, "029-1-tasks.svg", "0291", False)
    tasks(400, "029-1-tasks-sm.svg", "0291s", True)
    time_fig(1000, "029-2-time.svg", "0292", False)
    time_fig(400, "029-2-time-sm.svg", "0292s", True)
    fit_fig(1000, "029-3-fit.svg", "0293", False)
    fit_fig(400, "029-3-fit-sm.svg", "0293s", True)
    rewrite_fig(1000, "029-4-rewrite.svg", "0294", False)
    rewrite_fig(400, "029-4-rewrite-sm.svg", "0294s", True)
    import model_figs
    for k in ("ad", "sww", "kws", "vww", "ic"):
        model_figs.card(1000, f"029-m-{k}.svg", f"029m{k}", False, k)
        model_figs.card(400, f"029-m-{k}-sm.svg", f"029m{k}s", True, k)
    src = os.path.join(ROOT, "docs", "img", "029-1-tasks.svg")
    dest = os.path.join(ROOT, "docs", "img", "029-og.png")
    subprocess.run(["rsvg-convert", "-w", "1200", src, "-o", dest], check=True)
    print(dest)


if __name__ == "__main__":
    main()
