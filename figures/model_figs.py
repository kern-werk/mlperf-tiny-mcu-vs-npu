"""Post 029, one figure per model: what the model does, on real data, and how it ran on the two chips.

    imported by make_figures.py -> 029-m-{ad,sww,kws,vww,ic}.svg / -sm

Data: real_fig.json, packed by analysis/pack_figures.py from the real-data runs of 20 Nov 2026
(Speech Commands test set, the MLPerf Tiny wake-word recording, ToyCar from DCASE 2020, CIFAR-10, CC BY photos
from COCO val2017), and results.json for times, memory and the agreement counts.
"""

import base64
import json
import math
import os
import struct
import zlib

import style as S

HERE = os.path.dirname(os.path.abspath(__file__))
J = json.load(open(os.path.join(os.path.dirname(HERE), "results", "real_fig.json")))
R = json.load(open(os.path.join(os.path.dirname(HERE), "results", "results.json")))
BY = {m["key"]: m for m in R["models"]}
THUMBS = json.load(open(os.path.join(os.path.dirname(HERE), "results", "cifar_thumbs.json")))

GREEN, GREEN_INK = S.BRAND, "#00785a"
BLUE, BLUE_INK, BLUE_SOFT = "#3a6ea5", "#2c5585", "#c9d8ea"
ORANGE = "#d9822b"
PANEL, CELL, WHITE = "#f6f8f9", "#dfe4e7", "#ffffff"


# ------------------------------------------------------------ helpers
def rect(x, y, w, h, fill, rx=0, stroke=None, extra=""):
    st = f' stroke="{stroke}"' if stroke else ""
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}"{st}{extra}/>'


def hexrgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


STOPS = [(0.0, hexrgb("#f4f7f8")), (0.55, hexrgb("#7fd8c0")), (0.8, hexrgb(GREEN)), (1.0, hexrgb("#005c45"))]


def cmap(v):
    v = 0.0 if v != v else max(0.0, min(1.0, v))
    for (a, ca), (b, cb) in zip(STOPS, STOPS[1:]):
        if v <= b:
            t = (v - a) / (b - a)
            return tuple(round(ca[i] + t * (cb[i] - ca[i])) for i in range(3))
    return STOPS[-1][1]


def png(rows):
    """rows: list of lists of (r, g, b). A minimal PNG, base64."""
    h, w = len(rows), len(rows[0])
    raw = b"".join(b"\x00" + bytes(c for px in row for c in px) for row in rows)

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    data = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
    return base64.b64encode(data).decode()


def heat(out, x, y, w, h, grid, lo, hi, pixelated=True):
    """grid[row][col] values; row 0 drawn at the top."""
    rows = [[cmap((v - lo) / (hi - lo)) for v in r] for r in grid]
    st = ' style="image-rendering:pixelated"' if pixelated else ""
    out.append(f'<image x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" preserveAspectRatio="none"{st} '
               f'href="data:image/png;base64,{png(rows)}"/>')


def mark(out, x, y, ok, r=8):
    if ok:
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{GREEN}"/>')
        out.append(f'<path d="M{x - r * 0.45:.1f} {y:.1f} l{r * 0.33:.1f} {r * 0.38:.1f} l{r * 0.6:.1f} {-r * 0.72:.1f}" fill="none" '
                   f'stroke="{WHITE}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>')
    else:
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{ORANGE}"/>')
        d = r * 0.38
        out.append(f'<path d="M{x - d:.1f} {y - d:.1f} l{2 * d:.1f} {2 * d:.1f} M{x + d:.1f} {y - d:.1f} l{-2 * d:.1f} {2 * d:.1f}" '
                   f'stroke="{WHITE}" stroke-width="2" stroke-linecap="round"/>')


def tms(v):
    return f"{v:.2f} ms" if v < 1 else (f"{v:.1f} ms" if v < 20 else f"{v:.0f} ms")


def poly(out, pts, color, width=1.6, dash=None, op=1.0):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}" fill="none" stroke="{color}" '
               f'stroke-width="{width}" stroke-linejoin="round"{d} stroke-opacity="{op}"/>')


def fmt(n):
    return f"{n:,}"


# ------------------------------------------------------------ the right-hand panel: the two chips
def chips_panel(out, x, y, w, key, h=None):
    m = BY[key]
    a = m["real"]
    out.append(rect(x, y, w, h or PANEL_H, WHITE, 8, S.RULE))
    px, pw = x + 16, w - 32
    yy = y + 26
    out.append(S.text(px, yy, "ON THE TWO CHIPS", 11, S.MUTED, weight="bold"))
    # time, log scale 0.05 ms .. 1 s
    yy += 26
    out.append(S.text(px, yy, "Time per inference", 12, S.INK, weight="bold"))
    lo, hi = math.log10(0.05), math.log10(1000)
    ax0, ax1 = px + 64, px + pw - 8
    X = lambda v: ax0 + (math.log10(v) - lo) / (hi - lo) * (ax1 - ax0)
    r1, r2 = yy + 24, yy + 52
    for v, lab in ((0.1, "0.1"), (1, "1"), (10, "10"), (100, "100 ms"), (1000, "1 s")):
        out.append(f'<line x1="{X(v):.1f}" y1="{r1 - 12}" x2="{X(v):.1f}" y2="{r2 + 10}" stroke="{CELL}"/>')
        out.append(S.text(X(v), r2 + 24, lab, 9, S.FAINT, anchor="middle"))
    out.append(S.text(px, r1 + 4, "NPU", 11, GREEN_INK, weight="bold"))
    out.append(S.text(px, r2 + 4, "MCU", 11, BLUE_INK, weight="bold"))
    xn, xb, xm = X(m["npu_ms"]), X(m["npu_busy_ms"]), X(m["o3_ms"])
    out.append(f'<line x1="{ax0:.1f}" y1="{r1}" x2="{xn:.1f}" y2="{r1}" stroke="{GREEN}" stroke-width="3" stroke-opacity="0.35"/>')
    out.append(f'<line x1="{ax0:.1f}" y1="{r2}" x2="{xm:.1f}" y2="{r2}" stroke="{BLUE}" stroke-width="3" stroke-opacity="0.35"/>')
    out.append(f'<circle cx="{xb:.1f}" cy="{r1}" r="4.5" fill="{WHITE}" stroke="{GREEN}" stroke-width="1.8"/>')
    out.append(f'<circle cx="{xn:.1f}" cy="{r1}" r="6" fill="{GREEN}" stroke="{WHITE}" stroke-width="1.5"/>')
    out.append(rect(xm - 6, r2 - 6, 12, 12, BLUE, 2, WHITE))
    out.append(S.text(xn + 10, r1 + 4, tms(m["npu_ms"]), 11, GREEN_INK))
    lab = tms(m["o3_ms"])
    if xm + 10 + S.width_of(lab, 11) < x + w - 6:
        out.append(S.text(xm + 10, r2 + 4, lab, 11, BLUE_INK))
    else:
        out.append(S.text(xm - 10, r2 - 9, lab, 11, BLUE_INK, anchor="end"))
    yy = r2 + 46
    out.append(S.text(px, yy, f'×{m["o3_ms"] / m["npu_ms"]:.0f} per call', 12, S.INK, weight="bold"))
    out.append(S.text(px + S.width_of(f'×{m["o3_ms"] / m["npu_ms"]:.0f} per call ', 12), yy,
                      f'· ×{m["o3_ms"] / m["npu_busy_ms"]:.0f} on NPU busy time', 11, S.MUTED))
    # same answers
    yy += 32
    out.append(S.text(px, yy, "Same answer as the reference", 12, S.INK, weight="bold"))
    for k, (chip, col) in enumerate((("NPU", GREEN_INK), ("MCU", BLUE_INK))):
        n, N, what = a[chip.lower()]
        ly = yy + 24 + k * 22
        if n == N:
            mark(out, px + 7, ly - 4, True, 7)
        else:
            out.append(f'<circle cx="{px + 7}" cy="{ly - 4}" r="6.2" fill="{WHITE}" stroke="{GREEN}" stroke-width="1.6"/>')
            out.append(S.text(px + 7, ly - 0.5, "≈", 10, GREEN_INK, anchor="middle", weight="bold"))
        out.append(S.text(px + 22, ly, chip, 11, col, weight="bold"))
        out.append(S.text(px + 56, ly, f"{fmt(n)} of {fmt(N)} {what}", 11, S.INK))
    # fit
    yy += 24 + 2 * 22 + 18
    out.append(S.text(px, yy, "Share of an Arduino sketch", 12, S.INK, weight="bold"))
    lim = R["limits"]
    for k, (lab, v, cap) in enumerate((("flash", m["kb"] * 1000 + runtime_bytes(m), lim["sketch_flash"]),
                                       ("RAM", m["arena"], lim["sketch_ram"]))):
        ly = yy + 22 + k * 20
        out.append(S.text(px, ly, lab, 11, S.MUTED))
        bx, bw = px + 56, pw - 56 - 44
        out.append(rect(bx, ly - 9, bw, 10, CELL, 2))
        out.append(rect(bx, ly - 9, bw * v / cap, 10, BLUE, 2))
        out.append(S.text(px + pw, ly, f"{v / cap * 100:.0f}%", 11, S.INK, anchor="end"))


PANEL_H = 318


def runtime_bytes(m):
    ins = {"kws": 490, "sww": 1200, "ad": 640, "ic": 3072, "vww": 27648}[m["key"]]
    outs = {"kws": 12, "sww": 3, "ad": 640, "ic": 10, "vww": 2}[m["key"]]
    return m["flash_o3"] - m["kb"] * 1000 - m["n"] * (ins + outs)


# ------------------------------------------------------------ left panels: the job, on real data
def left_kws(out, x, y, w, phone):
    ex = J["kws"]["examples"]
    feats = [e["feat"] for e in ex]
    # per coefficient range over the four clips, so every row shows its own contrast
    lo = [min(f[t][c] for f in feats for t in range(49)) for c in range(10)]
    hi = [max(f[t][c] for f in feats for t in range(49)) for c in range(10)]
    cols = 2 if phone else 4
    gap = 14
    cw = (w - (cols - 1) * gap) / cols
    ch = 186
    for i, e in enumerate(ex):
        r_, c = divmod(i, cols)
        cx, cy = x + c * (cw + gap), y + r_ * (ch + 12)
        heard = f'“{e["word"]}”'
        out.append(S.text(cx, cy + 14, heard, 13, S.INK, weight="bold"))
        # waveform envelope
        env = e["env"]
        wy, wh = cy + 26, 36
        n = len(env)
        for k in range(0, n, 2):
            a = max(env[k], env[k + 1] if k + 1 < n else 0)
            hh = max(1.2, a * wh)
            xx = cx + k / (n - 1) * cw
            out.append(f'<line x1="{xx:.1f}" y1="{wy + wh / 2 - hh / 2:.1f}" x2="{xx:.1f}" y2="{wy + wh / 2 + hh / 2:.1f}" '
                       f'stroke="{S.INK}" stroke-opacity="0.7" stroke-width="1.4" stroke-linecap="round"/>')
        # the 49 x 10 features the model reads (time across, coefficient down)
        hy = wy + wh + 10
        grid = [[(e["feat"][t][cc] - lo[cc]) / max(1, hi[cc] - lo[cc]) for t in range(49)] for cc in range(10)]
        heat(out, cx, hy, cw, 50, grid, 0, 1)
        out.append(rect(cx, hy, cw, 50, "none", 2, S.RULE))
        # the answer
        ay = hy + 50 + 26
        ok = e["answer"] == e["label"]
        mark(out, cx + 8, ay - 4, ok, 8)
        out.append(S.text(cx + 22, ay, e["answer"], 12, S.INK, weight="bold"))
        out.append(S.text(cx + 22 + S.width_of(e["answer"] + " ", 12), ay, f'{e["p"] * 100:.0f}%', 11, S.MUTED))
    rows = math.ceil(len(ex) / cols)
    yy = y + rows * (ch + 12) - 4
    k = J["kws"]
    out.append(S.text(x, yy, "1 s of speech, as 49 × 10 features; 10 words, silence, or unknown (as “backward”)." if not phone
                      else "1 s of speech as 49 × 10 features, 12 classes", 11, S.MUTED))
    out.append(S.text(x, yy + 18, f'Right on {k["ref_acc"] * 100:.1f}% of the {fmt(k["n"])} clips of the Speech Commands test set.'
                      if not phone else f'{k["ref_acc"] * 100:.1f}% right on {fmt(k["n"])} test clips', 11, S.INK))
    return yy + 18 - y


def left_sww(out, x, y, w, phone):
    s = J["sww"]
    T = 10.0
    X = lambda t: x + t / T * w
    lw = w
    # where the word is
    for t0, _g in s["marvin"]:
        out.append(rect(X(t0), y + 18, X(t0 + 1.0) - X(t0), 44 + 12 + 56 + 22 + 60 + 8, GREEN, 3, extra=' fill-opacity="0.10"'))
        out.append(S.text(X(t0 + 0.5), y + 12, "“Marvin”", 11, GREEN_INK, anchor="middle", weight="bold"))
    # audio
    env = s["env"]
    wy, wh = y + 26, 44
    n = len(env)
    for k in range(n):
        hh = max(1.0, env[k] * wh)
        xx = x + k / (n - 1) * lw
        out.append(f'<line x1="{xx:.1f}" y1="{wy + wh / 2 - hh / 2:.1f}" x2="{xx:.1f}" y2="{wy + wh / 2 + hh / 2:.1f}" '
                   f'stroke="{S.INK}" stroke-opacity="0.65" stroke-width="{0.9 if phone else 1.1}"/>')
    # the features: 40 log-mel bands every 32 ms, low pitch at the bottom
    hy = wy + wh + 12
    spec = s["spec"]
    grid = [[spec[t][b] for t in range(len(spec))] for b in range(39, -1, -1)]
    heat(out, x, hy, X(len(spec) * s["frame_s"]) - x, 56, grid, -128, 40, pixelated=False)
    out.append(rect(x, hy, X(len(spec) * s["frame_s"]) - x, 56, "none", 2, S.RULE))
    # the score
    py, ph = hy + 56 + 22, 60
    out.append(rect(x, py, lw, ph, PANEL, 3))
    out.append(f'<line x1="{x}" y1="{py + ph / 2:.1f}" x2="{x + lw}" y2="{py + ph / 2:.1f}" stroke="{CELL}" stroke-dasharray="3 3"/>')
    te = lambda i: (i + s["window"]) * s["frame_s"]
    poly(out, [(X(te(i)), py + ph - p * ph) for i, p in enumerate(s["p_ref"])], S.INK, 1.2, "3 2", 0.8)
    poly(out, [(X(te(i)), py + ph - p * ph) for i, p in enumerate(s["p_npu"])], GREEN, 2.0)
    out.append(S.text(x + 4, py - 6, "Marvin score, after each 32 ms step" if not phone else "Marvin score", 10, S.MUTED))
    # time axis
    ay = py + ph + 16
    for t in range(0, 11, 2 if phone else 1):
        out.append(S.text(X(t), ay, f"{t} s" if t in (0, 10) else str(t), 9, S.FAINT, anchor="middle" if 0 < t < 10 else ("start" if t == 0 else "end")))
    yy = ay + 24
    out.append(S.text(x, yy, "10 s of music with “Marvin” said three times. Every 32 ms the" if not phone
                      else "10 s of music, “Marvin” said 3 times;", 11, S.MUTED))
    out.append(S.text(x, yy + 18, "model scores the last second (30 × 40 features)." if not phone
                      else "every 32 ms the model scores the last 1 s", 11, S.MUTED))
    out.append(S.text(x, yy + 36, "Green: the NPU; dashed, underneath: the reference." if not phone
                      else "green: NPU; dashed: reference", 11, S.INK))
    return yy + 36 - y


def left_ad(out, x, y, w, phone):
    a = J["ad"]
    cw = w if phone else w * 0.56
    yy = y
    emax = max(max(a["normal"]["err"]), max(a["anomaly"]["err"]))
    for k, lab, col in (("normal", "normal", S.INK), ("anomaly", "anomalous", ORANGE)):
        c = a[k]
        sc = sum(c["err"]) / len(c["err"])
        out.append(S.text(x, yy + 14, f"A {lab} run, 10 s", 12, col, weight="bold"))
        out.append(S.text(x + cw, yy + 14, f"score {sc:.1f}", 11, col, anchor="end", weight="bold"))
        mel = c["mel"]                       # 64 bands x T, low at index 0
        grid = [mel[b] for b in range(len(mel) - 1, -1, -1)]
        heat(out, x, yy + 22, cw, 48, grid, -55, -5, pixelated=False)
        out.append(rect(x, yy + 22, cw, 48, "none", 2, S.RULE))
        ey, eh = yy + 76, 30
        out.append(rect(x, ey, cw, eh, PANEL, 2))
        e = c["err"]
        poly(out, [(x + i / (len(e) - 1) * cw, ey + eh - v / emax * eh) for i, v in enumerate(e)], col, 1.2)
        yy += 76 + eh + 18
    out.append(S.text(x, yy + 2, "top: the sound in 128 mel bands; below: how badly" if not phone
                      else "top: 128 mel bands; below: rebuild error", 10, S.MUTED))
    if not phone:
        out.append(S.text(x, yy + 16, "the model rebuilds it, step by step", 10, S.MUTED))
    # all 100 runs: two histograms
    if phone:
        sx, sy, sw = x, yy + 34, w
    else:
        sx, sy, sw = x + cw + 30, y, w - cw - 30
    clips = a["clips"]
    lo, hi, bw = 10.0, 14.5, 0.25
    nb = int(round((hi - lo) / bw))
    X = lambda v: sx + (v - lo) / (hi - lo) * sw
    out.append(S.text(sx, sy + 14, "100 runs of toy car 1", 12, S.INK, weight="bold"))
    unit = 4.2
    for k, (anom, lab, col) in enumerate(((False, "50 normal", S.INK), (True, "50 anomalous", ORANGE))):
        base = sy + 96 + k * 84
        out.append(S.text(sx, base - 62, lab, 11, col))
        cnt = [0] * nb
        for c in clips:
            if c["anomalous"] == anom:
                cnt[min(nb - 1, max(0, int((c["score"] - lo) / bw)))] += 1
        for b, n in enumerate(cnt):
            if n:
                out.append(rect(X(lo + b * bw) + 0.8, base - n * unit, X(lo + bw) - X(lo) - 1.6, n * unit, col, 1,
                                extra=' fill-opacity="0.8"'))
        out.append(f'<line x1="{sx}" y1="{base}" x2="{sx + sw}" y2="{base}" stroke="{S.RULE}"/>')
    ay = sy + 96 + 84 + 16
    for v in range(10, 15):
        out.append(S.text(X(v), ay, str(v), 9, S.FAINT, anchor="middle"))
    out.append(S.text(sx + sw / 2, ay + 15, "anomaly score", 10, S.MUTED, anchor="middle"))
    out.append(S.text(sx, ay + 40, f'AUC {auc(clips):.2f} on these 100;', 11, S.INK))
    out.append(S.text(sx, ay + 58, f'{sum(a["auc_all"].values()) / 4:.2f} on all 2,459 test runs', 11, S.INK))
    out.append(S.text(sx, ay + 76, "of four toy cars", 11, S.INK))
    end = (ay + 76) if phone else max(yy + 16, ay + 76)
    return end - y


def auc(clips):
    pos = [c["score"] for c in clips if c["anomalous"]]
    neg = [c["score"] for c in clips if not c["anomalous"]]
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def grid4(w, gap):
    return (w - 3 * gap) / 4


def left_ic(out, x, y, w, phone):
    first = J["ic"]["first"][:8]
    gap = 12 if phone else 18
    s = grid4(w, gap)
    rh = s + (48 if phone else 52)
    for i, f in enumerate(first):
        r_, c = divmod(i, 4)
        ix, iy = x + c * (s + gap), y + r_ * rh
        t = THUMBS[i]
        out.append(f'<image x="{ix:.1f}" y="{iy:.1f}" width="{s:.1f}" height="{s:.1f}" style="image-rendering:pixelated" '
                   f'preserveAspectRatio="none" href="data:image/png;base64,{t["png"]}"/>')
        out.append(rect(ix, iy, s, s, "none", 2, S.RULE))
        ok = f["answer"] == f["label"]
        mark(out, ix + 7, iy + s + 17, ok, 7)
        out.append(S.text(ix + 19, iy + s + 21, f["answer"], 12 if not phone else 11, S.INK if ok else ORANGE, weight="bold"))
        if not ok:
            out.append(S.text(ix + 19 - (14 if phone else 0), iy + s + 37, f'a {f["label"]}' if phone else f'it is a {f["label"]}', 10, S.MUTED))
    yy = y + 2 * rh + 4
    ic = J["ic"]
    out.append(S.text(x, yy, "32 × 32 photos, sorted into ten classes; under each, the model's answer." if not phone
                      else "32 × 32 photos, 10 classes", 11, S.MUTED))
    out.append(S.text(x, yy + 18, f'Right on {ic["ref_acc"] * 100:.1f}% of the first {fmt(ic["n"])} CIFAR-10 test photos.'
                      if not phone else f'{ic["ref_acc"] * 100:.1f}% right on {fmt(ic["n"])} test photos', 11, S.INK))
    return yy + 18 - y


VWW_PICK = [374369, 576566, 81988, 94326, 347930, 67896, 527695, 393014]


def left_vww(out, x, y, w, phone):
    ph = {p["id"]: p for p in J["vww"]["photos"]}
    gap = 12 if phone else 18
    s = grid4(w, gap)
    rh = s + 62
    for i, pid in enumerate(VWW_PICK):
        p = ph[pid]
        r_, c = divmod(i, 4)
        if c == 0:
            out.append(S.text(x, y + r_ * (rh + 22) + 10, "WITH A PERSON" if r_ == 0 else "WITHOUT A PERSON", 10, S.MUTED, weight="bold"))
        ix, iy = x + c * (s + gap), y + r_ * (rh + 22) + 20
        out.append(f'<image x="{ix:.1f}" y="{iy:.1f}" width="{s:.1f}" height="{s:.1f}" preserveAspectRatio="none" '
                   f'href="data:image/png;base64,{p["png"]}"/>')
        out.append(rect(ix, iy, s, s, "none", 2, S.RULE))
        pp = p["p_person"]
        by = iy + s + 9
        out.append(rect(ix, by, s, 6, CELL, 2))
        out.append(rect(ix, by, s * pp, 6, GREEN if pp >= 0.5 else S.FAINT, 2))
        ans = pp >= 0.5
        ok = ans == bool(p["person"])
        mark(out, ix + 7, by + 24, ok, 7)
        out.append(S.text(ix + 19, by + 28, "person" if ans else "none", 12 if not phone else 11, S.INK if ok else ORANGE, weight="bold"))
        if not phone:
            out.append(S.text(ix + s, by + 28, f"{pp * 100:.0f}%", 10, S.MUTED, anchor="end"))
    yy = y + 2 * (rh + 22) + 2
    v = R["vww_coco"]
    out.append(S.text(x, yy, "96 × 96 frames, as the model sees them; bar: its person score." if not phone
                      else "96 × 96 frames; bar: person score", 11, S.MUTED))
    out.append(S.text(x, yy + 18, f'Right on {v["reference_acc_500"] * 100:.0f}% of 500 COCO photos, half with a person.'
                      if not phone else f'{v["reference_acc_500"] * 100:.0f}% right on 500 COCO photos', 11, S.INK))
    return yy + 18 - y


CARDS = {  # key: title, subtitle, left drawing
    "ad": ("Anomaly detection", "is this machine running normally?", left_ad),
    "sww": ("Wake word", "listen to a live stream for one word", left_sww),
    "kws": ("Keyword spotting", "which word was said?", left_kws),
    "vww": ("Person detection", "is there a person in the frame?", left_vww),
    "ic": ("Image classification", "what is in the photo?", left_ic),
}


def card(W, name, gid, phone, key):
    title, sub, draw = CARDS[key]
    m = BY[key]
    M = 22 if phone else 28
    macs = f'{m["macs"] / 1e6:.2f}' if m["macs"] < 1e6 else f'{m["macs"] / 1e6:.1f}'
    out = [S.text(M, 40, title, S.TITLE, weight="bold"),
           S.text(M, 63, f'{sub} · {m["model"]}, {round(m["kb"])} KB' if not phone
                  else f'{m["model"]}, {round(m["kb"])} KB, {macs} M mult-adds', S.SUB, S.MUTED)]
    top = 86
    if not phone:
        lw = W - 2 * M - 330 - 20
        body = []
        h = draw(body, M + 18, top + 18, lw - 36, False)
        h = max(h + 36, PANEL_H)
        out.append(rect(M, top, lw, h, WHITE, 8, S.RULE))
        out += body
        chips_panel(out, W - M - 330, top, 330, key, h)
        y = top + h + 26
        out.append(S.text(M, y, f'{macs} million multiply-adds per inference · NPU: SL2619, 1 TOPS · MCU: STM32H5, Cortex-M33 at 240 MHz',
                          10, S.MUTED))
    else:
        body = []
        h = draw(body, M + 12, top + 14, W - 2 * M - 24, True)
        out.append(rect(M, top, W - 2 * M, h + 28, WHITE, 8, S.RULE))
        out += body
        y = top + h + 28 + 14
        chips_panel(out, M, y, W - 2 * M, key)
        y += PANEL_H + 24
        out.append(S.text(M, y, "NPU: SL2619 · MCU: STM32H5 at 240 MHz", 10, S.MUTED))
    out += S.logo(W - M, y + 22, 11 if phone else 12, anchor="end")
    S.write(name, S.head(W, y + 34, gid) + out + ["</svg>"])
