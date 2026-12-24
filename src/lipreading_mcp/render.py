"""The finished video: glowing lips, speech bubbles that follow heads, words that light up as spoken.

Shapes are signed distance fields evaluated only around each bubble, so edges, shadows and
tails stay smooth at any size and a frame costs milliseconds.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .faces import OVAL, Person
from .lips import contour, smooth
from .media import Info, Writer, frames
from .strips import font

COLORS = ["#3DFF88", "#4CC9FF", "#FFB84C", "#FF7AB8", "#B79CFF", "#FFF05A", "#FF7A5C", "#5CF2E3"]
LABEL = "AI lip-read · may be wrong"

RGB = tuple[float, float, float]


def _bgr(color: str) -> np.ndarray:
    c = color.lstrip("#")
    return np.array([int(c[i : i + 2], 16) for i in (4, 2, 0)], np.float32)


@dataclass(frozen=True)
class Theme:
    fill: str = "#FFFFFF"
    opacity: float = 0.97
    text: str = "#0C1116"
    on_accent: str = "#06120B"
    border: str | None = None  # None = no border, "accent" = the speaker's colour
    border_px: float = 0.0  # in units of font size
    radius: float = 0.75
    shadow: float = 0.26
    glow: float = 0.0
    frost: float = 0.0  # background blur, in units of font size
    face: str = "Inter-Bold.ttf"
    upper: bool = False
    upcoming: float = 0.42  # opacity of words not spoken yet
    pill: bool = True  # highlight the current word
    bubble: bool = True  # False = captions at the bottom


THEMES = {
    "clean": Theme(),
    "glass": Theme("#10151C", 0.62, "#FFFFFF", border="#FFFFFF33", border_px=0.05, shadow=0.28, frost=0.5, upcoming=0.42),
    "neon": Theme("#05070A", 0.86, "#FFFFFF", border="accent", border_px=0.085, shadow=0.2, glow=0.75, upcoming=0.4),
    "comic": Theme("#FFFFFF", 1.0, "#000000", border="#000000", border_px=0.12, radius=1.1, shadow=0.0,
                   face="ComicNeue-Bold.ttf", upper=True, upcoming=0.36, pill=False),
    "caption": Theme("#07090C", 0.72, "#FFFFFF", radius=0.5, shadow=0.2, upcoming=0.45, bubble=False),
}  # fmt: skip


@dataclass
class Line:
    """What one person says, and when each word lands."""

    who: str
    text: str
    start: float
    end: float
    words: list[tuple[str, float, float]] = field(default_factory=list)


def parse(text: str) -> list[tuple[str, bool]]:
    """Split into words, marking `[bracketed ones]` as uncertain."""
    out, unsure = [], False
    for token in text.split():
        unsure = unsure or "[" in token
        word = token.replace("[", "").replace("]", "")
        if word:
            out.append((word, unsure))
        if "]" in token:
            unsure = False
    return out


def plain(text: str) -> str:
    return " ".join(w for w, _ in parse(text))


def speakers(people: list[Person], names: dict[str, str] | None) -> dict[str, tuple[str, str]]:
    """label -> (display name, colour). The same name keeps its colour across cuts.

    A name that is another person's letter, {"C": "A"}, links the two without showing a name.
    """
    names = dict(names or {})
    labels = {p.label for p in people}
    same = {a: b for a, b in names.items() if b in labels}
    names = {a: b for a, b in names.items() if a not in same}
    order: dict[str, str] = {}
    out = {}
    for p in people:
        root = same.get(p.label) or p.again or p.label
        name = names.get(p.label) or names.get(root, "")
        color = order.setdefault(name or root, COLORS[len(order) % len(COLORS)])
        out[p.label] = (name, color)
    return out


# ---------------------------------------------------------------- layout


@dataclass
class _Word:
    x: float
    y: float
    w: float
    start: float
    end: float
    unsure: bool


@dataclass
class _Page:
    w: float
    h: float
    start: float
    end: float
    words: list[_Word]
    ink: np.ndarray  # text coverage, 0..1
    pad: float
    row: float


@dataclass
class _Bubble:
    line: Line
    accent: np.ndarray
    pages: list[_Page]
    show: float
    hide: float
    path: np.ndarray | None = None  # bubble centre per track frame
    tip: np.ndarray | None = None  # where the tail points per track frame
    person: Person | None = None
    fixed: tuple[float, float] | None = None

    @property
    def size(self) -> tuple[float, float]:
        return max(p.w for p in self.pages), max(p.h for p in self.pages)


def _paginate(line: Line, name: str, theme: Theme, px: int, max_w: float) -> list[_Page]:
    marks = parse(line.text)
    f = font(theme.face, px)
    space, row, pad = f.getlength(" ") * 1.25, px * 1.34, px * 0.66
    tokens = [(w.upper() if theme.upper else w, unsure) for w, unsure in marks]
    lengths = [f.getlength(w) for w, _ in tokens]

    def wrap(ids: list[int], limit: float) -> list[list[int]]:
        rows, x = [[]], 0.0
        for i in ids:
            if rows[-1] and x + lengths[i] > limit:
                rows.append([])
                x = 0.0
            rows[-1].append(i)
            x += lengths[i] + space
        return rows

    # At most three rows to a page, breaking at punctuation when there is some near the end.
    limit, left, pages = max_w - 2 * pad, list(range(len(tokens))), []
    while left:
        rows = wrap(left, limit)
        count = sum(len(r) for r in rows[:3])
        if len(rows) > 3:
            stops = [k for k in range(count // 2, count) if tokens[left[k]][0][-1] in ".?!,"]
            count = stops[-1] + 1 if stops else min(count, len(left) - 2)  # never strand one word
        ids, left = left[:count], left[count:]
        rows = wrap(ids, limit)
        # Balance the rows: the narrowest box that keeps the same number of them.
        lo, hi = max(lengths[i] for i in ids), limit
        for _ in range(9):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if len(wrap(ids, mid)) <= len(rows) else (mid, hi)
        pages.append(wrap(ids, max(hi, max(lengths[i] for i in ids))))
    out = []
    small = font(theme.face, max(10, round(px * 0.62)))
    head = px * 0.86 if name else 0.0
    for rows in pages:
        widths = [sum(f.getlength(tokens[i][0]) for i in r) + space * (len(r) - 1) for r in rows]
        w = max([*widths, small.getlength(name) if name else 0]) + 2 * pad
        h = row * len(rows) + pad * 1.15 + head
        ink = Image.new("L", (math.ceil(w), math.ceil(h)))
        draw = ImageDraw.Draw(ink)
        if name:
            draw.text((w / 2, pad * 0.55 + head / 2), name, font=small, fill=255, anchor="mm")
        words = []
        for n, r in enumerate(rows):
            x = (w - widths[n]) / 2
            y = pad * 0.575 + head + row * (n + 0.5)
            for i in r:
                word, unsure = tokens[i]
                length = f.getlength(word)
                draw.text((x, y), word, font=f, fill=255, anchor="lm")
                if unsure:  # dotted underline: the reader was guessing here
                    step = max(3, px // 7)
                    for dot in range(int(x), int(x + length - step / 2), step):
                        draw.ellipse((dot, y + px * 0.52, dot + step * 0.45, y + px * 0.52 + step * 0.45), fill=255)
                _, a, b = line.words[i]
                words.append(_Word(x, y, length, a, b, unsure))
                x += length + space
        out.append(_Page(w, h, words[0].start, words[-1].end, words, np.asarray(ink, np.float32) / 255, pad, row))
    return out


def _head(p: Person, scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Steady head box (x0, y0, x1, y1 with room for hair), head-top point and chin point."""
    pts = p.points[:, OVAL] * scale
    box = smooth(np.concatenate([pts.min(1), pts.max(1)], 1), 5)
    height = box[:, 3] - box[:, 1]
    top = np.stack([(box[:, 0] + box[:, 2]) / 2, box[:, 1] - height * 0.32], 1)
    chin = np.stack([(box[:, 0] + box[:, 2]) / 2, box[:, 3] + height * 0.04], 1)
    box = box.copy()
    box[:, 1] = top[:, 1]
    return box, top, chin


def _overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lo, hi = np.maximum(a[:, :2], b[:, :2]), np.minimum(a[:, 2:], b[:, 2:])
    return np.prod(np.clip(hi - lo, 0, None), 1)


def _place(bubbles: list[_Bubble], people: list[Person], scale: float, size: tuple[int, int], px: int, clock) -> None:
    """Pick one spot per turn that covers no face and no other bubble, then follow the head."""
    W, H = size
    heads = {id(p): _head(p, scale) for p in people}
    placed: list[tuple[_Bubble, np.ndarray]] = []
    edge = px * 0.5
    for b in bubbles:
        p = b.person
        box, top, chin = heads[id(p)]
        w, h = b.size
        n = len(top)
        lo, hi = (int(np.clip(clock(t) - p.first, 0, n - 1)) for t in (b.show, b.hide))
        hi = max(hi, lo + 1)
        at = np.unique(np.linspace(lo, hi - 1, min(24, hi - lo)).astype(int))
        # Text is easier to read when it holds still, so ignore small head movement.
        anchor = top.copy()
        face = float(np.median(box[at, 3] - box[at, 1]))
        if np.ptp(top[lo:hi], 0).max() < face * 0.45:
            anchor[:] = np.median(top[lo:hi], 0)
        shift = anchor - top
        mid = (box[:, 1:2] + box[:, 3:4]) / 2
        half = (box[:, 2:3] - box[:, 0:1]) / 2
        gap = px * 0.95
        spots: list[tuple[float, np.ndarray, str]] = []
        for k, dx in enumerate((0, 0.28, -0.28, 0.5, -0.5)):
            for level in (0, 1, 2):
                c = anchor + [dx * w, -gap - h / 2 - level * h * 1.12]
                spots.append((k * 0.05 + level * 0.25, c, "top"))
        for sign in (1, -1):
            side = np.concatenate([top[:, :1] + sign * (half + gap + w / 2), mid], 1) + shift
            spots.append((0.5, side, "side"))
        spots.append((0.8, chin + shift + [0, gap + h / 2], "chin"))
        best = None
        for cost, c, kind in spots:
            fit = np.clip(c, [w / 2 + edge, h / 2 + edge], [W - w / 2 - edge, H - h / 2 - edge])
            rect = np.concatenate([fit - [w / 2, h / 2], fit + [w / 2, h / 2]], 1)[at]
            cost += 1.2 * float(np.linalg.norm(fit[at] - c[at], axis=1).mean()) / h
            for q in people:
                t = at + p.first - q.first
                ok = (t >= 0) & (t < len(q.points))
                if ok.any():
                    other = heads[id(q)][0][t[ok]].copy()
                    other[:, 1] += (other[:, 3] - other[:, 1]) * 0.18  # hair may be covered, eyes may not
                    area = np.prod(other[:, 2:] - other[:, :2], 1)
                    cost += 9.0 * float((_overlap(rect[ok], other) / area).mean())
            for o, r in placed:
                if o.show < b.hide and b.show < o.hide:
                    t = at + p.first - o.person.first
                    ok = (t >= 0) & (t < len(r))
                    if ok.any():
                        cost += 7.0 * float((_overlap(rect[ok], r[t[ok]]) / (w * h)).mean())
            if best is None or cost < best[0]:
                best = (cost, fit, kind)
        _, b.path, kind = best
        placed.append((b, np.concatenate([b.path - [w / 2, h / 2], b.path + [w / 2, h / 2]], 1)))
        if kind == "top":
            b.tip = top + [0, px * 0.12]
        elif kind == "chin":
            b.tip = chin
        else:
            sign = np.sign(b.path[:, :1] - top[:, :1])
            b.tip = np.concatenate([top[:, :1] + sign * half * 1.08, mid + (box[:, 3:4] - mid) * 0.35], 1)


# ---------------------------------------------------------------- drawing


def _ease(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return 1 - (1 - x) ** 3


def _pop(x: float) -> float:
    """Ease out with a small overshoot."""
    x = min(1.0, max(0.0, x)) - 1
    return 1 + 2.2 * x**3 + 1.2 * x**2


def _box(x: np.ndarray, y: np.ndarray, w: float, h: float, r: float) -> np.ndarray:
    w, h = float(w), float(h)
    r = min(float(r), w / 2, h / 2)
    qx, qy = np.abs(x) - w / 2 + r, np.abs(y) - h / 2 + r
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r


def _cone(x: np.ndarray, y: np.ndarray, a: np.ndarray, b: np.ndarray, ra: float, rb: float) -> np.ndarray:
    (ax, ay), (dx, dy) = map(float, a), map(float, b - a)  # plain floats keep the arrays float32
    x, y = x - ax, y - ay
    t = np.clip((x * dx + y * dy) / (dx * dx + dy * dy + 1e-6), 0, 1)
    return np.hypot(x - dx * t, y - dy * t) - (float(ra) + float(rb - ra) * t)


def _smin(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    m = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * m - k * m * (1 - m)


def _over(dst: np.ndarray, color: np.ndarray, alpha: np.ndarray) -> None:
    dst += (color - dst) * alpha[..., None]


def _tail(d, x, y, w, h, tip, px):
    """Grow a curved tail out of the box towards `tip` (relative to the box centre)."""
    if _box(np.array(tip[0]), np.array(tip[1]), w, h, px * 0.7) < px * 0.25:
        return d
    reach = min(1.0, px * 2.6 / max(1e-3, _box(np.array(tip[0]), np.array(tip[1]), w, h, px * 0.7)))
    root = np.array(
        [np.clip(tip[0] * 0.72, -w / 2 + px, w / 2 - px), np.clip(tip[1] * 0.72, -h / 2 + px * 0.7, h / 2 - px * 0.7)]
    )
    end = root + (tip - root) * (reach if reach < 1 else 1.0)
    bend = np.array([root[0] + (end[0] - root[0]) * 0.25, root[1] + (end[1] - root[1]) * 0.62])
    t = np.linspace(0, 1, 5)[:, None]
    curve = (1 - t) ** 2 * root + 2 * t * (1 - t) * bend + t**2 * end
    radii = np.linspace(px * 0.52, px * 0.04, 5)
    # Only the pixels near the tail can change.
    (x0, y0), (x1, y1) = curve.min(0) - px * 1.6, curve.max(0) + px * 1.6
    xs = slice(*np.searchsorted(x[0], [x0, x1]))
    ys = slice(*np.searchsorted(y[:, 0], [y0, y1]))
    x, y = x[ys, xs], y[ys, xs]
    if x.size:
        tail = np.minimum.reduce([_cone(x, y, curve[i], curve[i + 1], radii[i], radii[i + 1]) for i in range(4)])
        d[ys, xs] = _smin(d[ys, xs], tail, float(px * 0.35))
    return d


def _draw_bubble(img: np.ndarray, b: _Bubble, theme: Theme, px: int, t: float, k: float) -> None:
    H, W = img.shape[:2]
    if theme.bubble:
        i = int(np.clip(k, 0, len(b.path) - 1))
        j, f = min(i + 1, len(b.path) - 1), float(np.clip(k, 0, len(b.path) - 1)) - i
        c, tip = b.path[i] * (1 - f) + b.path[j] * f, b.tip[i] * (1 - f) + b.tip[j] * f
    else:
        c = np.array(b.fixed, float)
        tip = c
    n = max([0, *(i for i, p in enumerate(b.pages) if t >= p.start - 0.08)])
    page = b.pages[n]
    turn = _ease((t - page.start + 0.08) / 0.2) if n else 1.0
    prev = b.pages[max(0, n - 1)]
    w, h = prev.w + (page.w - prev.w) * turn, prev.h + (page.h - prev.h) * turn
    fade = min(_ease((t - b.show) / 0.14), _ease((b.hide - t) / 0.18))
    if fade <= 0:
        return
    grow = 0.72 + 0.28 * _pop((t - b.show) / 0.26)
    grow *= 0.94 + 0.06 * _ease((b.hide - t) / 0.18)
    c = tip + (c - tip) * (0.6 + 0.4 * _ease((t - b.show) / 0.2)) if theme.bubble else c
    w, h, size = w * grow, h * grow, px * grow

    m = px * (1.6 + theme.glow * 1.6)
    x0, y0 = int(max(0, min(c[0] - w / 2, tip[0]) - m)), int(max(0, min(c[1] - h / 2, tip[1]) - m))
    x1, y1 = int(min(W, max(c[0] + w / 2, tip[0]) + m)), int(min(H, max(c[1] + h / 2, tip[1]) + m))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    roi = img[y0:y1, x0:x1]
    out = roi.astype(np.float32)
    x = (np.arange(x0, x1, dtype=np.float32) + 0.5 - c[0])[None].repeat(y1 - y0, 0)
    y = (np.arange(y0, y1, dtype=np.float32) + 0.5 - c[1])[:, None].repeat(x1 - x0, 1)
    radius = theme.radius * size
    d = _box(x, y, w, h, radius)
    if theme.shadow:
        s = np.maximum(_box(x, y - size * 0.22, w, h, radius), 0)
        out *= 1 - (theme.shadow * fade * np.exp(-((s / (size * 0.8)) ** 2)))[..., None]
    if theme.bubble:
        d = _tail(d, x, y, w, h, tip - c, size)
    accent = b.accent
    if theme.glow:
        halo = theme.glow * fade * np.exp(-np.maximum(d, 0) / (size * 0.42))
        out += (255 - out) * (accent / 255) * halo[..., None]
    inside = np.clip(0.5 - d, 0, 1) * fade
    if theme.frost:
        soft = cv2.resize(roi, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        soft = cv2.GaussianBlur(soft, (0, 0), max(1.0, theme.frost * size / 4))
        soft = cv2.resize(soft, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        out += (soft - out) * inside[..., None]
    _over(out, _bgr(theme.fill), inside * theme.opacity)
    if theme.border:
        bw = max(1.0, theme.border_px * size)
        edge = np.clip(0.5 - np.abs(d + bw / 2) + bw / 2, 0, 1) * fade
        color = accent if theme.border == "accent" else _bgr(theme.border[:7])
        if len(theme.border) == 9:
            edge = edge * int(theme.border[7:], 16) / 255
        _over(out, color, edge)

    # Text, in page coordinates, then scaled into place with the bubble.
    ink = page.ink.copy()
    coat = np.zeros_like(ink)
    now = max([-1, *(i for i, q in enumerate(page.words) if t >= q.start)])
    for q in page.words:
        lit = theme.upcoming + (1 - theme.upcoming) * _ease((t - q.start + 0.04) / 0.12)
        ys, xs = (
            slice(max(0, int(q.y - page.row / 2)), int(q.y + page.row / 2) + 1),
            slice(max(0, int(q.x) - 1), int(q.x + q.w) + 2),
        )
        ink[ys, xs] *= lit * (0.85 if q.unsure else 1.0)
    M = np.array([[grow, 0, c[0] - page.w * grow / 2 - x0], [0, grow, c[1] - page.h * grow / 2 - y0]], np.float32)
    dims = (x1 - x0, y1 - y0)
    text = np.full((*ink.shape, 3), _bgr(theme.text), np.float32)
    if theme.pill and now >= 0 and t < page.words[now].end + 0.35:
        q, r = page.words[now], page.words[max(0, now - 1)]
        slide = _ease((t - q.start + 0.03) / 0.06) if r.y == q.y else 1.0
        left, right = r.x + (q.x - r.x) * slide, r.x + r.w + (q.x + q.w - r.x - r.w) * slide
        X = np.arange(ink.shape[1], dtype=np.float32)[None] - (left + right) / 2
        Y = np.arange(ink.shape[0], dtype=np.float32)[:, None] - q.y
        coat = np.clip(0.5 - _box(X, Y, right - left + px * 0.28, px * 1.2, px * 0.3), 0, 1)
        coat = np.broadcast_to(coat, ink.shape).astype(np.float32)
        coat = coat * _ease((t - q.start + 0.03) / 0.08) * _ease((q.end + 0.35 - t) / 0.15)
        text += (_bgr(theme.on_accent) - text) * coat[..., None]
        _over(out, accent, cv2.warpAffine(coat, M, dims, flags=cv2.INTER_LINEAR) * fade * turn)
    ink3 = cv2.warpAffine(ink, M, dims, flags=cv2.INTER_LINEAR) * fade * turn
    tone = cv2.warpAffine(text, M, dims, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out += (tone - out) * ink3[..., None]
    if 2 * sum(q.unsure for q in page.words) > len(page.words):  # mostly a guess: say so where nobody can miss it
        r = 0.46 * size
        at = c + np.array([w / 2 - r * 0.45, -h / 2 + r * 0.45]) - [x0, y0]
        disc = np.hypot(x + c[0] - x0 - at[0], y + c[1] - y0 - at[1])
        _over(out, _bgr(theme.fill), np.clip(r * 1.22 + 0.5 - disc, 0, 1) * fade)
        _over(out, accent, np.clip(r + 0.5 - disc, 0, 1) * fade)
        mark = Image.new("L", (x1 - x0, y1 - y0))
        glyph = font("Inter-Bold.ttf", max(6, round(r * 1.5)))
        ImageDraw.Draw(mark).text(tuple(at), "?", font=glyph, fill=255, anchor="mm")
        _over(out, _bgr("#06120B"), np.asarray(mark, np.float32) / 255 * fade)
    img[y0:y1, x0:x1] = np.clip(out, 0, 255).astype(np.uint8)


def _draw_lips(img: np.ndarray, pts: np.ndarray, color: np.ndarray, amount: float) -> None:
    """Neon outline on the real lip contour, a soft halo, and a light tint on the lips."""
    H, W = img.shape[:2]
    outer = contour(pts, "outer")
    width = float(np.ptp(outer[:, 0]))
    line = float(np.clip(width * 0.028, 1.7, 7))
    m = int(line * 7 + 4)
    x0, y0 = np.floor(outer.min(0) - m).astype(int).clip(0)
    x1, y1 = np.ceil(outer.max(0) + m).astype(int)
    x1, y1 = min(W, x1), min(H, y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return
    ss = 4 if width < 90 else 3 if width < 260 else 2
    size = ((x1 - x0) * ss, (y1 - y0) * ss)
    fix = lambda c: np.round((c - [x0, y0]) * ss * 16).astype(np.int32)  # noqa: E731
    rim, body = np.zeros(size[::-1], np.uint8), np.zeros(size[::-1], np.uint8)
    thick = max(1, round(line * ss))
    rings = [outer]
    cv2.fillPoly(body, [fix(outer)], 255, cv2.LINE_AA, 4)
    if width > 26:
        inner = contour(pts, "inner")
        cv2.fillPoly(body, [fix(inner)], 0, cv2.LINE_AA, 4)
        rings.append(inner)
    for n, ring in enumerate(rings):
        cv2.polylines(
            rim,
            [fix(ring)],
            True,
            255 if n == 0 else 190,
            thick if n == 0 else max(1, round(thick * 0.6)),
            cv2.LINE_AA,
            4,
        )
    dims = (x1 - x0, y1 - y0)
    rim, body = (cv2.resize(v, dims, interpolation=cv2.INTER_AREA).astype(np.float32) / 255 for v in (rim, body))
    halo = np.clip(
        cv2.GaussianBlur(rim, (0, 0), line * 2.2) * 1.5 + cv2.GaussianBlur(rim, (0, 0), line * 0.9) * 0.6, 0, 1
    )
    out = img[y0:y1, x0:x1].astype(np.float32)
    _over(out, color, body * 0.15 * amount)
    out += (255 - out) * (color / 255) * (halo * 0.62 * amount)[..., None]
    _over(out, color * 0.82 + 255 * 0.18, rim * 0.96 * amount)
    img[y0:y1, x0:x1] = np.clip(out, 0, 255).astype(np.uint8)


def _badge(text: str, px: int) -> np.ndarray:
    f = font("Inter-SemiBold.ttf", px)
    w, h = math.ceil(f.getlength(text) + px * 1.3), round(px * 2)
    img = Image.new("L", (w, h))
    ImageDraw.Draw(img).text((w / 2, h / 2), text, font=f, fill=255, anchor="mm")
    return np.asarray(img, np.float32) / 255


def output_size(info: Info, height: int = 0) -> tuple[tuple[int, int], float]:
    """At least 720p so text is crisp on small sources, at most 1080p unless asked."""
    short = min(info.width, info.height)
    want = height or min(1080, max(720, short))
    scale = want / short
    size = tuple(max(2, round(v * scale / 2) * 2) for v in (info.width, info.height))
    return size, size[0] / info.width


class Scene:
    """Everything needed to paint any moment of the finished video."""

    def __init__(
        self, info: Info, people: list[Person], fps: float, offset: float, lines: list[Line], *,
        theme: str = "clean", names: dict[str, str] | None = None, lips: str = "speaking",
        label: bool = True, height: int = 0,
        cuts: list[int] | None = None,
    ):  # fmt: skip
        if theme not in THEMES:
            raise ValueError(f"Unknown theme {theme!r}. Pick one of: {', '.join(THEMES)}.")
        self.info, self.people, self.fps, self.offset, self.lips = info, people, fps, offset, lips
        self.theme = THEMES[theme]
        self.size, self.scale = output_size(info, height)
        W, H = self.size
        self.px = max(16, round(min(W, H) * 0.046))
        self.who = speakers(people, names)
        self.points = {p.label: smooth(p.points, 0.6) * self.scale for p in people}
        by_label = {p.label: p for p in people}
        self.lines = sorted((ln for ln in lines if parse(ln.text) and ln.who in by_label), key=lambda ln: ln.start)
        max_w = min(W * (0.8 if H > W else 0.44), self.px * 15)
        self.bubbles = []
        for ln in self.lines:
            name, color = self.who[ln.who]
            pages = _paginate(ln, name, self.theme, self.px, max_w if self.theme.bubble else W * 0.8)
            read = len(ln.words) / 4.0  # nobody reads faster than ~4 words a second
            p = by_label[ln.who]
            # Stay up if the face is lost, but never outlive the shot.
            later = [c for c in cuts or [] if c > p.first]
            stop = offset + (min(later) if later else max(p.last + 1, self._clock(ln.end + 0.55))) / fps
            hide = min(max(ln.end + 0.55, ln.start + read), stop + 0.05)
            self.bubbles.append(_Bubble(ln, _bgr(color), pages, ln.start - 0.12, hide, person=p))
        for n, a in enumerate(self.bubbles):  # one bubble per person at a time
            for b in self.bubbles[n + 1 :]:
                if self.who[a.line.who][1] == self.who[b.line.who][1] and b.show < a.hide:
                    a.hide = max(a.show + 0.3, b.show)
                    break
        if self.theme.bubble:
            _place(self.bubbles, people, self.scale, self.size, self.px, self._clock)
        else:
            for n, b in enumerate(self.bubbles):
                level = sum(o.hide > b.show + 0.1 for o in self.bubbles[max(0, n - 3) : n])
                b.fixed = (W / 2, H * 0.9 - b.size[1] / 2 - level * (b.size[1] + self.px * 0.4))
        self.badge = _badge(LABEL, max(11, round(self.px * 0.46))) if label else None

    def _clock(self, t: float) -> float:
        return (t - self.offset) * self.fps

    def _speaking(self, who: str, t: float) -> float:
        on = [
            min(_ease((t - ln.start + 0.12) / 0.14), _ease((ln.end + 0.2 - t) / 0.2))
            for ln in self.lines
            if ln.who == who
        ]
        return max([0.0, *on])

    def paint(self, img: np.ndarray, t: float) -> np.ndarray:
        """Draw on a BGR frame of `self.size` in place."""
        i = self._clock(t)
        if self.lips != "off":
            for p in self.people:
                k = i - p.first
                if not -0.5 <= k <= len(p.points) - 0.5:
                    continue
                amount = max(self._speaking(p.label, t), 0.45 if self.lips == "all" else 0.0)
                if amount > 0.02:
                    pts = self.points[p.label]
                    k = float(np.clip(k, 0, len(pts) - 1))
                    a = int(k)
                    b = min(a + 1, len(pts) - 1)
                    _draw_lips(img, pts[a] + (pts[b] - pts[a]) * (k - a), _bgr(self.who[p.label][1]), amount)
        for b in self.bubbles:
            if b.show < t < b.hide:
                _draw_bubble(img, b, self.theme, self.px, t, i - b.person.first)
        if self.badge is not None:
            h, w = self.badge.shape
            m = round(self.px * 0.5)
            roi = img[-h - m : -m, m : m + w].astype(np.float32)
            X, Y = np.arange(w)[None] - w / 2 + 0.5, np.arange(h)[:, None] - h / 2 + 0.5
            _over(roi, np.zeros(3, np.float32), np.clip(0.5 - _box(X, Y, w, h, h / 2), 0, 1) * 0.42)
            _over(roi, np.full(3, 255, np.float32), self.badge * 0.86)
            img[-h - m : -m, m : m + w] = roi.astype(np.uint8)
        return img

    def still(self, at: float) -> np.ndarray:
        bgr = next(frames(self.info.path, self.info.fps, self.size, at, 1.0), None)
        if bgr is None:
            raise ValueError("No frame at that time.")
        return self.paint(bgr.copy(), at)

    def video(
        self, out: str | Path, start: float, duration: float, progress: Callable[[float], None] = lambda _: None
    ) -> Path:
        gif = str(out).lower().endswith(".gif")
        fps = min(self.info.fps, 15 if gif else 60)
        total = max(1, int(duration * fps))
        size = self.size
        if gif:
            f = min(1.0, 640 / max(size))
            size = (round(size[0] * f / 2) * 2, round(size[1] * f / 2) * 2)
        sound = self.info.path if self.info.audio and not gif else None
        with Writer(out, size, fps, sound, start, duration) as w:

            def finish(job: tuple[int, np.ndarray]) -> np.ndarray:
                img = self.paint(job[1].copy(), start + job[0] / fps)
                return img if size == self.size else cv2.resize(img, size, interpolation=cv2.INTER_AREA)

            source = enumerate(frames(self.info.path, fps, self.size, start, duration))
            workers = min(8, os.cpu_count() or 2)
            done = 0
            with ThreadPoolExecutor(workers) as pool:
                while batch := list(islice(source, workers * 2)):
                    for img in pool.map(finish, batch):
                        w.write(img)
                    done += len(batch)
                    progress(min(1.0, done / total))
        return Path(out)


def _stamp(t: float, sep: str) -> str:
    ms = max(0, round(t * 1000))
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02}{sep}{ms % 1000:03}"


def subtitles(lines: list[Line], names: dict[str, str], kind: str) -> str:
    """The transcript as srt, vtt, json or txt. `names` is what to call each letter, "" for nobody in particular."""
    lines = sorted((ln for ln in lines if ln.text.strip()), key=lambda ln: ln.start)
    if kind == "json":
        rows = [
            {"speaker": names.get(ln.who) or ln.who, "start": ln.start, "end": ln.end, "text": plain(ln.text),
             "words": [{"word": w, "start": a, "end": b, "uncertain": u} for (w, a, b), (_, u) in zip(ln.words, parse(ln.text), strict=True)]}
            for ln in lines
        ]  # fmt: skip
        return json.dumps(rows, indent=1, ensure_ascii=False)
    if kind == "txt":
        return "\n".join(f"{names.get(ln.who) or ln.who}: {ln.text}" for ln in lines) + "\n"
    sep = "," if kind == "srt" else "."
    out = [] if kind == "srt" else ["WEBVTT", ""]
    for n, ln in enumerate(lines, 1):
        name = names.get(ln.who)
        said = f"{name}: {ln.text}" if name else ln.text
        out += [str(n), f"{_stamp(ln.start, sep)} --> {_stamp(ln.end, sep)}", said, ""]
    return "\n".join(out)
