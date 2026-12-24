"""Lip strips: the picture a vision model reads, packed to cost as few tokens as possible.

Vision models bill by patch (28x28 px on Claude, 32x32 on GPT). A 1080p frame is about
2,700 tokens. The mouth in it is all that matters, and fits in 12. Cells are therefore
exact multiples of 28 px, sheets never exceed the size at which clients start resizing,
and frames where the lips barely moved are skipped.
"""

from __future__ import annotations

import io
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .faces import LIPS_INNER, LIPS_OUTER, Person
from .lips import Mouth, smooth
from .media import Info, frames

PATCH = 28
CELLS = {"low": (112, 84), "normal": (112, 84), "high": (168, 140)}
RATE = {"low": 7.0, "normal": 12.5, "high": 25.0}
SHEET_W, SHEET_H = 1120, 1064  # 1,520 tokens; below every current client's resize limit
FONTS = Path(__file__).parent / "assets" / "fonts"


def image_tokens(w: int, h: int) -> int:
    return math.ceil(w / PATCH) * math.ceil(h / PATCH)


@lru_cache(64)
def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / name), size)


def pick_frames(m: Mouth, fps: float, rate: float) -> np.ndarray:
    """Spend frames where the lips move. Closures and peaks always make the cut."""
    n = len(m.open)
    want = max(2, min(n, round(n / fps * rate)))
    if want >= n:
        return np.arange(n)
    x = m.matrix()
    step = np.linalg.norm(np.diff(x, axis=0, prepend=x[:1]), axis=1)
    path = np.cumsum(step + step.mean() * 0.8 + 1e-6)  # the constant keeps still parts sampled
    picks = set(np.searchsorted(path, np.linspace(path[0], path[-1], want)).clip(0, n - 1).tolist())
    o = m.open
    for i in range(1, n - 1):
        if o[i] < 0.006 and o[i] <= o[i - 1] and o[i] < o[i + 1]:  # lips meet: p, b, m
            picks.add(i)
    return np.array(sorted(picks))


def _crop_matrices(p: Person, cell: tuple[int, int], zoom: float) -> np.ndarray:
    """Level, steady, constant-scale mouth crops: nose base to chin."""
    w, h = cell
    lips = p.points[:, LIPS_OUTER + LIPS_INNER].mean(1)
    chin = p.points[:, 152]
    center = smooth(lips * 0.8 + chin * 0.2, 1.2)
    axis = smooth(p.points[:, 454] - p.points[:, 234], 4)
    angle = np.arctan2(axis[:, 1], axis[:, 0])
    size = smooth(np.linalg.norm(p.points[:, 10] - chin, axis=1)[:, None], 6)[:, 0]
    scale = h / (size * 0.42) * zoom
    cos, sin = np.cos(-angle) * scale, np.sin(-angle) * scale
    m = np.zeros((len(center), 2, 3), np.float32)
    m[:, 0, 0], m[:, 0, 1], m[:, 1, 0], m[:, 1, 1] = cos, -sin, sin, cos
    m[:, 0, 2] = w / 2 - (cos * center[:, 0] - sin * center[:, 1])
    m[:, 1, 2] = h / 2 - (sin * center[:, 0] + cos * center[:, 1])
    return m


def lip_sheet(
    info: Info,
    p: Person,
    m: Mouth,
    fps: float,
    offset: float,
    start: float,
    end: float,
    detail: str = "normal",
    zoom: float = 1.0,
) -> tuple[bytes, int, int, float]:
    """JPEG contact sheet for a time range. Returns (jpeg, frames shown, tokens, end time covered)."""
    cw, ch = CELLS[detail]
    a = max(0, round((start - offset) * fps) - p.first)
    b = min(len(p.points), round((end - offset) * fps) - p.first)
    if b - a < 1:
        raise ValueError("That person is not on screen in that range.")
    part = Mouth(*(getattr(m, k)[a:b] for k in ("open", "width", "round", "tuck", "press")))
    idx = pick_frames(part, fps, RATE[detail]) + a
    cols, rows = SHEET_W // cw, SHEET_H // ch
    idx = idx[: cols * rows]
    covered = offset + (p.first + int(idx[-1]) + 1) / fps
    mats = _crop_matrices(p, (cw, ch), zoom)

    want = set(idx.tolist())
    cells: dict[int, np.ndarray] = {}
    first = int(idx[0])
    t0 = offset + (p.first + first) / fps
    length = (int(idx[-1]) - first + 1) / fps
    for i, bgr in enumerate(frames(info.path, fps, (info.width, info.height), t0, length + 0.5 / fps), first):
        if i in want:
            interp = cv2.INTER_AREA if mats[i, 0, 0] < 0.5 else cv2.INTER_CUBIC
            cells[i] = cv2.warpAffine(bgr, mats[i], (cw, ch), flags=interp, borderMode=cv2.BORDER_REPLICATE)
        if i >= idx[-1]:
            break
    idx = np.array([i for i in idx if i in cells])

    # One contrast curve for the whole turn. It lifts dark shots without inventing detail.
    lo, hi = np.percentile(np.stack([cells[i] for i in idx])[:, ::4, ::4], [1, 99])
    gain = 235 / max(hi - lo, 60)

    # Empty cells are billed too, so pick the row length that leaves the fewest.
    cols = min(
        range(min(cols, len(idx)), max(1, min(cols, len(idx)) // 2) - 1, -1), key=lambda c: math.ceil(len(idx) / c) * c
    )
    rows = math.ceil(len(idx) / cols)
    sheet = np.zeros((rows * ch, cols * cw, 3), np.uint8)
    for k, i in enumerate(idx):
        x, y = k % cols * cw, k // cols * ch
        cell = np.clip((cells[i].astype(np.float32) - lo) * gain + 10, 0, 255).astype(np.uint8)
        sheet[y : y + ch - 1, x : x + cw - 1] = cell[:-1, :-1]
    img = Image.fromarray(sheet[..., ::-1])
    draw = ImageDraw.Draw(img)
    f = font("Inter-Bold.ttf", 12 if ch < 100 else 15)
    for k, i in enumerate(idx):
        x, y = k % cols * cw, k // cols * ch
        label = f"{offset + (p.first + int(i)) / fps:.2f}"
        draw.text((x + 3, y + 1), label, font=f, fill=(255, 240, 90), stroke_width=2, stroke_fill=(0, 0, 0))
        if m.open[i] < 0.006:  # measured lip contact
            draw.rectangle((x + 2, y + ch - 5, x + cw - 4, y + ch - 3), fill=(0, 229, 255))
    return _jpeg(img, 88), len(idx), image_tokens(*img.size), covered


def cast(
    info: Info, people: list[Person], fps: float, offset: float, cuts: list[int], busy: set[str]
) -> tuple[bytes, int]:
    """Who is who: one labelled frame per shot, small when there are many shots."""
    moments = []
    for a, b in zip(cuts, [*cuts[1:], 10**9], strict=True):
        here = [p for p in people if a <= p.first < b]
        if not here:
            continue
        # The moment with the most speakers, then the most people, on screen.
        marks = [(p.first + p.last) // 2 for p in here] + [p.first + 2 for p in here]
        seen = lambda i, ps=here: {p.label for p in ps if p.first <= i <= p.last}  # noqa: E731
        todo = {p.label for p in here} & busy
        while True:
            best = max(marks, key=lambda i: (len(seen(i) & todo), len(seen(i))))
            moments.append(best)
            if not todo or not seen(best) & todo:
                break
            todo -= seen(best)
            if not todo:
                break
    if len(moments) <= 1:
        return scene(info, people, fps, offset, offset + (moments[0] if moments else 0) / fps)
    moments = moments[:12]
    wide = 364 if info.width >= info.height else 196
    cols = min(len(moments), SHEET_W // wide)
    tall = math.ceil(wide * info.height / info.width / PATCH) * PATCH
    sheet = Image.new("RGB", (cols * wide, math.ceil(len(moments) / cols) * tall))
    for n, i in enumerate(moments):
        jpeg, _ = scene(info, people, fps, offset, offset + i / fps, wide if info.width >= info.height else tall)
        sheet.paste(Image.open(io.BytesIO(jpeg)), (n % cols * wide, n // cols * tall))
    return _jpeg(sheet, 82), image_tokens(*sheet.size)


def scene(
    info: Info, people: list[Person], fps: float, offset: float, at: float, longest: int = 784
) -> tuple[bytes, int]:
    """One small frame with everyone's letter on it."""
    scale = min(1.0, longest / max(info.width, info.height))
    size = (max(2, round(info.width * scale)), max(2, round(info.height * scale)))
    bgr = next(frames(info.path, fps, size, at, 1.0), None)
    if bgr is None:
        raise ValueError("No frame at that time.")
    img = Image.fromarray(bgr[..., ::-1])
    draw = ImageDraw.Draw(img)
    f = font("Inter-Bold.ttf", 22)
    i = round((at - offset) * fps)
    for p in people:
        if p.first <= i <= p.last:
            pts = p.points[i - p.first] * [size[0] / info.width, size[1] / info.height]
            x0, y0, x1, y1 = *pts.min(0), *pts.max(0)
            draw.rectangle((x0, y0, x1, y1), outline=(61, 255, 136), width=2)
            draw.text(
                (x0 + 4, max(0, y0 - 26)), p.label, font=f, fill=(61, 255, 136), stroke_width=3, stroke_fill="black"
            )
    return _jpeg(img, 80), image_tokens(*size)


def _jpeg(img: Image.Image, quality: int) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality, subsampling=0)
    return buf.getvalue()
