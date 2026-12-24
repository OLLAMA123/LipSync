"""Turn landmarks into evidence: who is talking, when, and what shapes the mouth makes."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .faces import LIPS_INNER, LIPS_OUTER, Person

# MediaPipe blendshape indices
_JAW_OPEN, _FUNNEL, _PUCKER = 25, 32, 38
_PRESS, _ROLL_LOWER = (36, 37), 40
_SMILE, _STRETCH = (44, 45), (46, 47)

LEGEND = (
    "M=lips shut (p b m) F=lip under teeth (f v) O=rounded (oo oh w r) A=open (ah a eh) "
    "E=spread (ee s t) .=small neutral _=still"
)


def smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    """Zero-phase Gaussian along time. No lag, so shapes stay on their frame."""
    if sigma <= 0 or len(x) < 3:
        return x
    r = max(1, int(sigma * 3))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.concatenate([np.repeat(x[:1], r, 0), x, np.repeat(x[-1:], r, 0)])
    flat = pad.reshape(len(pad), -1)
    out = np.stack([np.convolve(flat[:, c], k, "valid") for c in range(flat.shape[1])], 1)
    return out.reshape(x.shape).astype(x.dtype)


@dataclass
class Mouth:
    """Per-frame mouth measurements, normalised by face size so distance doesn't matter."""

    open: np.ndarray  # inner lip gap / face height
    width: np.ndarray  # corner to corner / face height
    round: np.ndarray  # 0..1 pucker/funnel
    tuck: np.ndarray  # 0..1 lower lip rolled in
    press: np.ndarray  # 0..1 lips pressed

    def matrix(self) -> np.ndarray:
        return np.stack([self.open * 8, self.width * 4, self.round, self.tuck, self.press], 1)


def measure(p: Person) -> Mouth:
    pts, s = p.points, p.shapes
    height = smooth(np.linalg.norm(pts[:, 10] - pts[:, 152], axis=1), 4) + 1e-6
    gap = np.mean([np.linalg.norm(pts[:, a] - pts[:, b], axis=1) for a, b in ((13, 14), (82, 87), (312, 317))], 0)
    width = np.linalg.norm(pts[:, 61] - pts[:, 291], axis=1)
    return Mouth(
        open=gap / height,
        width=width / height,
        round=np.maximum(s[:, _PUCKER], s[:, _FUNNEL]),
        tuck=s[:, _ROLL_LOWER],
        press=s[:, list(_PRESS)].max(1),
    )


@dataclass
class Turn:
    """One stretch of speech by one person."""

    id: str
    who: str
    start: float
    end: float
    mouth_px: int
    yaw: int
    syllables: int
    readable: str = "good"
    draft: str = ""
    options: list[str] = field(default_factory=list)
    votes: list[list] = field(default_factory=list)  # [word, agreement, [alternatives]]
    text: str = ""

    def dict(self) -> dict:
        return asdict(self)


def activity(m: Mouth, fps: float) -> np.ndarray:
    """How much the mouth is articulating, independent of a held smile or an open jaw."""
    x = smooth(m.matrix(), 0.6)
    speed = np.abs(np.gradient(x, axis=0)) @ np.array([1.0, 0.8, 0.5, 0.3, 0.3]) * fps
    return smooth(speed, fps * 0.12)


def find_turns(people: list[Person], fps: float, offset: float, max_len: float = 12.0) -> list[Turn]:
    turns: list[Turn] = []
    for p in people:
        m = measure(p)
        act = activity(m, fps)
        # Speech peaks at 3 or more on this scale and dips to about 1 between words. Listening,
        # smiling and head turns stay under 0.9. Jitter grows as the mouth shrinks, so the bar rises.
        floor = 0.75 + 5.0 / max(p.mouth_width, 12)
        on = act > floor
        spans = _spans(on)
        spans = _bridge(spans, int(fps * 0.45))
        spans = [(a, b) for a, b in spans if b - a >= fps * 0.25 and act[a:b].max() > 2 * floor]
        pad = int(fps * 0.16)
        spans = _bridge([(max(0, a - pad), min(len(act), b + pad)) for a, b in spans], 0)
        for a, b in spans:
            for c, d in _split(act, a, b, int(max_len * fps)):
                opens = syllables(m.open[c:d], fps)
                if not opens and d - c < fps:  # a twitch of closed lips; the networks would invent a phrase for it
                    continue
                turns.append(
                    Turn(
                        id="",
                        who=p.label,
                        start=round(offset + (p.first + c) / fps, 2),
                        end=round(offset + (p.first + d) / fps, 2),
                        mouth_px=round(p.mouth_width),
                        yaw=round(p.yaw),
                        syllables=opens,
                        readable=_readable(p),
                    )
                )
    turns.sort(key=lambda t: (t.start, t.who))
    for n, t in enumerate(turns, 1):
        t.id = f"{t.who}{n}"
    return turns


def _readable(p: Person) -> str:
    if p.mouth_width < 18:
        return "poor: mouth under 18px"
    if abs(p.yaw) > 45:
        return "poor: turned away"
    if p.mouth_width < 30 or abs(p.yaw) > 30:
        return "fair"
    return "good"


def _spans(on: np.ndarray) -> list[tuple[int, int]]:
    edge = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))
    return list(zip(edge[::2].tolist(), edge[1::2].tolist(), strict=True))


def _bridge(spans: list[tuple[int, int]], gap: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for a, b in spans:
        if out and a - out[-1][1] <= gap:
            out[-1] = (out[-1][0], max(b, out[-1][1]))
        else:
            out.append((a, b))
    return out


def _split(act: np.ndarray, a: int, b: int, longest: int) -> list[tuple[int, int]]:
    """Cut long speech at its quietest moment, away from the edges."""
    if b - a <= longest:
        return [(a, b)]
    lo, hi = a + (b - a) // 4, b - (b - a) // 4
    mid = lo + int(np.argmin(act[lo:hi]))
    return _split(act, a, mid, longest) + _split(act, mid, b, longest)


def syllables(gap: np.ndarray, fps: float) -> int:
    """Rough syllable count: how many times the mouth opens."""
    x = smooth(gap, fps * 0.03)
    if len(x) < 3:
        return 0
    rise = max(0.006, 0.12 * float(np.ptp(x)))
    count, low, high, up = 0, x[0], x[0], False
    for v in x:
        if up:
            high = max(high, v)
            if v < high - rise:
                count, up, low = count + 1, False, v
        else:
            low = min(low, v)
            if v > low + rise:
                up, high = True, v
    return count + up


def classify(m: Mouth) -> list[str]:
    """One mouth-shape code per frame. See LEGEND."""
    rest_width = float(np.median(m.width))
    top = max(float(np.percentile(m.open, 95)), 0.02)
    codes = []
    for o, w, r, t, pr in zip(m.open, m.width, m.round, m.tuck, m.press, strict=True):
        if o < 0.006:
            codes.append("F" if t > 0.45 and pr < 0.2 else "M")
        elif r > 0.45 and w < rest_width * 0.98 or w < rest_width * 0.86:
            codes.append("O")
        elif o > top * 0.55:
            codes.append("A")
        elif w > rest_width * 1.06:
            codes.append("E")
        else:
            codes.append(".")
    return codes


def timeline(m: Mouth, a: int, b: int, t0: float, fps: float) -> str:
    """Compact shape track such as `0.32M 0.40A 0.56O`, one entry per change."""
    cut = Mouth(*(getattr(m, k)[a:b] for k in ("open", "width", "round", "tuck", "press")))
    codes, act = classify(cut), activity(cut, fps)
    codes = [c if x > 0.25 or c in "FO" else "_" if c in ".M" else c for c, x in zip(codes, act, strict=True)]
    runs: list[list] = []
    for i, c in enumerate(codes):
        if runs and runs[-1][0] == c:
            runs[-1][2] = i
        else:
            runs.append([c, i, i])
    # A one-frame closure is real speech. A one-frame anything else is jitter.
    runs = [r for r in runs if r[0] == "M" or r[2] > r[1]]
    merged: list[list] = []
    for r in runs:
        if merged and merged[-1][0] == r[0]:
            merged[-1][2] = r[2]
        else:
            merged.append(r)
    return " ".join(f"{t0 + s / fps:.2f}{c}" for c, s, _ in merged)


def contour(points: np.ndarray, which: str = "outer", steps: int = 4) -> np.ndarray:
    """Closed Catmull-Rom curve through the 20 lip points."""
    p = points[LIPS_OUTER if which == "outer" else LIPS_INNER].astype(np.float32)
    a, b, c, d = np.roll(p, 1, 0), p, np.roll(p, -1, 0), np.roll(p, -2, 0)
    t = (np.arange(steps) / steps)[None, :, None]
    a, b, c, d = (v[:, None, :] for v in (a, b, c, d))
    curve = 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3)
    return curve.reshape(-1, 2)
