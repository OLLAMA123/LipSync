"""Does this sentence fit this mouth? A check that needs no neural network.

Text becomes phonemes (CMUdict), phonemes become target mouth shapes, and dynamic time
warping lines those targets up with the measured lips. It cannot tell "bat" from "mat"
(nobody can, they look identical) but it can tell "bat" from "zoo".
"""

from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

from .lips import Mouth, smooth

# phoneme -> (open, width, round, shut) targets on a 0..1 scale, plus relative duration
_SHAPES = {
    "P": (0, .5, .1, 1), "B": (0, .5, .1, 1), "M": (0, .5, .1, 1),
    "F": (.12, .5, .1, .5), "V": (.12, .5, .1, .5),
    "W": (.15, .1, 1, 0), "R": (.3, .3, .6, 0), "UW": (.2, .1, 1, 0), "UH": (.35, .3, .7, 0),
    "OW": (.45, .2, .9, 0), "AO": (.65, .3, .6, 0), "OY": (.5, .3, .7, 0), "AW": (.75, .45, .4, 0),
    "AA": (.95, .5, .1, 0), "AE": (.85, .7, 0, 0), "AH": (.6, .5, .1, 0), "AY": (.85, .6, 0, 0),
    "EH": (.65, .7, 0, 0), "EY": (.5, .8, 0, 0), "ER": (.35, .35, .5, 0),
    "IY": (.3, .95, 0, 0), "IH": (.4, .75, 0, 0), "Y": (.25, .75, .1, 0),
    "SH": (.25, .3, .7, 0), "CH": (.25, .3, .7, 0), "JH": (.25, .3, .7, 0), "ZH": (.25, .3, .7, 0),
    "S": (.15, .7, 0, 0), "Z": (.15, .7, 0, 0), "T": (.2, .6, 0, 0), "D": (.2, .6, 0, 0),
    "N": (.2, .6, 0, 0), "L": (.35, .6, 0, 0), "TH": (.3, .6, 0, 0), "DH": (.3, .6, 0, 0),
    "K": (.35, .55, .1, 0), "G": (.35, .55, .1, 0), "NG": (.35, .55, .1, 0), "HH": (.45, .55, .1, 0),
}  # fmt: skip
VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}

# Sounds a camera cannot separate
LOOKALIKE = {
    **dict.fromkeys(["P", "B", "M"], "p"), **dict.fromkeys(["F", "V"], "f"),
    **dict.fromkeys(["T", "D", "N", "L", "S", "Z", "TH", "DH"], "t"), **dict.fromkeys(["SH", "CH", "JH", "ZH"], "S"),
    **dict.fromkeys(["K", "G", "NG", "HH", "Y"], "k"), "W": "w", "R": "w",
    **dict.fromkeys(["UW", "UH", "OW"], "u"), **dict.fromkeys(["AO", "OY", "AW"], "o"),
    **dict.fromkeys(["AA", "AH", "AE", "AY"], "a"), **dict.fromkeys(["EH", "EY", "IH", "IY"], "i"), "ER": "r",
}  # fmt: skip


@lru_cache(1)
def _dict() -> dict[str, list[list[str]]]:
    import cmudict

    return cmudict.dict()


_RULES = [
    ("tch", "CH"), ("igh", "AY"), ("sh", "SH"), ("ch", "CH"), ("th", "TH"), ("ph", "F"), ("ck", "K"),
    ("ng", "NG"), ("wh", "W"), ("qu", "K W"), ("oo", "UW"), ("ee", "IY"), ("ea", "IY"), ("ou", "AW"),
    ("ow", "OW"), ("ai", "EY"), ("ay", "EY"), ("oa", "OW"), ("oi", "OY"), ("oy", "OY"), ("er", "ER"),
    ("a", "AE"), ("b", "B"), ("c", "K"), ("d", "D"), ("e", "EH"), ("f", "F"), ("g", "G"), ("h", "HH"),
    ("i", "IH"), ("j", "JH"), ("k", "K"), ("l", "L"), ("m", "M"), ("n", "N"), ("o", "OW"), ("p", "P"),
    ("r", "R"), ("s", "S"), ("t", "T"), ("u", "AH"), ("v", "V"), ("w", "W"), ("x", "K S"), ("y", "IY"),
    ("z", "Z"),
]  # fmt: skip


@lru_cache(4096)
def phonemes(word: str) -> tuple[str, ...]:
    word = re.sub(r"[^a-z']", "", word.lower())
    hit = _dict().get(word) or _dict().get(word.replace("'", ""))
    if hit:
        return tuple(re.sub(r"\d", "", p) for p in hit[0])
    out: list[str] = []
    i = 0
    word = word.replace("'", "")
    while i < len(word):
        for k, v in _RULES:
            if word.startswith(k, i):
                out += v.split()
                i += len(k)
                break
        else:
            i += 1
    return tuple(out)


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"[\w'’-]+", text.replace("’", "'")) if re.search(r"\w", w)]


def syllable_count(word: str) -> int:
    return max(1, sum(p in VOWELS for p in phonemes(word)))


def _targets(text: str) -> np.ndarray:
    seq = [p for w in words(text) for p in phonemes(w) if p in _SHAPES]
    return np.array([_SHAPES[p] for p in seq], np.float32).reshape(-1, 4)


def _observed(m: Mouth) -> np.ndarray:
    def norm(x: np.ndarray) -> np.ndarray:
        lo, hi = np.percentile(x, [5, 95])
        return np.clip((x - lo) / (hi - lo + 1e-6), 0, 1)

    shut = np.clip(1 - m.open / 0.012, 0, 1)
    return np.stack([norm(smooth(m.open, 0.5)), norm(smooth(m.width, 0.5)), norm(m.round), shut], 1)


def score(m: Mouth, text: str) -> float:
    """0..100, higher is a better match. Only comparable within the same turn."""
    want, seen = _targets(text), _observed(m)
    n, t = len(want), len(seen)
    if n == 0 or t == 0:
        return 0.0
    if n > t:  # more sounds than frames: not physically sayable
        return 0.0
    weight = np.array([1.0, 0.8, 0.8, 1.2], np.float32)
    cost = (np.abs(want[:, None] - seen[None]) * weight).sum(-1)
    # Pay for a sound that lasts far longer or shorter than its share of the turn.
    share = t / n
    best = np.full((n + 1, t + 1), np.inf)
    best[0, : max(2, int(t * 0.2))] = 0
    back = np.concatenate([np.zeros((n, 1)), np.cumsum(cost, 1)], 1)
    for i in range(1, n + 1):
        for j in range(i, t + 1):
            lo = max(i - 1, j - int(share * 4) - 1)
            k = np.arange(lo, j)
            stay = back[i - 1, j] - back[i - 1, k]
            drift = 0.12 * np.abs(np.log((j - k) / share)) * share
            best[i, j] = np.min(best[i - 1, k] + stay + drift)
    tail = best[n, max(n, int(t * 0.8)) :]
    raw = float(tail.min()) / t
    return round(float(100 * np.exp(-raw * 1.1)), 1) if np.isfinite(raw) else 0.0


def word_times(m: Mouth, fps: float, t0: float, text: str) -> list[tuple[str, float, float]]:
    """Spread words over a turn by syllables, paced by how much the mouth actually moved."""
    tokens = text.split()
    if not tokens:
        return []
    from .lips import activity

    act = activity(m, fps)
    path = np.concatenate([[0], np.cumsum(act + act.mean() * 0.35 + 1e-6)])
    path /= path[-1]
    load = np.array([max(1, sum(syllable_count(w) for w in words(tok))) if words(tok) else 0.3 for tok in tokens])
    marks = np.concatenate([[0], np.cumsum(load) / load.sum()])
    at = np.interp(marks, path, np.arange(len(path))) / fps + t0
    return [(tok, round(float(a), 3), round(float(b), 3)) for tok, a, b in zip(tokens, at[:-1], at[1:], strict=True)]


_SHORT = set("am an as at be by do go he hi if in is it me my no of oh ok on or so to up us we".split())


def lookalikes(word: str, limit: int = 6) -> list[str]:
    """Common words that look the same on the lips."""
    key = tuple(LOOKALIKE.get(p, p) for p in phonemes(word))
    return [w for w in _by_shape().get(key, []) if w != word.lower()][:limit]


@lru_cache(1)
def _by_shape() -> dict[tuple[str, ...], list[str]]:
    from importlib.resources import files

    # The reader's own vocabulary doubles as a list of common English words.
    units = (files("lipreading_mcp") / "assets" / "unigram5000_units.txt").read_text("utf-8").splitlines()
    vocab = [u.split()[0][1:].lower() for u in units if u.startswith("\u2581") and len(u.split()[0]) > 2]
    table: dict[tuple[str, ...], list[str]] = {}
    for w in vocab:
        if w in _dict() and (len(w) > 2 or w in _SHORT):
            table.setdefault(tuple(LOOKALIKE.get(p, p) for p in phonemes(w)), []).append(w)
    return table
