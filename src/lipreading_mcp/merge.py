"""Merge many imperfect readings into one, and say exactly where they disagreed.

ROVER-style: line hypotheses up word by word, let them vote, keep the vote share. The share
is what a language model needs: it can leave the 95% words alone and spend its judgement on
the 40% ones.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass


@dataclass
class Reading:
    text: str
    weight: float
    source: str = ""


Slot = dict[str, float]


def _lookalike_cost(a: str, b: str) -> float:
    """Substituting a word that looks the same on the lips is cheap, so it aligns to it."""
    if a == b:
        return 0.0
    from .fit import LOOKALIKE, phonemes

    x, y = ([LOOKALIKE.get(p, p) for p in phonemes(w)] for w in (a, b))
    if not x or not y:
        return 1.0
    row = list(range(len(y) + 1))
    for i, p in enumerate(x, 1):
        prev, row[0] = row[0], i
        for j, q in enumerate(y, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (p != q))
    return 0.3 + 0.7 * row[-1] / max(len(x), len(y))


def _align(slots: list[Slot], words: list[str]) -> list[tuple[int | None, int | None]]:
    n, m = len(slots), len(words)
    gap = 0.75
    cost = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = i * gap
    for j in range(1, m + 1):
        cost[0][j] = j * gap
    sub = [[min(_lookalike_cost(w, words[j]) for w in s if w) if any(s) else 1.0 for j in range(m)] for s in slots]
    for i in range(1, n + 1):
        skip = gap * (0.3 if "" in slots[i - 1] else 1)
        for j in range(1, m + 1):
            cost[i][j] = min(cost[i - 1][j - 1] + sub[i - 1][j - 1], cost[i - 1][j] + skip, cost[i][j - 1] + gap)
    pairs: list[tuple[int | None, int | None]] = []
    i, j = n, m
    while i or j:
        skip = gap * (0.3 if i and "" in slots[i - 1] else 1)
        if i and j and abs(cost[i][j] - cost[i - 1][j - 1] - sub[i - 1][j - 1]) < 1e-9:
            i, j = i - 1, j - 1
            pairs.append((i, j))
        elif i and abs(cost[i][j] - cost[i - 1][j] - (skip if j else gap)) < 1e-9:
            i -= 1
            pairs.append((i, None))
        else:
            j -= 1
            pairs.append((None, j))
    return pairs[::-1]


def vote(readings: list[Reading]) -> list[Slot]:
    """Word slots, each mapping word -> share of the vote. "" means "no word here"."""
    readings = sorted((r for r in readings if r.text.strip()), key=lambda r: -r.weight)
    if not readings:
        return []
    slots: list[Slot] = []
    seen = 0.0
    for r in readings:
        words = r.text.lower().split()
        out: list[Slot] = []
        for i, j in _align(slots, words) if slots else [(None, j) for j in range(len(words))]:
            if i is None:
                slot: Slot = defaultdict(float)
                if seen:
                    slot[""] = seen
            else:
                slot = slots[i]
            slot[words[j] if j is not None else ""] += r.weight
            out.append(slot)
        slots, seen = out, seen + r.weight
    return [{w: v / seen for w, v in sorted(s.items(), key=lambda kv: -kv[1])} for s in slots]


def consensus(slots: list[Slot]) -> str:
    return " ".join(w for w in (max(s, key=s.get) for s in slots) if w)


def explain(text: str, slots: list[Slot], floor: float = 0.08) -> list[list]:
    """For each word of the chosen text: [word, agreement, [alternatives]]."""
    words = text.lower().split()
    out = [[w, 0.0, []] for w in words]
    for i, j in _align(slots, words) if slots else []:
        if i is None or j is None:
            continue
        slot = slots[i]
        out[j][1] = round(slot.get(words[j], 0.0), 2)
        out[j][2] = [w or "-" for w, v in slot.items() if w != words[j] and v >= floor][:4]
    return out


def compact(votes: list[list], sure: float = 0.8) -> str:
    """`i {think|thing 55%} you're right`: only the doubtful words cost tokens."""
    parts = []
    for word, share, others in votes:
        if share >= sure or not others:
            parts.append(word)
        else:
            parts.append("{" + "|".join([word, *others]) + f" {share:.0%}" + "}")
    return " ".join(parts)
