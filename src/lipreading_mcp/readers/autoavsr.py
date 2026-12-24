"""The built-in lip readers: public Auto-AVSR checkpoints, several views each, one vote.

The network is optional. Without it the server still tracks lips, builds strips, scores
guesses by mouth shape and renders. With it, blind accuracy goes up a lot.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import math
import os
import re
import threading
import urllib.request
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from ..faces import LIPS_INNER, LIPS_OUTER, Person
from ..media import Info, MediaError, cache_dir, frames
from ..merge import Reading, tally, vote

if TYPE_CHECKING:
    from torch import Tensor

FPS = 25  # what the networks were trained on
# Say in the merge. On film dialogue the first network alone beats an equal blend of the two;
# at half weight the second one still helps with the words the first is unsure of.
WEIGHT = {"a": 1.0, "b": 0.5}
_HF = "https://huggingface.co/Amanvir/"
_DRIVE = "https://drive.usercontent.google.com/download?export=download&confirm=t&id="

# Every extra word piece costs probability, so without this "now" beats almost any true sentence. On 36 turns of
# film the right line came first 31% of the time without it and 61% with it; padding a line still lowers its score.
LENGTH_BONUS = 4.0

CHECKPOINTS = {
    # name: (label, {file: url}, md5 prefix published by the authors)
    "a": (
        "Auto-AVSR 19.1% WER",
        {"model.json": f"{_HF}LRS3_V_WER19.1/resolve/main/model.json",
         "model.pth": f"{_HF}LRS3_V_WER19.1/resolve/main/model.pth"},
        None,
    ),
    "b": ("Auto-AVSR 20.3% WER", {"model.pth": f"{_DRIVE}1r1kx7l9sWnDOCnaFHIGvOtzuhFyFA88_"}, "49f77"),
    "lm": (
        "subword language model",
        {"model.json": f"{_HF}lm_en_subword/resolve/main/model.json",
         "model.pth": f"{_HF}lm_en_subword/resolve/main/model.pth"},
        None,
    ),
}  # fmt: skip

# Where eyes, nose base and mouth sit in the 256 px face the networks were trained on.
_REFERENCE = np.array([[102.0739, 94.2723], [156.3613, 93.5782], [129.0037, 135.9034], [129.3134, 157.823]], np.float32)
_EYE_R = [33, 160, 158, 133, 153, 144]
_EYE_L = [362, 385, 387, 263, 373, 380]
_NOSE = [98, 97, 2, 326, 327]


def installed() -> bool:
    return all(importlib.util.find_spec(m) for m in ("torch", "sentencepiece"))


def folder(name: str) -> Path:
    return cache_dir() / "readers" / name


def ready(name: str) -> bool:
    return all((folder(name) / f).is_file() for f in CHECKPOINTS[name][1])


def enabled() -> list[str]:
    """Readers to run. LIPREADING_READERS=a,b adds the second one; =off disables them."""
    want = os.environ.get("LIPREADING_READERS", "").lower()
    if want in ("off", "none", "0"):
        return []
    if want:
        return [n for n in re.split(r"[,\s]+", want) if n in ("a", "b")]
    return ["a", "b"] if ready("b") else ["a"]


def fetch(name: str, progress: Callable[[str], None] = lambda _: None) -> None:
    """Download a checkpoint, resuming if interrupted."""
    label, urls, md5 = CHECKPOINTS[name]
    folder(name).mkdir(parents=True, exist_ok=True)
    for file, url in urls.items():
        path = folder(name) / file
        if path.is_file():
            continue
        tmp = path.with_suffix(".part")
        have = tmp.stat().st_size if tmp.is_file() else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(request, timeout=60) as r:
                if "text/html" in r.headers.get("Content-Type", ""):
                    raise MediaError(f"{label}: the host returned a web page instead of the weights. Try again later.")
                resumed = r.status == 206
                total = int(r.headers.get("Content-Length") or 0) + (have if resumed else 0)
                got = have if resumed else 0
                with open(tmp, "ab" if resumed else "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                        got += len(chunk)
                        if total:
                            progress(f"downloading {label} {got / total:.0%} of {total / 1e6:,.0f} MB")
                if total and got < total:
                    raise OSError("connection closed early")
        except OSError as e:
            raise MediaError(f"Could not download {label}: {e}. Run `lipreading-mcp setup` to retry.") from e
        if md5 and file.endswith(".pth"):
            h = hashlib.md5(usedforsecurity=False)
            with open(tmp, "rb") as f:
                while chunk := f.read(1 << 22):
                    h.update(chunk)
            if not h.hexdigest().startswith(md5):
                tmp.unlink()
                raise MediaError(f"{label}: checksum mismatch, refusing to load it.")
        os.replace(tmp, path)


def mouth_crops(info: Info, p: Person, fps: float, offset: float, start: float, end: float) -> dict[str, np.ndarray]:
    """Grey 88x88 mouth video at 25 fps, aligned the way the networks were trained.

    Three views: as is, mirrored, and 12% wider. A word that changes between views is a
    word the network was guessing.
    """
    a = max(0, round((start - offset) * fps) - p.first)
    b = min(len(p.points), round((end - offset) * fps) - p.first)
    if b - a < 2:
        raise ValueError("Turn is too short to read.")
    pts = p.points
    key = np.stack(
        [
            pts[:, _EYE_R].mean(1),
            pts[:, _EYE_L].mean(1),
            pts[:, _NOSE].mean(1),
            pts[:, LIPS_OUTER + LIPS_INNER].mean(1),
        ],
        1,
    )
    mats = {}
    for i in range(a, b):
        r = min(6, i, len(key) - 1 - i)
        k = key[i - r : i + r + 1].mean(0)
        k = k + key[i].mean(0) - k.mean(0)
        m = cv2.estimateAffinePartial2D(k.astype(np.float32), _REFERENCE, method=cv2.LMEDS)[0]
        if m is None:
            m = mats[i - 1] if i - 1 in mats else np.array([[1, 0, 0], [0, 1, 0]], float)
        mats[i] = m
        mats[(i, "mouth")] = m[:, :2] @ k[3] + m[:, 2]
    out: dict[str, list[np.ndarray]] = {"plain": [], "wide": []}
    t0 = offset + (p.first + a) / fps
    for i, bgr in enumerate(frames(info.path, fps, (info.width, info.height), t0, (b - a + 0.5) / fps), a):
        if i >= b:
            break
        grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        m, c = mats[i], mats[(i, "mouth")]
        for view, zoom in (("plain", 1.0), ("wide", 1 / 1.12)):
            v = m * zoom
            v[:, 2] += 44 - np.round(c * zoom) if zoom == 1 else 44 - c * zoom
            out[view].append(cv2.warpAffine(grey, v, (88, 88), flags=cv2.INTER_LINEAR))
    n = len(out["plain"])
    pick = np.clip(np.round(np.arange(int(n / fps * FPS)) * fps / FPS).astype(int), 0, n - 1)
    plain, wide = np.stack(out["plain"])[pick], np.stack(out["wide"])[pick]
    return {"plain": plain, "mirror": plain[:, :, ::-1], "wide": wide}


class Vocabulary:
    def __init__(self) -> None:
        import sentencepiece

        assets = files("lipreading_mcp") / "assets"
        self.sp = sentencepiece.SentencePieceProcessor(model_file=str(assets / "unigram5000.model"))
        units = (assets / "unigram5000_units.txt").read_text("utf-8").splitlines()
        self.tokens = ["<blank>", *(u.split()[0] for u in units), "<eos>"]
        self.index = {t: i for i, t in enumerate(self.tokens)}

    def encode(self, word: str) -> list[int]:
        clean = re.sub(r"[^A-Z0-9' ]", "", word.upper().replace("’", "'").replace("-", " "))
        return [self.index.get(p, 1) for p in self.sp.encode(clean, out_type=str)]

    def decode(self, ids: list[int]) -> str:
        text = "".join(self.tokens[i] for i in ids).replace("\u2581", " ").lower()
        # Networks disagree on "a1" and "a one". Write small numbers as words so they vote together.
        return " ".join(_LONE_DIGIT.sub(lambda m: f" {_DIGITS[int(m[0])]} ", text).split())


_DIGITS = "zero one two three four five six seven eight nine".split()
_LONE_DIGIT = re.compile(r"(?<!\d)\d(?!\d)")
_DIGIT_WORD = re.compile(rf"\b({'|'.join(_DIGITS)})\b", re.I)


def _spellings(text: str) -> list[str]:
    """The training text used both "k seven" and "K7", so a guess is scored as its best spelling."""
    digits = _DIGIT_WORD.sub(lambda m: str(_DIGITS.index(m[0].lower())), text)
    return list(dict.fromkeys([text, digits, re.sub(r"\b([A-Za-z]) (?=\d\b)", r"\1", digits)]))


@dataclass
class Evidence:
    """Everything the networks saw for one turn, kept so later guesses score instantly."""

    enc: Tensor  # (views, T, D)
    logp: Tensor  # (views, T, V)


class Readers:
    def __init__(self, progress: Callable[[str], None] = lambda _: None):
        import torch

        from .net import load_lm, load_vsr

        self.torch = torch
        self.device = (
            "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        )  # fmt: skip
        self.vocab = Vocabulary()
        self.models = {}
        for name in enabled():
            fetch(name, progress)
            progress("loading the lip-reading networks")
            conf = _config(folder(name) / "model.json")
            legacy = conf.get("transformer_encoder_attn_layer_type") == "rel_mha" and not conf.get("rel_pos_type")
            legacy = legacy or conf.get("transformer_encoder_attn_layer_type") == "legacy_rel_mha"
            self.models[name] = load_vsr(_weights(folder(name) / "model.pth"), legacy).to(self.device)
        fetch("lm", progress)
        conf = _config(folder("lm") / "model.json")
        self.lm = load_lm(
            _weights(folder("lm") / "model.pth"), conf.get("head", 8), conf.get("pos_enc", "sinusoidal") != "none"
        ).to(self.device)
        self.cache: OrderedDict[str, dict[str, Evidence]] = OrderedDict()

    def look(self, key: str, crops: Callable[[], dict[str, np.ndarray]]) -> dict[str, Evidence]:
        if key not in self.cache:
            torch = self.torch
            batch = np.stack(list(crops().values())).astype(np.float32)
            x = torch.from_numpy((batch / 255 - 0.421) / 0.165)[:, None].to(self.device)
            with torch.inference_mode():
                self.cache[key] = {n: Evidence(*m.encode(x)) for n, m in self.models.items()}
            while len(self.cache) > 64:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    def read(self, key: str, crops: Callable[[], dict[str, np.ndarray]]) -> tuple[str, list[str], list[list]]:
        """Returns (best text, other full readings, per-word votes)."""
        from .decode import beam_search

        readings: list[Reading] = []
        evidence = self.look(key, crops)
        for name, e in evidence.items():
            for view in range(len(e.enc)):
                beam = 40 if view == 0 else 16
                hyps = beam_search(self.models[name], self.lm, e.enc[view : view + 1], e.logp[view], beam, nbest=5)
                if not hyps:
                    continue
                top = hyps[0].score
                share = [math.exp(max(-30.0, h.score - top)) for h in hyps]
                scale = WEIGHT[name] * (1.0 if view == 0 else 0.7) / sum(share)
                readings += [
                    Reading(self.vocab.decode(h.ids), s * scale, f"{name}{view}")
                    for h, s in zip(hyps, share, strict=True)
                ]
        if not any(r.text for r in readings):
            return "", [], []
        # Each network's plain view first, then the mirrored and wider ones.
        sources = sorted({r.source for r in readings}, key=lambda s: (s[1:], s[0]))
        votes = tally(vote(readings))
        best = " ".join(w for w, *_ in votes)
        # Whole readings from each network and view: a judge learns more from two different
        # sentences than from a blend of them.
        firsts = [max((r for r in readings if r.source == s), key=lambda r: r.weight) for s in dict.fromkeys(sources)]
        others = dict.fromkeys(r.text for r in firsts if r.text and r.text != best)
        return best, list(others)[:3], votes

    def score(self, key: str, crops: Callable[[], dict[str, np.ndarray]], texts: list[str]) -> list[float]:
        """How well each sentence explains the video: log-probability over networks and views, corrected for length."""
        from .decode import score_texts

        spelled = [_spellings(t) for t in texts]
        ids = [self.encode(s) for group in spelled for s in group]
        rows, weights = [], []
        for n, e in self.look(key, crops).items():
            for v in range(len(e.enc)):
                rows.append(score_texts(self.models[n], self.lm, e.enc[v : v + 1], e.logp[v], ids))
                weights.append(WEIGHT[n])
        flat = iter((np.average(rows, 0, weights) + [LENGTH_BONUS * len(i) for i in ids]).tolist())
        return [max(next(flat) for _ in group) for group in spelled]

    def encode(self, text: str) -> list[int]:
        return [i for w in text.split() for i in self.vocab.encode(w)]

    def word_times(
        self, key: str, crops: Callable[[], dict[str, np.ndarray]], text: str, start: float
    ) -> list[tuple[str, float, float]] | None:
        """When each word of `text` was mouthed, from CTC alignment."""
        from .decode import align

        tokens = text.split()
        pieces = [self.vocab.encode(w) for w in tokens]
        e = next(iter(self.look(key, crops).values()))
        spans = align(e.logp[0], [i for p in pieces for i in p])
        if not spans:
            return None
        out, at = [], 0
        for w, p in zip(tokens, pieces, strict=True):
            if p:
                a, b = spans[at][0], spans[at + len(p) - 1][1] + 1
                at += len(p)
            else:  # punctuation-only token
                a = b = out[-1][2] if out else 0
            out.append((w, a, b))
        # CTC spikes are short; let each word run until the next one starts.
        done = []
        for n, (w, a, b) in enumerate(out):
            nxt = out[n + 1][1] if n + 1 < len(out) else b + 4
            done.append((w, round(start + a / FPS, 3), round(start + max(b, min(nxt, b + 12)) / FPS, 3)))
        return done


def _weights(path: Path) -> dict:
    import torch

    # Mapped, not copied: the system can drop these pages when memory is short instead of killing the server.
    try:
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError:  # saved in torch's old format, which cannot be mapped
        state = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("state_dict", "model_state_dict", "model"):
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
    return state


def _config(path: Path) -> dict:
    if not path.is_file():
        return {}
    conf = json.loads(path.read_text())
    return conf if isinstance(conf, dict) else next((c for c in reversed(conf) if isinstance(c, dict)), {})


_lock = threading.Lock()
_shared: Readers | None = None


def wanted() -> bool:
    return installed() and bool(enabled())


def warm_up() -> None:
    """Start loading downloaded networks now, so that they are ready when the first turn is."""

    def load() -> None:
        with contextlib.suppress(Exception):  # whoever needs them next gets the real error
            shared(download=False)

    if _shared is None and wanted():
        threading.Thread(target=load, daemon=True).start()


def shared(progress: Callable[[str], None] = lambda _: None, download: bool = True) -> Readers | None:
    """One loaded copy per process, or None when readers are off, missing or not downloaded."""
    global _shared
    if not wanted():
        return None
    with _lock:
        if _shared is None:
            if not download and not all(ready(n) for n in [*enabled(), "lm"]):
                return None
            _shared = Readers(progress)
    return _shared
