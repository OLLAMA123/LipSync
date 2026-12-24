"""The panel of lip readers: up to four public networks, three views each, one vote.

The networks are optional. Without them the server still tracks lips, builds strips, scores
guesses by mouth shape and renders. With them, blind accuracy goes up a lot.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import threading
import urllib.request
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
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

    from .decode import Expected
    from .net import LanguageModel

FPS = 25  # what the networks were trained on
BOOST = 5.0  # head start for a name or word the user expects; at 8 they turned up where nobody had said them
_HF = "https://huggingface.co/Amanvir/"
_DRIVE = "https://drive.usercontent.google.com/download?export=download&confirm=t&id="


@dataclass(frozen=True)
class Checkpoint:
    label: str
    files: dict[str, str]  # file: url
    megabytes: int
    md5: str = ""  # of the weights, or how it starts
    vocabulary: int = 5000
    say: float = 1.0  # its weight in the vote
    # Every extra word piece costs probability, so without a bonus "now" beats almost any true sentence. On 36 turns
    # of film the right line came first 31% of the time without it and 61% with it; padding still lowers the score.
    bonus: float = 4.0


# In the order they are added. The error rates are the authors', on TED talks. The first two were built and trained in
# different ways, so they make different mistakes: together they got 93 of 203 words of our film right, against 85 for
# the two Auto-AVSR networks. The second two bring no more words on average there (91), so they mostly break ties and
# give the model more sentences to choose from.
NETWORKS = {
    "a": Checkpoint(
        "Auto-AVSR (19.1% word error)",
        {"model.json": f"{_HF}LRS3_V_WER19.1/resolve/main/model.json",
         "model.pth": f"{_HF}LRS3_V_WER19.1/resolve/main/model.pth"},
        1002,
    ),
    "c": Checkpoint(
        "BRAVEn (20.9% word error)", {"model.pth": f"{_DRIVE}1bU-bFxEiXNXNoOLKaAz6_9j7XuE7f_6r"}, 1975,
        "52b4e07d9a13da91441eda0024b08977", vocabulary=1000, bonus=3.0,
    ),
    "b": Checkpoint(
        "Auto-AVSR (20.3% word error)", {"model.pth": f"{_DRIVE}1r1kx7l9sWnDOCnaFHIGvOtzuhFyFA88_"}, 1002, "49f77",
        say=0.25,
    ),
    "d": Checkpoint(
        "RAVEn (24.4% word error)", {"model.pth": f"{_DRIVE}1tNZn_BvAVdoIIv6G14_9PvpQtsp6XSOt"}, 1975,
        "87d5ae65f6586be40db5c868136e98de", vocabulary=1000, say=0.25, bonus=3.0,
    ),
}  # fmt: skip
LANGUAGE_MODELS = {
    5000: Checkpoint(
        "language model",
        {"model.json": f"{_HF}lm_en_subword/resolve/main/model.json",
         "model.pth": f"{_HF}lm_en_subword/resolve/main/model.pth"},
        215,
    ),
    1000: Checkpoint(
        "language model for the RAVEn pair", {"model.pth": f"{_DRIVE}1mTeynSf6Sryh_mnVabpw-UwTRrh-mDc1"}, 205,
        "f6c1632d94e77a8db7aca6d43ba1bc86", vocabulary=1000,
    ),
}  # fmt: skip
CHECKPOINTS = NETWORKS | {"lm": LANGUAGE_MODELS[5000], "lm1000": LANGUAGE_MODELS[1000]}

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
    return all((folder(name) / f).is_file() for f in CHECKPOINTS[name].files)


def _lm(name: str) -> str:
    return "lm1000" if NETWORKS[name].vocabulary == 1000 else "lm"


def parts(names: list[str]) -> list[str]:
    """The networks and the language models they need."""
    return [*dict.fromkeys(_lm(n) for n in names), *names]


def megabytes(count: int) -> int:
    """What is still to be downloaded for the first `count` networks."""
    return sum(CHECKPOINTS[n].megabytes for n in parts(first(count)) if not ready(n))


def first(count: int) -> list[str]:
    return list(NETWORKS)[: max(0, count)]


def fixed() -> list[str] | None:
    """LIPREADING_READERS: a number, names such as a,c, or off. None when it is not set."""
    want = os.environ.get("LIPREADING_READERS", "").strip().lower()
    if not want:
        return None
    if want.isdigit():
        return first(int(want))
    return [n for n in re.split(r"[,\s]+", want) if n in NETWORKS]


def enabled() -> list[str]:
    """The networks to use when nobody chose: everything downloaded, or the first one."""
    want = fixed()
    return want if want is not None else [n for n in NETWORKS if n == "a" or all(map(ready, parts([n])))]


def fetch(name: str, progress: Callable[[str], None] = lambda _: None) -> None:
    """Download a checkpoint, resuming if interrupted."""
    label, urls, md5 = (c := CHECKPOINTS[name]).label, c.files, c.md5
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
                    full = b"Quota exceeded" in r.read(4096)
                    why = "has reached its download limit for today" if full else "returned a web page, not the weights"
                    raise MediaError(f"{label}: the host {why}. Try again later.")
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
            if getattr(e, "code", None) != 416:  # 416: all of it is here already, only the check was missed
                raise MediaError(f"Could not download {label}: {e}. Ask again, or run `lipreading-mcp setup`.") from e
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
    """Word pieces: 5000 for Auto-AVSR, 1000 for RAVEn."""

    def __init__(self, size: int = 5000) -> None:
        assets = files("lipreading_mcp") / "assets"
        if size == 1000:
            units = (assets / "unigram1000.txt").read_text("utf-8").splitlines()
            # RAVEn publishes the pieces but not their scores. Scores from how often each piece occurs in the
            # authors' own tokenised test list split 95% of unseen sentences exactly as they do.
            counts = [max(0.5, float(u.split()[1])) for u in units]
            self.cost = {u.split()[0]: -math.log(c / sum(counts)) for u, c in zip(units, counts, strict=True)}
            self.split = self._cheapest
        else:
            import sentencepiece

            units = (assets / "unigram5000_units.txt").read_text("utf-8").splitlines()
            sp = sentencepiece.SentencePieceProcessor(model_file=str(assets / "unigram5000.model"))
            self.split = lambda text: sp.encode(text, out_type=str)
        self.tokens = ["<blank>", *(u.split()[0] for u in units), "<eos>"]
        self.index = {t: i for i, t in enumerate(self.tokens)}
        self.starts = [i for i, t in enumerate(self.tokens) if t.startswith("\u2581") or t == "<eos>"]

    def _cheapest(self, text: str) -> list[str]:
        out = []
        for word in text.split():
            word = "\u2581" + word
            best: list[tuple[float, list[str]]] = [(0.0, [])]
            for end in range(1, len(word) + 1):
                ways = [
                    (best[a][0] + self.cost.get(word[a:end], 1e3), [*best[a][1], word[a:end]])
                    for a in range(max(0, end - 16), end)
                ]
                best.append(min(ways, key=lambda w: w[0]))
            out += best[-1][1]
        return out

    def encode(self, word: str) -> list[int]:
        clean = re.sub(r"[^A-Z0-9' ]", "", word.upper().replace("’", "'").replace("-", " "))
        return [self.index.get(p, 1) for p in self.split(clean)]

    def decode(self, ids: list[int]) -> str:
        return spell_numbers("".join(self.tokens[i] for i in ids).replace("\u2581", " ").lower())


_SMALL = """zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen
seventeen eighteen nineteen""".split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_NUMBERS = _SMALL + [f"{t} {_SMALL[n]}" if n else t for t in _TENS for n in range(10)]
_NUMERAL = re.compile(r"(?<!\d)\d{1,2}(?!\d|st\b|nd\b|rd\b|th\b|s\b)")
_NUMBER_WORD = re.compile(rf"\b({'|'.join(sorted(_NUMBERS, key=len, reverse=True))})\b", re.I)


def spell_numbers(text: str) -> str:
    """Networks disagree on "a1" and "a one", or "10" and "ten". Words for all of them, so that they vote together."""
    return " ".join(_NUMERAL.sub(lambda m: f" {_NUMBERS[int(m[0])]} ", text).split())


def _spellings(text: str) -> list[str]:
    """The training text used both "k seven" and "K7", so a guess is scored as its best spelling."""
    digits = _NUMBER_WORD.sub(lambda m: str(_NUMBERS.index(m[0].lower())), text)
    return list(dict.fromkeys([text, digits, re.sub(r"\b([A-Za-z]) (?=\d\b)", r"\1", digits)]))


@dataclass
class Evidence:
    """What one network saw in one turn, kept so later guesses score instantly."""

    enc: Tensor  # (views, T, D)
    logp: Tensor  # (views, T, V)


class Network:
    """One network with the vocabulary and language model it was made for."""

    def __init__(self, name: str):
        import torch

        from .net import load_vsr

        conf = _config(folder(name) / "model.json")
        legacy = conf.get("transformer_encoder_attn_layer_type") == "rel_mha" and not conf.get("rel_pos_type")
        legacy = legacy or conf.get("transformer_encoder_attn_layer_type") == "legacy_rel_mha"
        self.name, self.about = name, NETWORKS[name]
        self.device = _device(self.about.megabytes)
        self.model = load_vsr(_weights(folder(name) / "model.pth"), legacy).to(self.device)
        self.vocab, self.lm = _vocabulary(self.about.vocabulary), _language_model(_lm(name), self.device)
        self.torch = torch

    def watch(self, crops: dict[str, np.ndarray]) -> Evidence:
        batch = np.stack(list(crops.values())).astype(np.float32)
        x = self.torch.from_numpy((batch / 255 - 0.421) / 0.165)[:, None].to(self.device)
        with self.torch.inference_mode():
            return Evidence(*self.model.encode(x))

    def encode(self, text: str) -> list[int]:
        return [i for w in text.split() for i in self.vocab.encode(w)]

    def likely(self, expect: Sequence[str]) -> Expected | None:
        from .decode import Expected

        return Expected([self.encode(w) for w in expect], BOOST, self.vocab.starts) if expect else None

    def read(self, e: Evidence, expect: Sequence[str] = ()) -> list[Reading]:
        from .decode import beam_search

        likely, out = self.likely(expect), []
        for view in range(len(e.enc)):
            beam = 40 if view == 0 else 16
            enc, logp = e.enc[view : view + 1], e.logp[view]
            hyps = beam_search(self.model, self.lm, enc, logp, beam, nbest=5, expected=likely)
            if not hyps:
                continue
            share = [math.exp(max(-30.0, h.score - hyps[0].score)) for h in hyps]
            scale = self.about.say * (1.0 if view == 0 else 0.7) / sum(share)
            out += [
                Reading(self.vocab.decode(h.ids), s * scale, f"{self.name}{view}")
                for h, s in zip(hyps, share, strict=True)
            ]
        return out

    def score(self, e: Evidence, texts: list[str], expect: Sequence[str] = ()) -> np.ndarray:
        """Log-probability of each text, averaged over the views and corrected for length."""
        from .decode import score_texts

        likely, eos = self.likely(expect), len(self.vocab.tokens) - 1
        ids = [self.encode(t) for t in texts]
        rows = [score_texts(self.model, self.lm, e.enc[v : v + 1], e.logp[v], ids) for v in range(len(e.enc))]
        return np.mean(rows, 0) + [self.about.bonus * len(i) + (likely.total(i, eos) if likely else 0) for i in ids]


Crops = Callable[[], dict[str, np.ndarray]]
_seen: OrderedDict[tuple[str, str], Evidence] = OrderedDict()
_heard: OrderedDict[tuple, list[Reading]] = OrderedDict()  # adding a network later runs only that one


class Panel:
    """The networks chosen for one job, voting together."""

    def __init__(self, networks: list[Network], note: str = ""):
        self.networks, self.note = networks, note

    def look(self, net: Network, key: str, crops: Crops) -> Evidence:
        at = (net.name, key)
        if at not in _seen:
            _seen[at] = net.watch(crops())
            while len(_seen) > 160:
                _seen.popitem(last=False)
        _seen.move_to_end(at)
        return _seen[at]

    def read(
        self, turns: list[tuple[str, Crops]], expect: list[str] | None = None,
        on: Callable[[int, int], None] = lambda n, i: None,
    ) -> list[tuple]:  # fmt: skip
        """(best text, other full readings, per-word votes) for every turn.

        One network reads everything before the next one starts, so on a CPU only one has to stay in memory.
        """
        keep = [cache(crops) for _, crops in turns]
        readings: list[list[Reading]] = [[] for _ in turns]
        for n, net in enumerate(self.networks):
            for i, (key, _) in enumerate(turns):
                on(n, i)
                at = (net.name, key, *(expect or ()))
                if at not in _heard:
                    _heard[at] = net.read(self.look(net, key, keep[i]), expect or ())
                readings[i] += _heard[at]
        while len(_heard) > 640:
            _heard.popitem(last=False)
        return [ballot(r) for r in readings]

    def score(self, key: str, crops: Crops, texts: list[str], expect: Sequence[str] = ()) -> list[float]:
        """How well each sentence explains the video, over all networks and views."""
        spelled = [_spellings(t) for t in texts]
        flat = [s for group in spelled for s in group]
        rows = [net.score(self.look(net, key, crops), flat, expect) for net in self.networks]
        total = iter(np.average(rows, 0, [n.about.say for n in self.networks]).tolist())
        return [max(next(total) for _ in group) for group in spelled]

    def word_times(self, key: str, crops: Crops, text: str, start: float) -> list[tuple[str, float, float]] | None:
        """When each word of `text` was mouthed, from CTC alignment."""
        from .decode import align

        net = self.networks[0]
        tokens = text.split()
        pieces = [net.vocab.encode(w) for w in tokens]
        spans = align(self.look(net, key, crops).logp[0], [i for p in pieces for i in p])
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


def ballot(readings: list[Reading]) -> tuple[str, list[str], list[list]]:
    if not any(r.text for r in readings):
        return "", [], []
    votes = tally(vote(readings))
    best = " ".join(w for w, *_ in votes)
    # Whole readings, each network's plain view first, then the mirrored and wider ones: a judge learns more from
    # two different sentences than from a blend of them.
    sources = sorted(dict.fromkeys(r.source for r in readings), key=lambda s: s[1:])
    firsts = [max((r for r in readings if r.source == s), key=lambda r: r.weight) for s in sources]
    others = dict.fromkeys(r.text for r in firsts if r.text and r.text != best)
    return best, list(others)[:3], votes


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


def _device(megabytes: int) -> str:
    import torch

    if torch.cuda.is_available():
        free = torch.cuda.mem_get_info()[0] / 1e6
        return "cuda" if free > 2 * megabytes + 500 else "cpu"  # a full card is slower than no card
    return "mps" if torch.backends.mps.is_available() else "cpu"


@cache
def _vocabulary(size: int) -> Vocabulary:
    return Vocabulary(size)


@cache
def _language_model(name: str, device: str) -> LanguageModel:
    from .net import load_lm

    conf = _config(folder(name) / "model.json")
    positions = conf.get("pos_enc", "none" if name == "lm1000" else "sinusoidal") != "none"
    return load_lm(_weights(folder(name) / "model.pth"), conf.get("head", 8), positions).to(device)


_lock = threading.Lock()
_loaded: dict[str, Network] = {}


def shared(names: list[str], progress: Callable[[str], None] = lambda _: None, download: bool = True) -> Panel | None:
    """These networks, loaded once per process. None when there are none, or they may not be downloaded.

    A network that cannot be downloaded is left out, as long as one is left.
    """
    if not installed() or not names:
        return None
    with _lock:
        if not download and not all(ready(p) for p in parts(names)):
            return None
        got, wrong = [], None
        for name in names:
            try:
                if name not in _loaded:
                    for part in parts([name]):
                        fetch(part, progress)
                    progress("loading the lip-reading networks")
                    _loaded[name] = Network(name)
                got.append(_loaded[name])
            except MediaError as e:
                wrong = e
        if not got:
            raise wrong
        return Panel(got, f"Left out for now. {wrong}" if wrong else "")
