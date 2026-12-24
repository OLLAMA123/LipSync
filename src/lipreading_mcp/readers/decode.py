"""Joint CTC/attention beam search with cached decoding, plus scoring and alignment of any text."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .net import VSR, LanguageModel

_NEG = -1e10
BLANK = 0


@dataclass
class Hyp:
    ids: list[int]
    score: float


class _CTCPrefix:
    """CTC prefix scores for a whole beam at once (Watanabe et al. 2017, Algorithm 2)."""

    def __init__(self, logp: Tensor, eos: int):
        self.x, self.eos = logp, eos  # (T, V)
        self.r = torch.full((len(logp), 2, 1), _NEG, dtype=logp.dtype, device=logp.device)
        self.r[:, 1, 0] = logp[:, BLANK].cumsum(0)
        self.s = torch.zeros(1, dtype=logp.dtype, device=logp.device)

    def step(self, last: Tensor, length: int, ids: Tensor) -> tuple[Tensor, Tensor]:
        """Score `ids` (beam, K) as the next token. Returns per-token gain and end-of-sentence gain."""
        T = len(self.x)
        x = self.x[:, ids]  # (T, B, K)
        blank = self.x[:, BLANK]
        total = torch.logsumexp(self.r, 1)  # (T, B)
        phi = torch.where((ids == last[:, None])[None], self.r[:, 1, :, None], total[:, :, None])
        r = torch.full((T, 2, *ids.shape), _NEG, dtype=x.dtype, device=x.device)
        if length == 0:
            r[0, 0] = x[0]
        begin = max(length, 1)
        for t in range(begin, T):
            r[t, 0] = torch.logaddexp(r[t - 1, 0], phi[t - 1]) + x[t]
            r[t, 1] = torch.logaddexp(r[t - 1, 0], r[t - 1, 1]) + blank[t]
        shifted = torch.cat([phi[:1], phi[:-1]]) + x
        psi = torch.logsumexp(torch.cat([shifted[begin:], r[begin - 1, 0][None]]), 0)
        self._r, self._psi, self._end = r, psi, total[-1]
        return psi - self.s[:, None], self._end - self.s

    def select(self, beam: Tensor, slot: Tensor) -> None:
        self.r = self._r[:, :, beam, slot]
        self.s = self._psi[beam, slot]


Place = tuple[int, frozenset[int]]  # node in the tree of expected words, and the words already rewarded


class Expected:
    """Names and words the user expects. Each gives a reading `boost` once, spread over its pieces while it is being
    spelled and taken back if it turns out to be another word. `starts` are the pieces that begin a new word, and the
    end of the sentence. Rewarding every repeat instead makes the search write the same name ten times."""

    start: Place = (0, frozenset())

    def __init__(self, words: list[list[int]], boost: float, starts: list[int]):
        self.next: list[dict[int, int]] = [{}]
        self.gain, self.ends = [0.0], [False]
        self.starts, self.is_start = torch.tensor(starts), set(starts)
        for word in words:
            at = 0
            for n, piece in enumerate(word, 1):
                if piece not in self.next[at]:
                    self.next[at][piece] = len(self.next)
                    self.next.append({})
                    self.gain.append(0.0)
                    self.ends.append(False)
                at = self.next[at][piece]
                self.gain[at] = max(self.gain[at], boost * n / len(word))
            self.ends[at] = at > 0

    def step(self, place: Place, piece: int) -> tuple[Place, float]:
        at, had = place
        if piece in self.next[at]:
            to = self.next[at][piece]
            return (to, had), self.gain[to] - self.gain[at]
        to, lost = self.next[0].get(piece, 0), self.gain[at]
        if self.ends[at] and at not in had and piece in self.is_start:
            had, lost = had | {at}, 0.0
        return (to, had), self.gain[to] - lost

    def total(self, ids: list[int], eos: int) -> float:
        place, sum_ = self.start, 0.0
        for piece in [*ids, eos]:
            place, gain = self.step(place, piece)
            sum_ += gain
        return sum_

    def gains(self, places: list[Place], like: Tensor) -> Tensor:
        """(beam, V) change in score for every possible next piece."""
        out = torch.zeros_like(like)
        for b, (at, had) in enumerate(places):
            if at:
                out[b] -= self.gain[at]
                if self.ends[at] and at not in had:
                    out[b, self.starts.to(like.device)] = 0.0
            for piece in {*self.next[0], *self.next[at]}:
                out[b, piece] = self.step((at, had), piece)[1]
        return out


@torch.inference_mode()
def beam_search(
    model: VSR, lm: LanguageModel | None, enc: Tensor, logp: Tensor, beam: int = 40, ctc: float = 0.1,
    lm_weight: float = 0.3, nbest: int = 5, expected: Expected | None = None,
) -> list[Hyp]:  # fmt: skip
    """`enc` is (1, T, D), `logp` is (T, V). Same scoring as the reference decoder, with KV caching."""
    device, V = enc.device, logp.shape[-1]
    # Nobody says more than 10 word pieces a second. Without the cap, a long turn with little speech in it can take a
    # minute, spent on spelling out the same syllable over and over.
    eos, limit = V - 1, min(len(logp), int(len(logp) * 10 / 25) + 8)
    memory = model.decoder.memory(enc)
    prefix = _CTCPrefix(logp, eos)
    seq = torch.full((1, 1), eos, device=device)
    score = torch.zeros(1, device=device)
    dec_past = lm_past = None
    done: list[Hyp] = []
    places = [Expected.start]
    for i in range(limit):
        att, dec_past = model.decoder(seq[:, -1:], memory, dec_past)
        att = att[:, -1].float()
        full = (1 - ctc) * att
        if lm is not None:
            lp, lm_past = lm(seq[:, -1:], lm_past)
            full = full + lm_weight * lp[:, -1].float()
        if expected:
            gains = expected.gains(places, full)
            full, att = full + gains, att + gains
        ids = att.topk(min(int(beam * 1.5), V)).indices
        gain, end = prefix.step(seq[:, -1], i, ids)
        cand = full.gather(1, ids) + ctc * gain + score[:, None]
        cand = cand.masked_fill((ids == eos) | (ids == BLANK), _NEG)
        final = full[:, eos] + ctc * end + score
        joint = torch.cat([cand.flatten(), final])
        top = joint.topk(min(beam, len(joint)))
        keep = top.values > _NEG / 100
        picks, values = top.indices[keep], top.values[keep]
        ended = picks >= cand.numel()
        for h, v in zip((picks[ended] - cand.numel()).tolist(), values[ended].tolist(), strict=True):
            done.append(Hyp(seq[h, 1:].tolist(), v))
        picks, values = picks[~ended], values[~ended]
        if i == limit - 1:
            b, k = picks // ids.shape[1], picks % ids.shape[1]
            done += [
                Hyp([*seq[x, 1:].tolist(), int(ids[x, y])], v) for x, y, v in zip(b, k, values.tolist(), strict=True)
            ]
            break
        if _finished(done, i) or not len(picks):
            break
        b, k = picks // ids.shape[1], picks % ids.shape[1]
        prefix.select(b, k)
        if expected:
            places = [expected.step(places[x], y)[0] for x, y in zip(b.tolist(), ids[b, k].tolist(), strict=True)]
        seq = torch.cat([seq[b], ids[b, k][:, None]], 1)
        score = values
        dec_past = [(x[b], y[b]) for x, y in dec_past]
        if lm_past:
            lm_past = [(x[b], y[b]) for x, y in lm_past]
    done.sort(key=lambda h: -h.score)
    return done[:nbest]


def _finished(done: list[Hyp], i: int, patience: int = 3, margin: float = -10.0) -> bool:
    """Stop once the last few lengths have produced nothing close to the best."""
    if not done:
        return False
    best = max(h.score for h in done)
    for m in range(patience):
        same = [h.score for h in done if len(h.ids) + 2 == i - m]  # +2: start and end tokens
        if not same or max(same) - best >= margin:
            return False
    return True


@torch.inference_mode()
def score_texts(
    model: VSR, lm: LanguageModel | None, enc: Tensor, logp: Tensor, texts: list[list[int]], ctc: float = 0.1,
    lm_weight: float = 0.3,
) -> list[float]:  # fmt: skip
    """Log-probability of each token sequence given the video, on the beam-search scale."""
    eos = logp.shape[-1] - 1
    memory = model.decoder.memory(enc)
    out = []
    for ids in texts:
        seq = torch.tensor([[eos, *ids]], device=enc.device)
        want = torch.tensor([*ids, eos], device=enc.device)
        rows = torch.arange(len(want), device=enc.device)
        total = (1 - ctc) * model.decoder(seq, memory)[0][0, rows, want].float().sum()
        if lm is not None:
            total = total + lm_weight * lm(seq)[0][0, rows, want].float().sum()
        if len(ids) <= len(logp):
            loss = torch.nn.functional.ctc_loss(
                logp[:, None].cpu(), torch.tensor([ids]), [len(logp)], [len(ids)], BLANK, "sum"
            )
            total = total - ctc * min(float(loss), 1e4)
        else:
            total = total - 1e4
        out.append(float(total))
    return out


def align(logp: Tensor, ids: list[int]) -> list[tuple[int, int, float]] | None:
    """Viterbi CTC alignment. (first frame, last frame, mean probability) for every token."""
    T, n = len(logp), len(ids)
    if not n or n > T:
        return None
    logp = logp.float().cpu()
    ext = [BLANK]
    for k in ids:
        ext += [k, BLANK]
    S = len(ext)
    emit = logp[:, ext]
    repeat = torch.tensor([s >= 2 and ext[s] == ext[s - 2] or ext[s] == BLANK for s in range(S)])
    best = torch.full((S,), _NEG)
    best[0], best[1] = emit[0, 0], emit[0, 1]
    back = torch.zeros((T, S), dtype=torch.long)
    for t in range(1, T):
        one = torch.cat([torch.tensor([_NEG]), best[:-1]])
        two = torch.cat([torch.tensor([_NEG, _NEG]), best[:-2]]).masked_fill(repeat, _NEG)
        value, back[t] = torch.stack([best, one, two]).max(0)
        best = value + emit[t]
    s = S - 1 if best[S - 1] >= best[S - 2] else S - 2
    if best[s] < _NEG / 2:
        return None
    path = [0] * T
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(back[t, s])
    spans: list[tuple[int, int, float]] = []
    for k in range(n):
        hit = [t for t in range(T) if path[t] == 2 * k + 1]
        spans.append((hit[0], hit[-1], float(logp[hit, ids[k]].exp().mean())))
    return spans
