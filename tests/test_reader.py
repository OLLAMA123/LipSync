"""The network code, on small random weights so nothing has to be downloaded."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sentencepiece")

from lipreading_mcp.readers import autoavsr  # noqa: E402
from lipreading_mcp.readers.decode import align, beam_search, score_texts  # noqa: E402
from lipreading_mcp.readers.net import VSR, LanguageModel  # noqa: E402

from .conftest import FPS, talking_face  # noqa: E402


@pytest.fixture
def readers(cache, monkeypatch):
    monkeypatch.setenv("LIPREADING_READERS", "a")
    torch.manual_seed(3)
    for name, model in (
        (
            "a",
            VSR(vocab=5049, dim=16, heads=2, hidden=16, layers=1, dec_hidden=16, dec_layers=1, kernel=31, legacy=False),
        ),
        ("lm", LanguageModel(5049, 8, dim=16, heads=2, hidden=16, layers=1, positions=False)),
    ):
        folder = autoavsr.folder(name)
        folder.mkdir(parents=True)
        torch.save(model.state_dict(), folder / "model.pth")
        conf = {"transformer_encoder_attn_layer_type": "rel_mha", "rel_pos_type": "latest"}
        (folder / "model.json").write_text(
            json.dumps([5049, 5049, {"head": 2, "pos_enc": "none", **(conf if name == "a" else {})}])
        )
    monkeypatch.setattr(autoavsr, "_shared", None)
    return autoavsr.shared(download=False)


def test_reads_scores_and_times_a_turn(readers, clip):
    p = talking_face()
    crops = lambda: autoavsr.mouth_crops(clip, p, FPS, 0, 1.0, 1.8)  # noqa: E731
    views = crops()
    assert {k: v.shape for k, v in views.items()} == dict.fromkeys(("plain", "mirror", "wide"), (20, 88, 88))
    assert (views["mirror"] == views["plain"][:, :, ::-1]).all()

    best, others, votes = readers.read("k", crops)
    assert best and len(votes) == len(best.split()) and best not in others
    a, b = readers.score("k", crops, ["hello there", "hello there"])
    assert a == b
    times = readers.word_times("k", crops, "Hello, there!", 1.0)
    assert [w for w, *_ in times] == ["Hello,", "there!"]
    assert 1.0 <= times[0][1] < times[0][2] <= times[1][1] + 0.5 and times[1][2] <= 2.4


def test_rescoring_agrees_with_the_beam(readers):
    """A hypothesis that ended by itself must get the same score from both paths."""
    e = readers.models["a"].encode(torch.randn(1, 1, 12, 88, 88))
    enc, logp = e
    eos = logp.shape[-1] - 1
    model = readers.models["a"]
    with torch.no_grad():
        model.decoder.output_layer.bias[eos] += 9  # make it want to stop early
    hyps = [h for h in beam_search(model, readers.lm, enc, logp[0], beam=10) if 0 < len(h.ids) < 11]
    assert hyps
    again = score_texts(model, readers.lm, enc, logp[0], [h.ids for h in hyps])
    np.testing.assert_allclose(again, [h.score for h in hyps], atol=1e-3)


def test_alignment_finds_the_spikes():
    logp = torch.full((20, 6), -8.0)
    logp[:, 0] = -0.01
    for t, k in ((3, 2), (4, 2), (9, 4), (15, 4)):
        logp[t, k], logp[t, 0] = -0.01, -8.0
    assert [(a, b) for a, b, _ in align(logp, [2, 4, 4])] == [(3, 4), (9, 9), (15, 15)]
    assert align(logp, []) is None and align(logp[:2], [1, 2, 3]) is None


def test_spelling_survives_the_vocabulary(readers):
    v = readers.vocab
    assert v.decode([i for w in "I don't know, BLUE!".split() for i in v.encode(w)]) == "i don't know blue"


def test_small_numbers_vote_together_and_score_by_their_best_spelling(readers):
    v = readers.vocab
    assert v.decode(v.encode("K7")) == v.decode([*v.encode("k"), *v.encode("seven")]) == "k seven"
    assert autoavsr._spellings("bin k seven now") == ["bin k seven now", "bin k 7 now", "bin k7 now"]
    assert autoavsr._spellings("hello there") == ["hello there"]
