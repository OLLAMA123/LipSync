"""The network code, on small random weights so nothing has to be downloaded."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sentencepiece")

from lipreading_mcp.readers import panel  # noqa: E402
from lipreading_mcp.readers.decode import Expected, align, beam_search, score_texts  # noqa: E402
from lipreading_mcp.readers.net import TransformerLayer  # noqa: E402

from . import net  # noqa: E402
from .conftest import FPS, talking_face  # noqa: E402


@pytest.fixture
def forget(monkeypatch):
    for cached in (panel._loaded, panel._seen, panel._heard):
        cached.clear()
    panel._language_model.cache_clear()
    yield
    panel._language_model.cache_clear()


@pytest.fixture(params=[["a"], ["c"]], ids=["conformer", "transformer"])
def readers(cache, forget, request):
    net.save(request.param)
    return panel.shared(request.param, download=False)


def test_reads_scores_and_times_a_turn(readers, clip):
    p = talking_face()
    crops = lambda: panel.mouth_crops(clip, p, FPS, 0, 1.0, 1.8)  # noqa: E731
    views = crops()
    assert {k: v.shape for k, v in views.items()} == dict.fromkeys(("plain", "mirror", "wide"), (20, 88, 88))
    assert (views["mirror"] == views["plain"][:, :, ::-1]).all()

    [(best, others, votes)] = readers.read([("k", crops)])
    assert best and len(votes) == len(best.split()) and best not in others
    a, b = readers.score("k", crops, ["hello there", "hello there"])
    assert a == b
    c = readers.score("k", crops, ["hello there"], ["hello"])[0]
    assert c == pytest.approx(a + panel.BOOST, abs=1e-3)
    times = readers.word_times("k", crops, "Hello, there!", 1.0)
    assert [w for w, *_ in times] == ["Hello,", "there!"]
    assert 1.0 <= times[0][1] < times[0][2] <= times[1][1] + 0.5 and times[1][2] <= 2.4


@pytest.mark.parametrize("expect", [[], ["celia", "hello there"]])
def test_rescoring_agrees_with_the_beam(readers, expect):
    """A hypothesis that ended by itself must get the same score from both paths."""
    network = readers.networks[0]
    model, lm = network.model, network.lm
    enc, logp = model.encode(torch.randn(1, 1, 12, 88, 88))
    with torch.no_grad():
        model.decoder.output_layer.bias[-1] += 9  # make it want to stop early
    likely = Expected([network.encode(w) for w in expect], 3.0, network.vocab.starts)
    hyps = beam_search(model, lm, enc, logp[0], beam=10, expected=likely if expect else None)
    hyps = [h for h in hyps if 0 < len(h.ids) < 11]
    assert hyps
    again = score_texts(model, lm, enc, logp[0], [h.ids for h in hyps])
    np.testing.assert_allclose(
        np.array(again) + [likely.total(h.ids, network.vocab.starts[-1]) for h in hyps],
        [h.score for h in hyps],
        atol=1e-3,
    )


def test_expected_words_are_rewarded_once_and_only_when_complete():
    names = Expected([[5, 6, 7], [5, 9]], 6.0, [1, 5, 99])  # 1 and 5 start a word, 99 ends the sentence
    total = lambda *ids: names.total(list(ids), 99)  # noqa: E731
    assert total(1, 5, 6, 7, 1) == total(5, 9) == 6 and total(5, 9, 5, 6, 7) == 12
    assert total(5, 9, 5, 9, 1, 5, 9) == 6  # "Tom Tom Tom" is no better than one Tom
    assert total(5, 6, 1) == total(5, 6) == total(6, 7) == 0
    assert total(5, 5, 9) == 6  # a false start gives its gain back
    assert total(5, 9, 6) == total(5, 9, 6, 1) == 0  # "tom" inside "tomorrow" is not Tom
    tom = names.step(names.step(names.start, 5)[0], 9)[0]
    row = names.gains([names.start, tom], torch.zeros(2, 100))
    assert row[0, 5] == 3 and row[0, 1] == 0 and row[1, 5] == 3 and row[1, 1] == row[1, 99] == 0 and row[1, 6] == -6


def test_networks_with_different_vocabularies_vote_together(cache, forget, clip):
    net.save(["a", "c"])
    both = panel.shared(["a", "c"], download=False)
    p = talking_face()
    crops = lambda: panel.mouth_crops(clip, p, FPS, 0, 1.0, 1.8)  # noqa: E731
    steps = []
    [(best, others, votes)] = both.read([("k", crops)], on=lambda n, i: steps.append((n, i)))
    assert steps == [(0, 0), (1, 0)] and best and len(votes) == len(best.split())
    one, two = (panel.Panel([n]).score("k", crops, ["hello there"])[0] for n in both.networks)
    assert both.score("k", crops, ["hello there"])[0] == pytest.approx(
        np.average([one, two], weights=[n.about.say for n in both.networks])
    )


def test_one_missing_network_does_not_stop_the_others(cache, forget, monkeypatch):
    net.save(["a"])

    def fetch(name, progress):
        if not panel.ready(name):
            raise panel.MediaError(f"{name}: no host")

    monkeypatch.setattr(panel, "fetch", fetch)
    got = panel.shared(["a", "b"])
    assert [n.name for n in got.networks] == ["a"] and "b: no host" in got.note
    assert panel.shared(["a", "b"], download=False) is None
    with pytest.raises(panel.MediaError):
        panel.shared(["b"])


def test_the_config_can_fix_the_networks(cache, monkeypatch):
    for value, names in (("off", []), ("a", ["a"]), ("a,c", ["a", "c"]), ("3", ["a", "c", "b"]), ("0", [])):
        monkeypatch.setenv("LIPREADING_READERS", value)
        assert panel.fixed() == panel.enabled() == names
    monkeypatch.delenv("LIPREADING_READERS")
    assert panel.fixed() is None and panel.enabled() == ["a"]
    assert panel.parts(["a", "b", "c", "d"]) == ["lm", "lm1000", "a", "b", "c", "d"]
    assert panel.megabytes(2) < panel.megabytes(4)


def test_the_transformer_layer_scales_what_it_adds():
    layer = TransformerLayer(8, 2, 16).eval()
    x, pos = torch.randn(1, 5, 8), torch.randn(1, 9, 8)
    with torch.no_grad():
        assert not torch.allclose(layer(x, pos), x)
        layer.gamma_mha.zero_(), layer.gamma_ff.zero_()
        assert torch.allclose(layer(x, pos), x)


def test_alignment_finds_the_spikes():
    logp = torch.full((20, 6), -8.0)
    logp[:, 0] = -0.01
    for t, k in ((3, 2), (4, 2), (9, 4), (15, 4)):
        logp[t, k], logp[t, 0] = -0.01, -8.0
    assert [(a, b) for a, b, _ in align(logp, [2, 4, 4])] == [(3, 4), (9, 9), (15, 15)]
    assert align(logp, []) is None and align(logp[:2], [1, 2, 3]) is None


def test_spelling_survives_the_vocabulary(readers):
    v = readers.networks[0].vocab
    assert v.decode([i for w in "I don't know, BLUE!".split() for i in v.encode(w)]) == "i don't know blue"


def test_small_numbers_vote_together_and_score_by_their_best_spelling(readers):
    v = readers.networks[0].vocab
    assert v.decode(v.encode("K7")) == v.decode([*v.encode("k"), *v.encode("seven")]) == "k seven"
    assert panel._spellings("bin k seven now") == ["bin k seven now", "bin k 7 now", "bin k7 now"]
    assert panel._spellings("hello there") == ["hello there"]
    assert panel._spellings("About twenty five minutes") == ["About twenty five minutes", "About 25 minutes"]
    assert panel.spell_numbers("10 minutes") == "ten minutes" and panel.spell_numbers("in 2016") == "in 2016"
    assert panel.spell_numbers("the 5th of 25") == "the 5th of twenty five" and panel.spell_numbers("90s") == "90s"


def test_downloads_resume_check_and_explain(cache, monkeypatch):
    import hashlib
    import io
    import urllib.error

    body, sent = b"weights" * 1000, []

    class Reply(io.BytesIO):
        def __init__(self, data, status=200, kind="application/octet-stream"):
            super().__init__(data)
            self.status, self.headers = status, {"Content-Type": kind, "Content-Length": str(len(data))}

    def host(request, timeout):
        sent.append(request.headers.get("Range"))
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(panel.urllib.request, "urlopen", host)
    about = panel.Checkpoint("BRAVEn", {"model.pth": "https://x/"}, 1, hashlib.md5(body).hexdigest())
    monkeypatch.setitem(panel.CHECKPOINTS, "c", about)
    part = panel.folder("c") / "model.part"

    replies = [Reply(b"<html>Quota exceeded", kind="text/html"), Reply(b"wrong")]
    with pytest.raises(panel.MediaError, match="BRAVEn: the host has reached its download limit for today"):
        panel.fetch("c")
    with pytest.raises(panel.MediaError, match="checksum"):
        panel.fetch("c")
    assert not part.exists() and not panel.ready("c")

    part.write_bytes(body[:1000])
    replies = [Reply(body[1000:], 206)]
    panel.fetch("c")
    assert sent[-1] == "bytes=1000-" and (panel.folder("c") / "model.pth").read_bytes() == body

    (panel.folder("c") / "model.pth").rename(part)  # stopped after the last byte, before the check
    replies = [urllib.error.HTTPError("https://x/", 416, "Range Not Satisfiable", {}, None)]
    panel.fetch("c")
    assert panel.ready("c")
