"""The four tools, driven by a real MCP client. Face tracking is faked so no model is needed."""

import base64

import pytest
from mcp import Client

from lipreading_mcp import jobs
from lipreading_mcp.media import probe
from lipreading_mcp.server import mcp

from .conftest import FPS, talking_face


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def fake_tracking(monkeypatch):
    calls = []

    def track(info, start, duration, people, progress):
        calls.append(start)
        return [talking_face("A", (170, 260)), talking_face("B", (470, 260), talk=(2.0, 3.6))], [0], FPS

    monkeypatch.setattr(jobs, "track", track)
    jobs._jobs.clear()
    jobs._tasks.clear()
    return calls


def text(result):
    return "\n".join(c.text for c in result.content if c.type == "text")


@pytest.mark.anyio
async def test_whole_flow(clip, tmp_path, fake_tracking):
    async with Client(mcp) as c:
        tools = (await c.list_tools()).tools
        assert [t.name for t in tools] == ["lipread", "look", "score", "render"]
        assert all(t.description and t.annotations for t in tools)

        r = await c.call_tool("lipread", {"video": clip.path})
        assert not r.is_error
        job = text(r).split()[1]
        assert "A1" in text(r) and "B2" in text(r)
        assert [k.type for k in r.content] == ["text", "image"]

        r = await c.call_tool("look", {"job": job, "turns": ["A1", "B@2.0-3.0"], "at": 1.0})
        images = [k for k in r.content if k.type == "image"]
        assert len(images) == 3 and base64.b64decode(images[0].data)[:2] == b"\xff\xd8"

        r = await c.call_tool("score", {"job": job, "guesses": {"A1": ["papa mama", "we see these"]}})
        assert text(r).count("/100") == 2

        out = tmp_path / "final.mp4"
        args = {"job": job, "text": {"A1": "Papa [mama]"}, "out": str(out), "also": ["srt", "gif"], "theme": "neon"}
        r = await c.call_tool("render", args)
        assert not r.is_error and str(out) in text(r)
        info = probe(out)
        assert (info.width, info.height) == (960, 720) and abs(info.duration - 4) < 0.1
        assert "Papa [mama]" in out.with_suffix(".srt").read_text()
        assert probe(out.with_suffix(".gif")).width == 640

        r = await c.call_tool("render", {"job": job, "text": {"A1": "hi"}, "preview_at": 1.5})
        assert r.content[1].type == "image"

        # The same clip again must come from the cache, also after a restart.
        await c.call_tool("lipread", {"video": clip.path})
        jobs._jobs.clear()
        jobs._tasks.clear()
        r = await c.call_tool("lipread", {"video": clip.path})
        assert text(r).split()[1] == job and len(fake_tracking) == 1


@pytest.mark.anyio
async def test_long_work_returns_early_and_resumes(clip, monkeypatch):
    import threading

    from lipreading_mcp import server

    gate = threading.Event()
    real = jobs.track
    monkeypatch.setattr(jobs, "track", lambda *a: (gate.wait(20), real(*a))[1])
    monkeypatch.setattr(server, "WAIT", 0.3)
    async with Client(mcp) as c:
        r = await c.call_tool("lipread", {"video": clip.path})
        assert "Call lipread again" in text(r) and not r.is_error
        gate.set()
        monkeypatch.setattr(server, "WAIT", 20)
        r = await c.call_tool("lipread", {"video": clip.path})
        assert "A1" in text(r)


@pytest.mark.anyio
async def test_silence_does_not_look_like_a_missing_reader(clip, monkeypatch, fake_tracking):
    monkeypatch.setattr(jobs, "find_turns", lambda *_: [])
    monkeypatch.delenv("LIPREADING_READERS")
    monkeypatch.setattr(jobs.panel, "installed", lambda: True)
    async with Client(mcp) as c:
        for _ in range(2):
            r = text(await c.call_tool("lipread", {"video": clip.path}))
            assert "Nobody seems to be speaking" in r and "no networks" not in r and "Ask the user" not in r
            jobs._jobs.clear()
            jobs._tasks.clear()
    assert len(fake_tracking) == 1  # the second call used the saved analysis


class FakePanel:
    """Reads the names of its networks aloud."""

    asked = []

    def __init__(self, names, note=""):
        self.networks, self.note = [type("Net", (), {"name": n}) for n in names], note

    def read(self, turns, expect, on):
        FakePanel.asked.append(([n.name for n in self.networks], expect))
        said = " ".join(["network", *(n.name for n in self.networks), *expect])
        return [(said, [], [[w, 0.9, {}] for w in said.split()]) for _ in turns]


@pytest.fixture
def networks(monkeypatch):
    FakePanel.asked.clear()
    monkeypatch.delenv("LIPREADING_READERS")
    monkeypatch.setattr(jobs.panel, "installed", lambda: True)
    monkeypatch.setattr(jobs.panel, "shared", lambda names, *_, **__: FakePanel(names))
    return FakePanel


@pytest.mark.anyio
async def test_it_has_the_user_asked_before_reading(clip, networks):
    async with Client(mcp) as c:
        assert "First ask the user ONE short question" in c.instructions
        r = await c.call_tool("lipread", {"video": clip.path})
        assert "Ask the user one question now" in text(r) and "networks=4" in text(r) and "A1" in text(r)
        assert [k.type for k in r.content] == ["text", "image"] and not networks.asked

        answer = {"video": clip.path, "networks": 2, "expect": ["Celia", " "]}
        r = await c.call_tool("lipread", answer)
        assert "90% network a c Celia" in text(r) and "Ask the user" not in text(r)
        assert [k.type for k in r.content] == ["text"]  # the frame came with the question
        r = await c.call_tool("lipread", answer)
        assert [k.type for k in r.content] == ["text", "image"] and len(networks.asked) == 1

        # More networks later keep the names. No answer at all keeps what was read.
        r = await c.call_tool("lipread", {"video": clip.path, "networks": 4})
        assert "network a c b d Celia" in text(r) and "drafts by 4 networks" in text(r)
        jobs._jobs.clear()
        for more in ({}, {"networks": 2}):
            r = await c.call_tool("lipread", {"video": clip.path, **more})
            assert "network a c b d Celia" in text(r) and len(networks.asked) == 2
        r = await c.call_tool("lipread", {"video": clip.path, "duration": 3, "expect": ["Celia"]})
        assert "network a c Celia" in text(r)


@pytest.mark.anyio
async def test_changing_your_mind_while_it_reads(clip, networks, monkeypatch):
    import threading

    from lipreading_mcp import server

    gate, real = threading.Event(), networks.read
    monkeypatch.setattr(networks, "read", lambda *a: (gate.wait(20), real(*a))[1])
    async with Client(mcp) as c:
        await c.call_tool("lipread", {"video": clip.path})
        monkeypatch.setattr(server, "WAIT", 0.3)
        r = text(await c.call_tool("lipread", {"video": clip.path, "networks": 2}))
        assert "Call lipread again" in r
        gate.set()
        monkeypatch.setattr(server, "WAIT", 20)
        r = text(await c.call_tool("lipread", {"video": clip.path, "networks": 4}))
        assert "network a c b d" in r and len(networks.asked) == 2


@pytest.mark.anyio
async def test_networks_fixed_in_the_config_are_not_asked_about(clip, networks, monkeypatch):
    monkeypatch.setenv("LIPREADING_READERS", "a")
    async with Client(mcp) as c:
        r = text(await c.call_tool("lipread", {"video": clip.path, "networks": 4}))
        assert "network a" in r and "drafts by 1 network " in r and "Ask the user" not in r


@pytest.mark.anyio
async def test_a_failed_download_is_told_and_not_repeated_at_once(clip, networks, monkeypatch):
    tries = []

    def shared(names, *_, **__):
        tries.append(names)
        if len(tries) == 1:
            raise jobs.MediaError("the host has reached its download limit for today")
        return FakePanel(["a"], "Left out for now. BRAVEn: no host")

    monkeypatch.setattr(jobs.panel, "shared", shared)
    call = {"video": clip.path, "networks": 4}
    async with Client(mcp) as c:
        for _ in range(2):
            r = text(await c.call_tool("lipread", call))
            assert "no drafts: the host has reached its download limit" in r and len(tries) == 1
        jobs.get_job(r.split()[1]).tried -= 601
        for _ in range(2):
            r = text(await c.call_tool("lipread", call))
            assert "network a" in r and "Left out for now" in r and len(tries) == 2


@pytest.mark.anyio
async def test_a_failure_is_reported_once_and_then_tried_again(clip, monkeypatch):
    real, tries = jobs.track, []

    def track(*a):
        tries.append(1)
        if len(tries) == 1:
            raise jobs.MediaError("cannot decode")
        return real(*a)

    monkeypatch.setattr(jobs, "track", track)
    async with Client(mcp) as c:
        r = await c.call_tool("lipread", {"video": clip.path})
        assert r.is_error and "cannot decode" in text(r)
        r = await c.call_tool("lipread", {"video": clip.path})
        assert not r.is_error and "A1" in text(r) and len(tries) == 2


@pytest.mark.anyio
async def test_a_close_race_goes_to_the_draft(clip, monkeypatch):
    points = {"what love is": -1.0, "what life is": 0.0, "we move": -9.0}

    def ranked(job, turn, guesses):
        rows = [{"text": g, "shape": 50.0, "reader": points[g]} for g in guesses]
        return sorted(rows, key=lambda r: -r["reader"])

    monkeypatch.setattr(jobs.Job, "score", ranked)
    async with Client(mcp) as c:
        job = text(await c.call_tool("lipread", {"video": clip.path})).split()[1]
        turn = next(t for t in jobs.get_job(job).turns if t.id == "A1")
        turn.draft = "what love is"
        r = text(await c.call_tool("score", {"job": job, "guesses": {"A1": ["what life is", "we move"]}}))
        assert r.splitlines()[0].startswith("A1 too close to call: keep the draft")
        assert r.splitlines()[1:] == ["  best what life is", "  -1.0 what love is (draft)", "  -9.0 we move"]
        points["what life is"] = 8.0
        r = text(await c.call_tool("score", {"job": job, "guesses": {"A1": ["what life is"]}}))
        assert r.splitlines()[0] == "A1"
        r = await c.call_tool("look", {"job": job, "turns": ["A1", "A@90-95"]})
        assert not r.is_error and "nothing to read" in text(r) and len([k for k in r.content if k.type == "image"]) == 1


@pytest.mark.anyio
async def test_mistakes_get_useful_answers(clip):
    async with Client(mcp) as c:
        r = await c.call_tool("lipread", {"video": "/no/such/file.mp4"})
        assert r.is_error and "No such file" in text(r)
        r = await c.call_tool("look", {"job": "zzz", "turns": ["A1"]})
        assert r.is_error and "lipread(video) first" in text(r)
        job = text(await c.call_tool("lipread", {"video": clip.path})).split()[1]
        r = await c.call_tool("look", {"job": job, "turns": ["Q7"]})
        assert r.is_error and "Turns: A1, B2" in text(r)
        r = await c.call_tool("render", {"job": job})
        assert r.is_error and "look" in text(r)
        r = await c.call_tool("render", {"job": job, "text": {"A1": "x"}, "out": clip.path})
        assert r.is_error and "source video" in text(r)
        r = await c.call_tool("render", {"job": job, "text": {"A1": "x"}, "names": {"Z": "Zed"}})
        assert r.is_error and "Z" in text(r)


def test_command_line_says_why_nothing_was_read(clip, networks, monkeypatch, capsys):
    from lipreading_mcp import cli, jobs

    monkeypatch.setattr(jobs, "find_turns", lambda *a: [])
    assert cli.main(["run", clip.path, "--networks", "2"]) == 1
    assert "nobody is seen talking" in capsys.readouterr().err
