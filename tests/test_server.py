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
    monkeypatch.setattr(jobs.autoavsr, "wanted", lambda: ["a"])
    async with Client(mcp) as c:
        for _ in range(2):
            r = text(await c.call_tool("lipread", {"video": clip.path}))
            assert "Nobody seems to be speaking" in r and "no local reader" not in r
            jobs._jobs.clear()
            jobs._tasks.clear()
    assert len(fake_tracking) == 1  # the second call used the saved analysis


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
