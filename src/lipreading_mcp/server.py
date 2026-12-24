"""The MCP server: four tools, compact answers."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Annotated, Any, Literal

import anyio
import cv2
from mcp.server import MCPServer
from mcp.server.mcpserver import Context, Image
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from . import __version__, jobs
from .lips import LEGEND, Turn, timeline
from .media import MediaError, resolve
from .readers import panel
from .render import plain
from .strips import cast, image_tokens, lip_sheet, scene

WAIT = float(os.environ.get("LIPREADING_WAIT", "45"))  # stay under Codex's 60 s tool timeout

# Nobody should be asked to choose networks that are not installed, or that the config has fixed.
CHOICE = "a quick read (2 networks, enough for most clips) or a thorough one (4: more opinions on hard lines, twice as slow, 3 GB more to download the first time)? And "
INSTRUCTIONS = f"""\
Read lips in video and return an edited video: glowing lips plus speech bubbles with what people say.

First ask the user ONE short question and wait for the answer, unless they already said, or told you not to ask: {CHOICE * (panel.installed() and panel.fixed() is None)}what do they know: who is talking, about what, any names or words to expect? You need the topic and the names to choose between look-alikes.

Flow: lipread(video, networks, expect) -> look at doubtful turns -> score your guesses -> render(job, text).
You are the reader and the judge. Drafts come from lip-reading networks when installed. The % is how far their readings agree: 70%+ is mostly right, under 55% mostly wrong; trust one or two short words less. {{a|b}} is a split word, "-" is no word, "/" starts another full reading, often by another network: sometimes one is right where the others agree on something wrong. A wrong draft is usually a look-alike of the truth ("olive juice" for "I love you"), so repair it from context.

Read well:
- Go by mouth shape, not by what you expect. p/b/m look identical, so do f/v, t/d/n/l/s/z, k/g/h, sh/ch/j. A cyan bar marks lips touching (p b m).
- Match the length and the timing of closures. "opens 5x" is a floor on syllables, since quick ones blur together; people say 4-6 a second. Then use the setting, who is talking to whom and the previous turn to choose between look-alikes.
- Start from the draft. At 55%+ it usually holds some right words, so keep it with [brackets] on the shaky ones instead of leaving it out. Replace it only if the scene rules it out or your sentence wins `score` by 6+.
- To beat it, write 3+ different full sentences per doubtful turn and let `score` rank them. Names score low unless they are in `expect`.
- A turn is only a moving mouth. Skip it if the strip shows a smile, a yawn, chewing, or something covering the mouth.
- People get new letters after a cut. names={{"C": "A"}} tells render that C is A again.
- Never invent. Put [brackets] around words you are unsure of; leave a turn out if it is unreadable and say so.
- Tell the user the text is a best guess, not a transcript.
"""

mcp = MCPServer(
    "lipreading",
    title="LipSync: AI Lip Reading",
    description="Read lips in any video and get it back with highlighted lips and speech bubbles.",
    instructions=INSTRUCTIONS,
    website_url="https://github.com/OLLAMA123/LipSync",
    version=__version__,
)

READ = ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False)


async def _wait(t: jobs.Task, ctx: Context | None) -> bool:
    """Wait for a task, but hand control back before the client's timeout."""
    until = time.monotonic() + WAIT
    while not t.finished.is_set() and time.monotonic() < until:
        if ctx:
            await ctx.report_progress(round(t.fraction * 100, 1), 100, t.stage)
        with anyio.move_on_after(1.0):
            await anyio.to_thread.run_sync(t.finished.wait, 1.0, abandon_on_cancel=True)
    if not t.finished.is_set():
        return False
    if t.error:
        t.told = True
        raise _friendly(t.error)
    return True


def _friendly(e: Exception) -> Exception:
    return ToolError(str(e)) if isinstance(e, (MediaError, ValueError)) else e


async def _run(fn, *args) -> Any:
    try:
        return await anyio.to_thread.run_sync(lambda: fn(*args))
    except (MediaError, ValueError) as e:
        raise ToolError(str(e)) from e


def _question(job: jobs.Job) -> str:
    def size(count: int) -> str:
        mb = panel.megabytes(count)
        return f"{mb / 1000:.1f} GB to download first" if mb else "ready"

    return (
        "\nNOT READ YET. Ask the user one question now, leaving out what they already told you: "
        f"quick (networks=2, {size(2)}) or thorough (networks=4, more opinions on hard lines, twice as slow, {size(4)})? "
        "And who is talking, about what, any names or words to expect? "
        "Then call lipread again with networks and expect=[names, words]. If you cannot ask, use networks=2."
    )


def _row(t: Turn) -> str:
    said = jobs.draft_text(t)
    flag = "" if t.readable == "good" else f" ({t.readable})"
    return f"{t.id} {t.start:.2f}-{t.end:.2f} opens {t.syllables}x{flag}" + (f": {said}" if said else "")


@mcp.tool(
    title="Read lips in a video",
    annotations=ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=True),
    structured_output=False,
)
async def lipread(
    video: Annotated[str, Field(description="File path or link (YouTube, X, TikTok...)")],
    ctx: Context,
    start: Annotated[float, Field(description="Seconds")] = 0,
    duration: Annotated[float, Field(description="Seconds, 0 = to the end. At most 180 per job")] = 0,
    people: Annotated[int, Field(ge=1, le=20, description="Most faces to follow at once")] = 6,
    networks: Annotated[
        int | None,
        Field(ge=1, le=4, description="Lip-reading networks that vote: 2 quick, 4 thorough. The user's choice"),
    ] = None,
    expect: Annotated[
        list[str] | None, Field(description='Names and unusual words the user says may come up: ["Celia", "robotics"]')
    ] = None,
) -> list[Any]:
    """Start here, after asking the user what they know and how thorough to be. Finds everyone, when each of them speaks, and drafts the words if the networks are installed. Returns a job id, the speaking turns, and a labelled frame of each shot showing who is A, B, C. Call again with more networks to add their votes."""
    if re.match(r"https?://", video):
        t = jobs.task(f"download:{video}", lambda on: (on.at("downloading"), resolve(video))[1])
        if not await _wait(t, ctx):
            return [f"Working: {t.status()}. Call lipread again with the same arguments."]
        path = t.result
    else:
        path = await _run(resolve, video)
    job, t = await _run(jobs.open_job, path, video, start, duration, people)
    if t and not await _wait(t, ctx):
        return [f"Working on job {job.id}: {t.status()}. Call lipread again with the same arguments."]
    fixed = panel.fixed()  # set in the client's config: the user has chosen already
    names = (
        fixed if fixed is not None else panel.first(networks or 0) or job.networks or panel.first(2 if expect else 0)
    )
    while t := job.read(names, expect):  # twice when another choice of networks is still being read
        if not await _wait(t, ctx):
            return [f"Working on job {job.id}: {t.status()}. Call lipread again with the same arguments."]
    i = job.info
    head = f"job {job.id} | {i.width}x{i.height} {i.fps:g}fps | {job.start:g}-{job.start + job.duration:g}s of {i.duration:.1f}s"
    if not job.people:
        return [head, "No faces found. Try a closer or sharper part of the video."]
    who = ", ".join(
        f"{p.label} {p.mouth_width:.0f}px{f' (same person as {p.again})' if p.again else ''}" for p in job.people[:20]
    )
    lines = [head, f"mouth widths: {who} (30px+ reads well)"]
    if job.networks:
        lines.append(f"drafts by {len(job.networks)} network{'s' * (len(job.networks) > 1)} (agreement %, words)")
    elif job.turns and (names or not panel.installed()):
        lines.append(f"no drafts: {job.note or 'no networks installed'}. Read each turn yourself with look, then score")
    if job.networks and job.note:
        lines.append(job.note)
    lines += [_row(t) for t in job.turns] or [
        "Nobody seems to be speaking. If you disagree, use a range such as A@1.0-3.5."
    ]
    if job.start + job.duration < i.duration - 0.5:
        lines.append(f"More video left: call again with start={job.start + job.duration:g}.")
    if job.turns and not names and fixed is None and panel.installed():
        lines.append(_question(job))
        job.shown = True
    elif job.shown:  # they have the picture from the question
        job.shown = False
        return ["\n".join([*lines, "Who is who: see the frame above, or look(at=...)."])]
    busy = {t.who for t in job.turns}
    jpeg, _ = await _run(cast, job.info, job.people, job.fps, job.start, job.cuts, busy)
    return ["\n".join(lines), Image(data=jpeg, format="jpeg")]


@mcp.tool(title="Look at lips up close", annotations=READ, structured_output=False)
async def look(
    job: str,
    turns: Annotated[list[str] | str, Field(description='Turn ids, or your own range: ["A1", "B@3.2-4.5"]')] = "",
    detail: Annotated[
        Literal["low", "normal", "high"], Field(description="Frames and size. normal is ~500 tokens for 3 s, high ~3x")
    ] = "normal",
    zoom: Annotated[float, Field(ge=0.5, le=2.0, description="Under 1 shows more of the face")] = 1.0,
    at: Annotated[float | None, Field(description="Also show the whole labelled frame at this second")] = None,
) -> list[Any]:
    """See the mouth frame by frame for some turns, cropped from original pixels, with measured lip shapes over time. Use it for doubtful words, or for every turn when there are no drafts."""
    j = await _run(jobs.get_job, job)
    keys = [turns] if isinstance(turns, str) else turns
    keys = [k for part in keys for k in re.split(r"[,\s]+", part) if k]
    if not keys and at is None:
        raise ToolError("Say which turns to look at, or give `at` for a whole frame.")
    out: list[Any] = []
    if at is not None:
        jpeg, _ = await _run(scene, j.info, j.people, j.fps, j.start, at)
        out.append(Image(data=jpeg, format="jpeg"))
    if keys:
        out.append(f"shapes: {LEGEND}")
    for key in keys[:12]:
        try:
            t = await _run(j.turn, key)
        except ToolError as e:
            if len(keys) == 1:
                raise
            out.append(str(e))  # one bad range should not cost the others
            continue
        p = j.person(t.who)
        a, b = j.span(t)
        shapes = timeline(j.whole_mouth(t.who), a, b, t.start, j.fps)
        jpeg, n, _, covered = await _run(
            lip_sheet, j.info, p, j.whole_mouth(t.who), j.fps, j.start, t.start, t.end, detail, zoom
        )
        more = (
            f" | shown up to {covered:.2f}, continue with {t.who}@{covered:.2f}-{t.end:.2f}"
            if covered < t.end - 0.1
            else ""
        )
        out += [f"{_row(t)} | {n} frames{more}\n{shapes}", Image(data=jpeg, format="jpeg")]
    if len(keys) > 12:
        out.append(f"Stopped after 12 turns. Next: {', '.join(keys[12:])}")
    return out


@mcp.tool(title="Score guesses against the lips", annotations=READ, structured_output=False)
async def score(
    job: str,
    guesses: Annotated[dict[str, list[str]], Field(description='{"A1": ["sentence one", "sentence two"]}')],
    ctx: Context,
) -> str:
    """Rank your sentences for each turn by how well they fit the lips. Best first. The number is how far behind the best one it is (under 3 = cannot tell, 3-6 = a coin flip, over 6 = clear). Without networks it is the fit to the measured lip shapes, 0-100. The draft is ranked too."""
    j = await _run(jobs.get_job, job)
    turns = {key: await _run(j.turn, key) for key in guesses}

    def rank(on: jobs.Task) -> str:
        out = []
        for n, (key, t) in enumerate(turns.items()):
            on.at(f"scoring {key}", n / len(turns))
            texts = [g for g in guesses[key] if g.strip()][:30]
            ours = t.draft and t.draft not in {plain(g).lower() for g in texts}
            rows = j.score(t, texts + [t.draft] * bool(ours))
            behind = {plain(r["text"]).lower(): rows[0]["reader"] - r["reader"] for r in rows if "reader" in r}
            close = 0 < behind.get(t.draft, 0) < 6
            out.append(key + " too close to call: keep the draft unless the scene rules it out" * close)
            for r in rows:
                said = plain(r["text"]).lower()
                mark = f"{-behind[said]:.1f}" if behind else f"{r['shape']:.0f}/100"
                note = " (draft)" if said == t.draft else " (also read)" if said in t.options else ""
                out.append(f"  {'best' if behind and r is rows[0] else mark} {r['text']}{note}")
        return "\n".join(out)

    t = jobs.task(f"score:{job}:{json.dumps(guesses, sort_keys=True)}", rank)
    if not await _wait(t, ctx):
        return f"Working: {t.status()}. Call score again with the same arguments."
    return t.result


@mcp.tool(
    title="Render the video",
    annotations=ToolAnnotations(
        read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False
    ),
    structured_output=False,
)
async def render(
    job: str,
    ctx: Context,
    text: Annotated[
        dict[str, str] | None,
        Field(
            description='What each turn says: {"A1": "I think [you\'re] right"}. [brackets] = unsure. Only these turns get bubbles. Omit to use the drafts'
        ),
    ] = None,
    names: Annotated[
        dict[str, str] | None,
        Field(description='Shown in the bubble: {"A": "Coach"}. {"C": "A"} means C is A again after a cut'),
    ] = None,
    theme: Literal["clean", "glass", "neon", "comic", "caption"] = "clean",
    lips: Annotated[Literal["speaking", "all", "off"], Field(description="Whose lips glow")] = "speaking",
    preview_at: Annotated[
        float | None, Field(description="Return one still at this second instead of rendering")
    ] = None,
    out: Annotated[str | None, Field(description="Output .mp4, .mov or .gif. Default: next to the source")] = None,
    also: Annotated[list[Literal["srt", "vtt", "json", "txt", "gif"]] | None, Field(description="Extra files")] = None,
    label: Annotated[bool, Field(description='Small "AI lip-read" note in the corner')] = True,
    height: Annotated[int, Field(ge=0, le=2160, description="Short side in px, 0 = 720 to 1080 from the source")] = 0,
) -> list[Any]:
    """Make the finished video: glowing lips and speech bubbles above heads, words lighting up as they are spoken. Original sound is kept."""
    j = await _run(jobs.get_job, job)
    style = {"theme": theme, "names": names, "lips": lips, "label": label, "height": height}
    if preview_at is not None:
        img = await _run(lambda: j.scene(text, **style).still(preview_at))
        f = min(1.0, 1120 / max(img.shape[:2]))
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
        return [
            f"preview at {preview_at:g}s (~{image_tokens(img.shape[1], img.shape[0])} tokens)",
            Image(data=jpeg, format="jpeg"),
        ]
    t = await _run(lambda: jobs.render(j, text, out, also=also, **style))
    if not await _wait(t, ctx):
        return [f"Rendering: {t.status()}. Call render again with the same arguments."]
    return ["Saved:\n" + "\n".join(str(p) for p in t.result)]


@mcp.prompt(title="Read lips in a video", description="Lip-read a video and render it with speech bubbles")
def read_lips(video: str, theme: str = "clean") -> str:
    return (
        f"Read the lips in {video} with the lipreading tools. First ask me one short question: quick or thorough, "
        "and what I know about who is talking and what about. Look closely at every doubtful turn, score at least three "
        f"guesses for each, check one preview, then render with theme={theme}. Finish with the file path and the "
        "transcript, marking the words you are unsure of."
    )
