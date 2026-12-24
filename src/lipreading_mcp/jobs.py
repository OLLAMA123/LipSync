"""Analyse once, reuse for every later call.

Clients give a tool call about a minute (Codex: 60 s). Tracking and rendering can take
longer, so the work runs on a thread, the call returns early with progress, and calling
again with the same arguments picks it up where it is.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import fit
from .faces import Person, track
from .lips import Mouth, Turn, find_turns, measure, syllables
from .media import Info, MediaError, cache_dir, probe
from .merge import agreement, compact
from .readers import panel
from .render import THEMES, Line, Scene, plain, subtitles

LONGEST = 180.0  # seconds of video per job
_work = threading.Lock()  # one heavy job at a time


class Task:
    """A function on a thread, with progress."""

    def __init__(self, run: Callable[[Task], object]):
        self.stage, self.fraction, self.result, self.error = "queued", 0.0, None, None
        self.told = False  # somebody was given the error
        self.finished = threading.Event()
        self.began = time.monotonic()
        threading.Thread(target=self._go, args=(run,), daemon=True).start()

    def _go(self, run: Callable[[Task], object]) -> None:
        try:
            with _work:
                self.result = run(self)
        except Exception as e:  # reported to whoever is waiting
            self.error = e
        finally:
            self.finished.set()

    def at(self, stage: str, fraction: float = 0.0) -> None:
        self.stage, self.fraction = stage, fraction

    def status(self) -> str:
        done = f" {self.fraction:.0%}" if self.fraction else ""
        return f"{self.stage}{done}, {time.monotonic() - self.began:.0f}s so far"


_tasks: dict[str, Task] = {}
_guard, _opening = threading.Lock(), threading.Lock()


def task(key: str, run: Callable[[Task], object]) -> Task:
    """Start `run`, or join it if the same work is already going. Failed work is retried."""
    with _guard:
        t = _tasks.get(key)
        if t is None or (t.finished.is_set() and t.error):
            t = _tasks[key] = Task(run)
        return t


class Job:
    def __init__(self, id: str, source: str, info: Info, start: float, duration: float, people_max: int):
        self.id, self.source, self.info = id, source, info
        self.start, self.duration, self.people_max = start, duration, people_max
        self.people: list[Person] = []
        self.cuts: list[int] = []
        self.fps = 25.0
        self.turns: list[Turn] = []
        self.networks: list[str] = []  # which networks drafted the text
        self.expect: list[str] = []  # names and words they were told to listen for
        self.asked: list | None = None  # the last request for networks, and when, to not retry a failure at once
        self.tried = 0.0
        self.note = ""  # why some or all of the chosen networks are missing
        self.busy: Task | None = None
        self.shown = False  # the labelled frame was returned with the question to the user
        self._mouths: dict[str, Mouth] = {}

    # -- storage

    @property
    def folder(self) -> Path:
        return cache_dir() / "jobs" / self.id

    def save(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        tracks = self.folder / "tracks.npz"
        if not tracks.exists():
            tmp = self.folder / "tracks.tmp.npz"
            np.savez(
                tmp,
                **{f"p{n}": p.points for n, p in enumerate(self.people)},
                **{f"s{n}": p.shapes for n, p in enumerate(self.people)},
            )
            os.replace(tmp, tracks)
        meta = {
            "source": self.source, "info": self.info.dict(), "start": self.start, "duration": self.duration,
            "people_max": self.people_max, "fps": self.fps, "cuts": self.cuts, "networks": self.networks, "note": self.note,
            "expect": self.expect,
            "people": [[p.label, p.first, p.again] for p in self.people], "turns": [t.dict() for t in self.turns],
        }  # fmt: skip
        tmp = self.folder / "job.tmp"
        tmp.write_text(json.dumps(meta))
        os.replace(tmp, self.folder / "job.json")

    @classmethod
    def load(cls, id: str) -> Job | None:
        if not re.fullmatch(r"[0-9a-f]{6,12}", id):
            return None
        folder = cache_dir() / "jobs" / id
        try:
            meta = json.loads((folder / "job.json").read_text())
            with np.load(folder / "tracks.npz") as z:
                arrays = {k: z[k] for k in z.files}
        except (OSError, ValueError, KeyError):
            return None
        job = cls(id, meta["source"], Info(**meta["info"]), meta["start"], meta["duration"], meta["people_max"])
        for k in ("fps", "cuts", "networks", "note", "expect"):
            setattr(job, k, meta[k])
        job.people = [
            Person(label, first, arrays[f"p{n}"], arrays[f"s{n}"], again)
            for n, (label, first, again) in enumerate(meta["people"])
        ]
        job.turns = [Turn(**t) for t in meta["turns"]]
        with contextlib.suppress(OSError):
            os.utime(folder)
        return job

    # -- lookups

    def person(self, label: str) -> Person:
        for p in self.people:
            if p.label == label:
                return p
        raise MediaError(
            f"No person {label!r}. People in this job: {', '.join(p.label for p in self.people) or 'none'}."
        )

    def turn(self, key: str) -> Turn:
        """`A1`, or `A@1.2-3.4` for a range the detector missed or split differently."""
        key = key.strip()
        for t in self.turns:
            if t.id == key:
                return t
        m = re.fullmatch(r"(\w+?)@([\d.]+)-([\d.]+)", key)
        if not m:
            known = ", ".join(t.id for t in self.turns) or "none"
            raise MediaError(f"No turn {key!r}. Turns: {known}. Or give a range like A@1.2-3.4.")
        p = self.person(m[1])
        lo, hi = self.start + p.first / self.fps, self.start + (p.last + 1) / self.fps
        a, b = max(lo, float(m[2])), min(self.shot_end(p), float(m[3]))
        if min(hi, b) - a < 0.2:
            raise MediaError(f"{m[1]} is on screen from {lo:.2f} to {hi:.2f}, so {key} has nothing to read.")
        t = Turn(key, p.label, round(a, 2), round(b, 2), round(p.mouth_width), round(p.yaw), 0)
        t.syllables = syllables(self.mouth(t).open, self.fps)
        return t

    def shot_end(self, p: Person) -> float:
        """When the shot this person is in ends. Their face may be lost before that."""
        return min([c / self.fps for c in self.cuts if c > p.first] + [self.duration]) + self.start

    def whole_mouth(self, label: str) -> Mouth:
        if label not in self._mouths:
            self._mouths[label] = measure(self.person(label))
        return self._mouths[label]

    def span(self, t: Turn) -> tuple[int, int]:
        p = self.person(t.who)
        a = max(0, round((t.start - self.start) * self.fps) - p.first)
        return a, max(a + 1, min(len(p.points), round((t.end - self.start) * self.fps) - p.first))

    def mouth(self, t: Turn) -> Mouth:
        m, (a, b) = self.whole_mouth(t.who), self.span(t)
        return Mouth(*(getattr(m, k)[a:b] for k in ("open", "width", "round", "tuck", "press")))

    def window(self, t: Turn, extra: float = 0.3) -> tuple[float, float]:
        """The turn plus a little lead-in and tail, which the networks read better with.

        Stops halfway to the same person's next turn, so no word is read twice.
        """
        p = self.person(t.who)
        lo, hi = self.start + p.first / self.fps, self.start + (p.last + 1) / self.fps
        for u in self.turns:
            if u.who == t.who and u.end <= t.start:
                lo = max(lo, (u.end + t.start) / 2)
            if u.who == t.who and u.start >= t.end:
                hi = min(hi, (u.start + t.end) / 2)
        return round(max(min(lo, t.start), t.start - extra), 3), round(min(max(hi, t.end), t.end + extra), 3)

    def evidence(self, t: Turn) -> tuple[str, Callable]:
        p, (a, b) = self.person(t.who), self.window(t)
        return f"{self.id}:{t.who}:{a}-{b}", lambda: panel.mouth_crops(self.info, p, self.fps, self.start, a, b)

    # -- work

    def find(self, on: Task) -> None:
        on.at("tracking faces")
        self.people, self.cuts, self.fps = track(
            self.info, self.start, self.duration, self.people_max, lambda f: on.at("tracking faces", f)
        )
        self.turns = find_turns(self.people, self.fps, self.start)
        self.save()

    def read(self, names: list[str], expect: list[str] | None = None) -> Task | None:
        """Let these networks draft the words. None when they already have, or there is nothing to read."""
        if self.busy and not self.busy.finished.is_set():
            return self.busy
        if not self.turns or not names or not panel.installed():
            return None
        expect = self.expect if expect is None else [w for e in expect if (w := plain(e))][:40]
        if expect == self.expect and set(names) <= set(self.networks):
            return None
        want = [names, expect]
        if want == self.asked and time.monotonic() - self.tried < 600:
            return None  # some could not be downloaded a moment ago
        self.asked = want
        self.busy = Task(lambda on: self.draft(on, names, expect))
        return self.busy

    def draft(self, on: Task, names: list[str], expect: list[str]) -> None:
        on.at("loading the lip-reading networks")
        try:
            readers = panel.shared(names, on.at)
        except MediaError as e:  # e.g. the weights could not be downloaded: carry on without
            self.note, self.tried = str(e), time.monotonic()
            self.save()
            return
        turns = [t for t in self.turns if t.mouth_px >= 14]
        count = len(readers.networks)

        def progress(n: int, i: int) -> None:
            part = f"network {n + 1} of {count}, turn {i + 1} of {len(turns)}"
            on.at(f"reading lips, {part}", (n * len(turns) + i + 0.5) / (count * len(turns)))

        drafts = readers.read([self.evidence(t) for t in turns], expect, progress)
        for t, got in zip(turns, drafts, strict=True):
            t.draft, t.options, t.votes = got
        self.networks, self.expect, self.note = [n.name for n in readers.networks], expect, readers.note
        self.tried = time.monotonic()
        self.save()

    def score(self, t: Turn, guesses: list[str]) -> list[dict]:
        m = self.mouth(t)
        clean = [plain(g) for g in guesses]
        rows = [{"text": g, "shape": fit.score(m, c)} for g, c in zip(guesses, clean, strict=True)]
        readers = panel.shared(self.networks, download=False)
        if readers:
            for row, s in zip(rows, readers.score(*self.evidence(t), clean, self.expect), strict=True):
                row["reader"] = round(s, 1)
        # The networks see far more than lip geometry, so geometry only breaks near-ties.
        rows.sort(key=lambda r: r.get("reader", 0.0) + r["shape"] * (0.02 if readers else 1.0), reverse=True)
        return rows

    def lines(self, text: dict[str, str] | None) -> list[Line]:
        if text is None:
            text = {t.id: said for t in self.turns if (said := _uncertain(t))}
            if not text:
                raise MediaError(
                    "Nothing to write in the bubbles yet. Read the lips with `look`, then pass text={turn: words}."
                )
        readers = panel.shared(self.networks, download=False)
        out = []
        for key, said in text.items():
            words = plain(said)
            if not words:
                continue
            t = self.turn(key)
            times = readers.word_times(*self.evidence(t), words, self.window(t)[0]) if readers else None
            times = times or fit.word_times(self.mouth(t), self.fps, t.start, words)
            lost = self.start + (self.person(t.who).last + 1) / self.fps
            if t.end > lost + 0.1:  # they turned away mid-sentence: spread the words over all of it
                f = (t.end - t.start) / (lost - t.start)
                times = [(w, *(round(t.start + (x - t.start) * f, 3) for x in ab)) for w, *ab in times]
            out.append(Line(t.who, said.strip(), t.start, t.end, times))
        return out

    def scene(self, text: dict[str, str] | None, **style) -> Scene:
        names = style.get("names") or {}
        for label in names:
            self.person(label)
        return Scene(self.info, self.people, self.fps, self.start, self.lines(text), cuts=self.cuts, **style)


def _uncertain(t: Turn, floor: float = 0.55) -> str:
    """The draft for use without a judge: shaky words in [brackets], and nothing for a turn that is mostly noise."""
    if t.votes and agreement(t.votes) < 0.55:
        return ""
    said = " ".join(w if share >= floor else f"[{w}]" for w, share, _ in t.votes) or t.draft
    said = re.sub(r"\bi(?=$|[\]\s'])", "I", said)
    return re.sub(r"[A-Za-z]", lambda m: m[0].upper(), said, count=1)


def draft_text(t: Turn) -> str:
    """`87% i {think|thing} so`. When the readings disagree a lot, whole sentences instead: `45% a / b / c`."""
    if not t.votes:
        return t.draft
    sure = agreement(t.votes)
    if sure < 0.7:
        return f"{sure:.0%} " + " / ".join([t.draft, *t.options])
    line = compact(t.votes)
    known = set(re.findall(r"[\w']+", line))
    # A single network that heard a different word is worth a few tokens: it can be the hint to a name.
    return f"{sure:.0%} " + " / ".join([line, *(o for o in t.options if set(o.split()) - known)])


_jobs: dict[str, Job] = {}


def open_job(
    path: str, source: str, start: float = 0.0, duration: float = 0.0, people: int = 6
) -> tuple[Job, Task | None]:
    """The job for this clip. The task finds the faces and is None when they are known already."""
    info = probe(path)
    start = max(0.0, start)
    if info.duration and start >= info.duration:
        raise MediaError(f"start={start:g} is past the end of the video ({info.duration:.1f}s).")
    rest = (info.duration or LONGEST) - start
    duration = round(min(duration if duration > 0 else rest, rest, LONGEST), 3)
    stat = os.stat(path)
    key = f"v5|{path}|{stat.st_size}|{stat.st_mtime_ns}|{start:.3f}|{duration:.3f}|{people}"
    id = hashlib.sha256(key.encode()).hexdigest()[:8]
    with _opening:
        job = _jobs.get(id)
        failed = job and job.busy and job.busy.error
        if job and job.busy and (not job.busy.finished.is_set() or (failed and not job.busy.told)):
            return job, job.busy  # a failure is reported once, then tried again
        if job is None or failed:
            job = Job.load(id)
        _jobs[id] = job = job or Job(id, source, info, start, duration, people)
        if job.people or job.busy:
            return job, None
        _prune()
        job.busy = Task(job.find)
        return job, job.busy


def get_job(id: str) -> Job:
    job = _jobs.get(id) or Job.load(id)
    if job and job.busy and not job.busy.finished.is_set():
        raise MediaError(
            f"Job {id} is still working ({job.busy.status()}). Call lipread again with the same arguments."
        )
    if job is None:
        raise MediaError(f"No job {id!r}. Call lipread(video) first and use the job id it returns.")
    _jobs[id] = job
    return job


def _prune(keep: int = 30) -> None:
    root = cache_dir() / "jobs"
    if root.is_dir():
        for old in sorted(root.iterdir(), key=lambda p: -p.stat().st_mtime)[keep:]:
            shutil.rmtree(old, ignore_errors=True)


def output_path(job: Job, out: str | None, suffix: str = ".mp4") -> Path:
    """Next to a local video; in the working folder (or Downloads) for a link."""
    if out:
        path = Path(out).expanduser().absolute()
        if path.is_dir():
            path = path / f"{Path(job.info.path).stem}.lipread{suffix}"
        if path.suffix.lower() not in (".mp4", ".mov", ".gif"):
            raise MediaError("`out` must end in .mp4, .mov or .gif.")
        if path.exists() and path.samefile(job.info.path):
            raise MediaError("`out` is the source video. Choose another name.")
        return path
    source = Path(job.info.path)
    if re.match(r"https?://", job.source):
        spots = [Path.cwd(), Path.home() / "Downloads", Path.home()]
        folder = next((p for p in spots if p != Path(p.anchor) and p.is_dir() and os.access(p, os.W_OK)), cache_dir())
    else:
        folder = source.parent if os.access(source.parent, os.W_OK) else Path.cwd()
    return folder / f"{source.stem}.lipread{suffix}"


def render(
    job: Job, text: dict[str, str] | None, out: str | None = None, *, theme: str = "clean",
    names: dict[str, str] | None = None, lips: str = "speaking", label: bool = True, height: int = 0,
    also: list[str] | None = None,
) -> Task:  # fmt: skip
    """Start (or join) a render. The task's result is the list of files written."""
    if theme not in THEMES:
        raise MediaError(f"Unknown theme {theme!r}. Themes: {', '.join(THEMES)}.")
    kinds = [k.lower().lstrip(".") for k in also or []]
    if bad := [k for k in kinds if k not in ("srt", "vtt", "json", "txt", "gif")]:
        raise MediaError(f"Cannot export {', '.join(bad)}. Choose from srt, vtt, json, txt, gif.")
    path = output_path(job, out)
    spec = json.dumps([job.id, text, str(path), theme, names, lips, label, height, kinds], sort_keys=True)

    def run(on: Task) -> list[Path]:
        on.at("laying out bubbles")
        scene = job.scene(text, theme=theme, names=names, lips=lips, label=label, height=height)
        files = [scene.video(path, job.start, job.duration, lambda f: on.at("rendering", f))]
        for kind in kinds:
            extra = path.with_suffix(f".{kind}")
            if kind == "gif":
                if extra != path:
                    files.append(scene.video(extra, job.start, job.duration, lambda f: on.at("making the gif", f)))
            else:
                extra.write_text(
                    subtitles(scene.lines, {k: v[0] for k, v in scene.who.items()}, kind), encoding="utf-8"
                )
                files.append(extra)
        return files

    key = "render:" + hashlib.sha256(spec.encode()).hexdigest()[:16]
    done = _tasks.get(key)
    if done and done.finished.is_set() and not done.error and not all(p.exists() for p in done.result):
        _tasks.pop(key, None)
    return task(key, run)
