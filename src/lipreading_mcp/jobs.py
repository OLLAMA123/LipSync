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
from .readers import autoavsr
from .render import THEMES, Line, Scene, plain, subtitles

LONGEST = 180.0  # seconds of video per job
_work = threading.Lock()  # one heavy job at a time


class Task:
    """A function on a thread, with progress."""

    def __init__(self, run: Callable[[Task], object]):
        self.stage, self.fraction, self.result, self.error = "queued", 0.0, None, None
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
        self.reader = ""  # which networks drafted the text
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
            "people_max": self.people_max, "fps": self.fps, "cuts": self.cuts, "reader": self.reader,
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
        job.fps, job.cuts, job.reader = meta["fps"], meta["cuts"], meta["reader"]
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
        return f"{self.id}:{t.who}:{a}-{b}", lambda: autoavsr.mouth_crops(self.info, p, self.fps, self.start, a, b)

    # -- work

    def analyse(self, on: Task) -> Job:
        if not self.people:
            autoavsr.warm_up()  # reading 2 GB from disk can take as long as finding the faces
            on.at("tracking faces")
            self.people, self.cuts, self.fps = track(
                self.info, self.start, self.duration, self.people_max, lambda f: on.at("tracking faces", f)
            )
            self.turns = find_turns(self.people, self.fps, self.start)
            self.save()
        if self.turns:
            self.draft(on)
        return self

    def draft(self, on: Task) -> None:
        """Let the local lip-reading networks write a first version, if they are installed."""
        try:
            if autoavsr.wanted():
                on.at("loading the lip-reading networks")
            readers = autoavsr.shared(on.at)
        except MediaError as e:  # e.g. the weights could not be downloaded: carry on without
            self.reader = f"unavailable ({e})"
            self.save()
            return
        if readers is None:
            return
        for n, t in enumerate(self.turns):
            on.at(f"reading lips, turn {n + 1} of {len(self.turns)}", (n + 0.5) / len(self.turns))
            if t.draft or t.mouth_px < 14:
                continue
            t.draft, t.options, t.votes = readers.read(*self.evidence(t))
        self.reader = f"{len(readers.models)} Auto-AVSR network{'s' * (len(readers.models) > 1)}"
        self.save()

    def score(self, t: Turn, guesses: list[str]) -> list[dict]:
        m = self.mouth(t)
        clean = [plain(g) for g in guesses]
        rows = [{"text": g, "shape": fit.score(m, c)} for g, c in zip(guesses, clean, strict=True)]
        readers = autoavsr.shared(download=False)
        if readers:
            for row, s in zip(rows, readers.score(*self.evidence(t), clean), strict=True):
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
        readers = autoavsr.shared(download=False)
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
    return f"{sure:.0%} " + (compact(t.votes) if sure >= 0.7 else " / ".join([t.draft, *t.options[:2]]))


_jobs: dict[str, Job] = {}


def open_job(
    path: str, source: str, start: float = 0.0, duration: float = 0.0, people: int = 6
) -> tuple[Job, Task | None]:
    """The job for this clip. The task is None when the result is already there."""
    info = probe(path)
    start = max(0.0, start)
    if info.duration and start >= info.duration:
        raise MediaError(f"start={start:g} is past the end of the video ({info.duration:.1f}s).")
    rest = (info.duration or LONGEST) - start
    duration = round(min(duration if duration > 0 else rest, rest, LONGEST), 3)
    stat = os.stat(path)
    key = f"v4|{path}|{stat.st_size}|{stat.st_mtime_ns}|{start:.3f}|{duration:.3f}|{people}"
    id = hashlib.sha256(key.encode()).hexdigest()[:8]
    with _opening:
        running = _tasks.get(id)
        if running and not running.finished.is_set():
            return _jobs[id], running
        if id in _jobs and not (running and running.error):
            return _jobs[id], None
        job = Job.load(id)
        if job is None:
            _prune()
            job = Job(id, source, info, start, duration, people)
        _jobs[id] = job
        if job.people and (not autoavsr.wanted() or not job.turns or (job.reader and "unavailable" not in job.reader)):
            return job, None
        return job, task(id, job.analyse)


def get_job(id: str) -> Job:
    running = _tasks.get(id)
    if running and not running.finished.is_set():
        raise MediaError(f"Job {id} is still working ({running.status()}). Call lipread again with the same arguments.")
    job = _jobs.get(id) or Job.load(id)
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
