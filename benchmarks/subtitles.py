"""Measure lip reading on any video that has subtitles.

    uv run python benchmarks/subtitles.py film.mp4 film.srt --range 0-140 --out part1.json
    uv run python benchmarks/subtitles.py --report part1.json part2.json

The sound is never used. Each subtitle is matched to the speaking turn it overlaps most, the
networks read that turn, and the words are compared. Reads .srt, .vtt and .ttml.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

BANDS = ((0.85, 1.01, "85% and up"), (0.70, 0.85, "70 to 85%"), (0.55, 0.70, "55 to 70%"), (0.0, 0.55, "under 55%"))


def seconds(stamp: str) -> float:
    return sum(float(x.replace(",", ".")) * 60**i for i, x in enumerate(reversed(stamp.split(":"))))


def cues(path: Path) -> list[tuple[float, float, str]]:
    text = path.read_text("utf-8-sig")
    if path.suffix.lower() in (".ttml", ".xml", ".dfxp"):
        found = re.findall(r'<p[^>]*begin="([\d:.]+)"[^>]*end="([\d:.]+)"[^>]*>(.*?)</p>', text, re.S)
    else:
        found = re.findall(r"([\d:.,]+)\s*-->\s*([\d:.,]+)[^\n]*\n(.*?)(?:\n\s*\n|\Z)", text, re.S)
    return [(seconds(a), seconds(b), " ".join(re.sub(r"<[^>]+>", " ", t).split())) for a, b, t in found]


def words(text: str) -> list[str]:
    from lipreading_mcp.readers.panel import spell_numbers

    return spell_numbers(re.sub(r"[^a-z0-9' ]", " ", text.lower().replace("’", "'"))).split()


def right(said: list[str], read: list[str]) -> int:
    """Words of `read` that match `said` in order (longest common subsequence)."""
    row = [0] * (len(read) + 1)
    for a in said:
        prev = 0
        for j, b in enumerate(read, 1):
            prev, row[j] = row[j], prev + 1 if a == b else max(row[j], row[j - 1])
    return row[-1]


def measure(video: str, subtitles: Path, start: float, end: float, networks: int) -> list[dict]:
    from lipreading_mcp import jobs
    from lipreading_mcp.merge import agreement
    from lipreading_mcp.readers import panel

    video = os.path.abspath(video)
    job, task = jobs.open_job(video, video, start, end - start, 8)
    if task:
        task.finished.wait()
        if task.error:
            raise task.error
    readers = panel.shared(panel.first(networks) if networks else panel.enabled(), lambda s: print(s, file=sys.stderr))
    if readers is None:
        sys.exit("The lip-reading networks are not installed. See the README.")

    rows, by_turn, turns = [], {}, []
    for a, b, text in cues(subtitles):
        if not start <= a < end:
            continue
        turn = max(job.turns, key=lambda t: min(t.end, b) - max(t.start, a), default=None)
        if turn is None or min(turn.end, b) - max(turn.start, a) < 0.3:
            rows.append({"at": a, "said": text, "seen": False})
            continue
        if turn.id in by_turn:
            by_turn[turn.id]["said"] += " " + text
            continue
        row = {"at": a, "said": text, "seen": True, "read": "", "agreement": 0.0}
        row |= {"mouth_px": turn.mouth_px, "yaw": turn.yaw, "turn": [turn.start, turn.end]}
        by_turn[turn.id] = row
        rows.append(row)
        if turn.mouth_px >= 14:
            turns.append((turn, row))

    def progress(n: int, i: int) -> None:
        print(f"\rnetwork {n + 1} of {len(readers.networks)}, turn {i + 1} of {len(turns)} ", end="", file=sys.stderr)

    for (_, row), (read, _, votes) in zip(
        turns, readers.read([job.evidence(t) for t, _ in turns], on=progress), strict=True
    ):
        row |= {"read": read, "agreement": round(agreement(votes), 3)}
    return rows


def report(rows: list[dict]) -> str:
    seen = [r for r in rows if r["seen"]]
    for r in seen:
        said, read = words(r["said"]), words(r["read"])
        r["n"], r["m"], r["ok"] = len(said), len(read), right(said, read)
    n, ok = sum(r["n"] for r in seen), sum(r["ok"] for r in seen)
    out = [
        f"{len(rows)} subtitles or turns, {len(seen)} with a visible speaker: {ok} of {n} words right ({ok / n:.0%}).",
        "",
    ]
    out += ["| Agreement | Turns | Words read | Right |", "| --- | ---: | ---: | ---: |"]
    for lo, hi, name in BANDS:
        band = [r for r in seen if lo <= r["agreement"] < hi]
        m, k = sum(r["m"] for r in band), sum(r["ok"] for r in band)
        out.append(f"| {name} | {len(band)} | {m} | {k} ({k / max(m, 1):.0%}) |")
    out += [
        "",
        "| Time | Actually said | Read from the lips | Agreement | Right | Mouth |",
        "| ---: | --- | --- | ---: | ---: | ---: |",
    ]
    for r in sorted(seen, key=lambda r: -r["agreement"]):
        at = f"{int(r['at'] // 60)}:{int(r['at'] % 60):02d}"
        out.append(
            f"| {at} | {r['said']} | {r['read'] or '(nothing)'} | {r['agreement']:.0%} | {r['ok']} of {r['n']} | {r['mouth_px']} px |"
        )
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", help="VIDEO SUBTITLES, or with --report the .json files to combine")
    p.add_argument("--range", default="0-180", help="seconds, at most 180 per run")
    p.add_argument("--networks", type=int, default=0, help="how many vote, 1 to 4 (default: all downloaded)")
    p.add_argument("--out", help="save the raw rows as .json")
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    if a.report:
        rows = [r for f in a.files for r in json.loads(Path(f).read_text("utf-8"))]
    else:
        rows = measure(a.files[0], Path(a.files[1]), *map(float, a.range.split("-")), a.networks)
        if a.out:
            Path(a.out).write_text(json.dumps(rows, indent=1) + "\n", "utf-8")
    print(report(rows))


if __name__ == "__main__":
    main()
