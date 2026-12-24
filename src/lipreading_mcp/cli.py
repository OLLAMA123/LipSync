"""Command line: serve the MCP server, register it with a client, or lip-read without one."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from . import __version__

CLIENTS = ("claude", "codex", "gemini", "vscode", "cursor", "windsurf", "claude-desktop")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lipreading-mcp", description="AI lip reading for video, as an MCP server.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", metavar="command")
    c = sub.add_parser("serve", help="run the MCP server (default)")
    c.add_argument("--http", action="store_true", help="streamable HTTP on localhost instead of stdio")
    c.add_argument("--port", type=int, default=8765)
    c = sub.add_parser("install", help="add this server to an AI client")
    c.add_argument("client", nargs="?", choices=CLIENTS, help="leave out to print the config for any client")
    c = sub.add_parser("setup", help="download the models now instead of on first use")
    c.add_argument("--readers", default="a,b", help="which lip-reading networks: a, or a,b for two that vote (default)")
    sub.add_parser("doctor", help="check that everything works")
    c = sub.add_parser("run", help="lip-read one video without an AI client")
    c.add_argument("video", help="file or link")
    c.add_argument("-o", "--out")
    c.add_argument("--start", type=float, default=0)
    c.add_argument("--duration", type=float, default=0)
    c.add_argument("--theme", default="clean", choices=("clean", "glass", "neon", "comic", "caption"))
    c.add_argument("--text", type=json.loads, help='your own words per turn, e.g. \'{"A1": "hello there"}\'')
    c.add_argument("--names", type=json.loads, help='\'{"A": "Sam"}\'')
    c.add_argument("--also", nargs="*", choices=("srt", "vtt", "json", "txt", "gif"))
    c.add_argument("--no-label", action="store_true", help="leave out the small AI note")
    a = ap.parse_args(argv)
    try:
        return {"install": _install, "setup": _setup, "doctor": _doctor, "run": _video}.get(a.cmd, _serve)(a)
    except KeyboardInterrupt:
        return 130
    except Exception as e:
        from .media import MediaError

        if isinstance(e, (MediaError, ValueError)):
            print(f"error: {e}", file=sys.stderr)
            return 1
        raise


def _serve(a: argparse.Namespace) -> int:
    from .server import mcp

    if getattr(a, "http", False):
        mcp.run("streamable-http", host="127.0.0.1", port=a.port)
        return 0
    # stdout carries the protocol. Native libraries log there too, so give them stderr.
    real = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = os.fdopen(real, "w", encoding="utf-8")
    mcp.run("stdio")
    return 0


def _command() -> list[str]:
    """How a client should start this server: an absolute path, since GUI apps have no PATH."""
    exe = shutil.which("lipreading-mcp") or shutil.which(sys.argv[0])
    return [str(Path(exe).absolute())] if exe else [sys.executable, "-m", "lipreading_mcp"]


def _config_file(client: str) -> Path:
    home = Path.home()
    if client == "cursor":
        return home / ".cursor" / "mcp.json"
    if client == "windsurf":
        return home / ".codeium" / "windsurf" / "mcp_config.json"
    folder = {
        "Darwin": home / "Library" / "Application Support",
        "Windows": Path(os.environ.get("APPDATA", home / "AppData" / "Roaming")),
    }.get(platform.system(), home / ".config")
    return folder / "Claude" / "claude_desktop_config.json"


def _install(a: argparse.Namespace) -> int:
    cmd = _command()
    entry = {"command": cmd[0], "args": cmd[1:]}
    generic = json.dumps({"mcpServers": {"lipreading": entry}}, indent=2)
    tools = {
        "claude": ["claude", "mcp", "add", "--scope", "user", "lipreading", "--", *cmd],
        "codex": ["codex", "mcp", "add", "lipreading", "--", *cmd],
        "gemini": ["gemini", "mcp", "add", "--scope", "user", "lipreading", *cmd],
        "vscode": ["code", "--add-mcp", json.dumps({"name": "lipreading", **entry})],
    }
    if a.client is None:
        print(
            f"Pick a client: lipreading-mcp install {{{','.join(CLIENTS)}}}\n\nOr paste this into any MCP client:\n{generic}"
        )
        return 0
    if a.client in tools:
        line = tools[a.client]
        exe = shutil.which(line[0])
        if not exe:
            print(f"`{line[0]}` is not on your PATH. Any MCP client accepts this:\n{generic}", file=sys.stderr)
            return 1
        return subprocess.run([exe, *line[1:]]).returncode
    path = _config_file(a.client)
    config = {}
    if path.is_file() and path.read_text("utf-8").strip():
        try:
            config = json.loads(path.read_text("utf-8"))
        except ValueError:
            print(f"{path} is not plain JSON, so it was left alone. Add this yourself:\n{generic}", file=sys.stderr)
            return 1
        shutil.copy2(path, path.with_suffix(".json.bak"))
    config.setdefault("mcpServers", {})["lipreading"] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2) + "\n", "utf-8")
    print(f"Added to {path}. Restart {a.client} to load it.")
    return 0


def _setup(a: argparse.Namespace) -> int:
    from .faces import model_path
    from .media import MediaError
    from .readers import autoavsr

    for name in ("detector", "landmarker"):
        print(f"face model: {model_path(name)}")
    if not autoavsr.installed():
        print(
            "Lip-reading networks are not installed, so your AI model reads on its own.\nAdd them with the [reader] extra (see README)."
        )
        return 0
    want = [n for n in ("a", "b") if n in a.readers.lower()]
    for name in ["lm", *want]:
        try:
            autoavsr.fetch(name, lambda s: print(f"\r{s}   ", end="", file=sys.stderr, flush=True))
        except MediaError as e:
            if name != "b":
                raise
            print(f"\nskipped the second network, the first one works without it: {e}", file=sys.stderr)
            continue
        print(f"\r{autoavsr.CHECKPOINTS[name][0]}: ready" + " " * 40)
    return 0


def _doctor(_: argparse.Namespace) -> int:
    from .faces import FaceEngine
    from .media import MediaError, cache_dir, ffmpeg
    from .readers import autoavsr

    ok = True
    print(f"lipreading-mcp {__version__}, Python {platform.python_version()}, {platform.system()} {platform.machine()}")
    print(f"cache       {cache_dir()}")
    print(f"ffmpeg      {ffmpeg()}")
    try:
        FaceEngine().close()
        print("face model  ok")
    except (MediaError, OSError) as e:
        ok = False
        print(f"face model  FAILED: {e}")
    if not autoavsr.installed():
        print("reader      not installed (optional; the AI model reads the strips itself)")
    else:
        for n in ("a", "b", "lm"):
            print(f"reader      {autoavsr.CHECKPOINTS[n][0]}: {'ready' if autoavsr.ready(n) else 'not downloaded'}")
    return 0 if ok else 1


def _video(a: argparse.Namespace) -> int:
    from . import jobs
    from .media import resolve

    def wait(t: jobs.Task) -> None:
        while not t.finished.wait(0.5):
            print(f"\r{t.status()}      ", end="", file=sys.stderr, flush=True)
        print("\r" + " " * 70 + "\r", end="", file=sys.stderr)
        if t.error:
            raise t.error

    job, t = jobs.open_job(resolve(a.video), a.video, a.start, a.duration)
    if t:
        wait(t)
    for turn in job.turns:
        print(
            f"{turn.id} {turn.start:.2f}-{turn.end:.2f} {(a.text or {}).get(turn.id) or jobs.draft_text(turn) or '(not read)'}"
        )
    if not a.text and not any(turn.draft for turn in job.turns):
        print(
            "error: nothing was read. Install the lip-reading networks (the [reader] extra, then `lipreading-mcp setup`), "
            "pass --text, or let an AI client read the lips.",
            file=sys.stderr,
        )
        return 1
    t = jobs.render(job, a.text, a.out, theme=a.theme, names=a.names, label=not a.no_label, also=a.also)
    wait(t)
    print(*t.result, sep="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
