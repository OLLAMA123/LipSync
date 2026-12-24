"""Video in, video out. Everything goes through ffmpeg so timing stays exact."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np


class MediaError(RuntimeError):
    """A problem with the input the user can act on."""


def cache_dir() -> Path:
    root = os.environ.get("LIPREADING_CACHE")
    if not root:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
        root = os.path.join(base, "lipreading-mcp")
    path = Path(root)
    path.mkdir(parents=True, exist_ok=True)
    return path


@lru_cache(1)
def ffmpeg() -> str:
    """System ffmpeg when present, otherwise the binary bundled by imageio-ffmpeg."""
    found = os.environ.get("FFMPEG_BINARY") or shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


@dataclass
class Info:
    path: str
    width: int
    height: int
    fps: float
    duration: float
    audio: bool

    def dict(self) -> dict:
        return asdict(self)


def probe(path: str | Path) -> Info:
    path = str(path)
    if not os.path.isfile(path):
        raise MediaError(f"No such file: {path}")
    text = subprocess.run(
        [ffmpeg(), "-hide_banner", "-i", path], capture_output=True, text=True, errors="replace"
    ).stderr
    video = next((ln for ln in text.splitlines() if re.search(r"Stream #.*Video:", ln)), None)
    size = re.search(r"[ ,](\d{2,5})x(\d{2,5})", video or "")
    if not video or not size:
        raise MediaError(f"No readable video stream in {path}")
    w, h = int(size[1]), int(size[2])
    rate = re.search(r"([\d.]+) fps", video) or re.search(r"([\d.]+) tbr", video)
    fps = float(rate[1]) if rate else 25.0
    if not 1 <= fps <= 240:
        fps = 25.0
    turn = re.search(r"rotation of (-?[\d.]+) degrees", text)
    if turn and round(abs(float(turn[1]))) % 180 == 90:  # phone footage; ffmpeg auto-rotates
        w, h = h, w
    dur = re.search(r"Duration: (\d+):(\d+):([\d.]+)", text)
    seconds = int(dur[1]) * 3600 + int(dur[2]) * 60 + float(dur[3]) if dur else 0.0
    return Info(path, w, h, fps, seconds, bool(re.search(r"Stream #.*Audio:", text)))


def frames(
    path: str, fps: float, size: tuple[int, int], start: float = 0.0, duration: float | None = None
) -> Iterator[np.ndarray]:
    """Decode to constant-rate BGR frames, so frame i is always at start + i / fps."""
    w, h = size
    cmd = [ffmpeg(), "-v", "error", "-nostdin"]
    if start > 0:
        cmd += ["-ss", f"{start:.4f}"]
    cmd += ["-i", path]
    if duration is not None:
        cmd += ["-t", f"{duration:.4f}"]
    cmd += ["-an", "-sn", "-vf", f"fps={fps:.6f},scale={w}:{h}:flags=lanczos"]
    cmd += ["-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    n = w * h * 3
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=n * 2) as proc:
        try:
            while True:
                buf = proc.stdout.read(n)
                if len(buf) < n:
                    break
                yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        finally:
            proc.kill()


class Writer:
    """Encode BGR frames to H.264 (or GIF), muxing the original audio back in."""

    def __init__(
        self,
        out: str | Path,
        size: tuple[int, int],
        fps: float,
        audio_from: str | None = None,
        start: float = 0.0,
        duration: float | None = None,
    ):
        self.out = Path(out)
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = self.out.with_name(f".{self.out.stem}.partial{self.out.suffix}")
        w, h = size
        cmd = [ffmpeg(), "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24"]
        cmd += ["-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-"]
        if self.out.suffix.lower() == ".gif":
            cmd += ["-vf", "split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4"]
        else:
            if audio_from:
                if start > 0:
                    cmd += ["-ss", f"{start:.4f}"]
                if duration is not None:
                    cmd += ["-t", f"{duration:.4f}"]
                cmd += ["-i", audio_from, "-map", "0:v", "-map", "1:a:0?", "-c:a", "aac", "-b:a", "192k"]
            cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p"]
            cmd += ["-movflags", "+faststart"]
        self.err = tempfile.TemporaryFile()  # noqa: SIM115
        self.proc = subprocess.Popen([*cmd, str(self.tmp)], stdin=subprocess.PIPE, stderr=self.err)

    def write(self, frame: np.ndarray) -> None:
        try:
            self.proc.stdin.write(memoryview(np.ascontiguousarray(frame)))
        except BrokenPipeError:
            self._fail()

    def _fail(self) -> None:
        self.proc.wait()
        self.err.seek(0)
        message = self.err.read().decode(errors="replace").strip()[-400:]
        self.tmp.unlink(missing_ok=True)
        raise MediaError(f"ffmpeg could not write {self.out.name}: {message}")

    def __enter__(self) -> Writer:
        return self

    def __exit__(self, kind, *_) -> None:
        self.proc.stdin.close()
        if kind:
            self.proc.kill()
            self.proc.wait()
            self.tmp.unlink(missing_ok=True)
            return
        if self.proc.wait():
            self._fail()
        os.replace(self.tmp, self.out)
        self.err.close()


def resolve(video: str) -> str:
    """Local path or URL -> local path. Links are fetched with yt-dlp, best quality up to 1080p."""
    if not re.match(r"https?://", video):
        path = os.path.abspath(os.path.expanduser(video))
        if not os.path.isfile(path):
            raise MediaError(f"No such file: {path}")
        return path
    folder = cache_dir() / "downloads"
    folder.mkdir(exist_ok=True)
    key = hashlib.sha256(video.encode()).hexdigest()[:12]
    done = [p for p in folder.glob(f"{key}.*") if p.suffix not in (".part", ".ytdl")]
    if done:
        return str(done[0])
    import yt_dlp

    options = {
        # Lips need pixels: take real resolution over file size, but nothing above 1080p.
        "format": "bv*[height<=1080]+ba/b[height<=1080]/b",
        "outtmpl": str(folder / f"{key}.%(ext)s"),
        "merge_output_format": "mp4",
        "ffmpeg_location": ffmpeg(),
        "noplaylist": True,
        "js_runtimes": {"deno": {}, "node": {}, "bun": {}},
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "logger": _Quiet(),
    }
    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(video)
            path = ydl.prepare_filename(info)
    except yt_dlp.utils.DownloadError as e:
        raise MediaError(_why(str(e))) from e
    if os.path.isfile(path):
        return path
    done = [p for p in folder.glob(f"{key}.*") if p.suffix not in (".part", ".ytdl")]
    if not done:
        raise MediaError("The download finished but produced no file.")
    return str(done[0])


def _why(error: str) -> str:
    """yt-dlp's errors run long and suggest its own flags. Say what the user can do instead."""
    ask = "Ask the user to download the video and give you the file."
    if re.search(r"not a bot|sign in|log ?in|cookies|private video", error, re.I):
        return f"The site wants a signed-in visitor before it hands over this video. {ask}"
    if re.search(r"proxy|tunnel|name resolution|getaddrinfo|network is unreachable", error, re.I):
        return f"This machine's network does not let me reach the site. {ask}"
    return f"Could not download that link. {ask} Details: {error.removeprefix('ERROR: ')[:160]}"


class _Quiet:
    """stdout belongs to the MCP protocol, so yt-dlp must never print."""

    def debug(self, _): ...
    def warning(self, _): ...
    def error(self, _): ...
