"""Find every face, lock 478 landmarks on it, and follow it until the shot changes.

Wide shots are the hard case: a mouth can be 30 px across. So detection runs on the full
frame plus overlapping tiles, and landmarks run on a crop around each face taken from the
original pixels, never on a shrunken frame.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .media import Info, MediaError, cache_dir, frames

LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
LIPS_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
        152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]  # fmt: skip

_BASE = "https://storage.googleapis.com/mediapipe-models/"
_MODELS = {
    "detector": (
        "face_detector/blaze_face_full_range/float16/1/blaze_face_full_range.tflite",
        "3698b18f063835bc609069ef052228fbe86d9c9a6dc8dcb7c7c2d69aed2b181b",
    ),
    "landmarker": (
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    ),
}


def model_path(name: str) -> Path:
    """Download a MediaPipe model once and check it against a pinned hash."""
    url, digest = _MODELS[name]
    path = cache_dir() / "models" / url.rsplit("/", 1)[1]
    if path.is_file():
        return path
    path.parent.mkdir(exist_ok=True)
    try:
        with urllib.request.urlopen(_BASE + url, timeout=60) as r:
            data = r.read()
    except OSError as e:
        raise MediaError(f"Could not download the face model ({e}). Check your connection and retry.") from e
    if hashlib.sha256(data).hexdigest() != digest:
        raise MediaError(f"Checksum mismatch for {path.name}; refusing to load it.")
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return path


@dataclass(eq=False)
class Track:
    """One person inside one shot. Frame indices are on the analysis clock."""

    first: int
    points: list[np.ndarray] = field(default_factory=list)  # (478, 2) in source pixels
    shapes: list[np.ndarray] = field(default_factory=list)  # 52 blendshape scores
    missed: int = 0
    label: str = "?"
    covers: Track | None = None  # the other person whose place this face took

    @property
    def box(self) -> np.ndarray:
        p = self.points[-1]
        return np.concatenate([p.min(0), p.max(0)])


@dataclass(eq=False)
class Person:
    """A finished track as dense arrays."""

    label: str
    first: int
    points: np.ndarray  # (n, 478, 2)
    shapes: np.ndarray  # (n, 52)
    again: str = ""  # label of the earlier track this one continues, after a short dropout

    @property
    def last(self) -> int:
        return self.first + len(self.points) - 1

    @property
    def face_height(self) -> float:
        p = self.points
        return float(np.median(np.linalg.norm(p[:, 10] - p[:, 152], axis=1)))

    @property
    def mouth_width(self) -> float:
        p = self.points
        return float(np.median(np.linalg.norm(p[:, 61] - p[:, 291], axis=1)))

    @property
    def yaw(self) -> float:
        """Rough head turn in degrees, 0 = facing the camera."""
        p = self.points
        left = np.linalg.norm(p[:, 1] - p[:, 234], axis=1)
        right = np.linalg.norm(p[:, 1] - p[:, 454], axis=1)
        return float(np.median(np.degrees(np.arcsin(np.clip((left - right) / (left + right + 1e-6), -1, 1)))))


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    lo, hi = np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:])
    inter = np.prod(np.clip(hi - lo, 0, None))
    return float(inter / (np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - inter + 1e-6))


class FaceEngine:
    def __init__(self) -> None:
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision

            self.mp = mp
            self.detector = vision.FaceDetector.create_from_options(
                vision.FaceDetectorOptions(
                    base_options=BaseOptions(model_asset_path=str(model_path("detector"))),
                    min_detection_confidence=0.5,
                )
            )
            self.landmarker = vision.FaceLandmarker.create_from_options(
                vision.FaceLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(model_path("landmarker"))),
                    output_face_blendshapes=True,
                    num_faces=1,
                    min_face_detection_confidence=0.3,
                    min_face_presence_confidence=0.3,
                )
            )
        except OSError as e:
            if "libEGL" in str(e) or "libGLES" in str(e) or "libGL" in str(e):
                raise MediaError(
                    "MediaPipe needs the system GL libraries: sudo apt-get install -y libegl1 libgles2"
                ) from e
            raise

    def close(self) -> None:
        self.detector.close()
        self.landmarker.close()

    def _image(self, rgb: np.ndarray):
        return self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

    def detect(self, rgb: np.ndarray, tiles: bool) -> list[np.ndarray]:
        h, w = rgb.shape[:2]
        regions = [(0, 0, w, h)]
        if tiles and max(w, h) > 480:
            side = int(min(h, w) * 0.62)
            xs = np.linspace(0, w - side, max(2, round(w / side * 1.4))).astype(int)
            ys = np.linspace(0, h - side, max(2, round(h / side * 1.4))).astype(int)
            regions += [(x, y, x + side, y + side) for y in ys for x in xs]
        found: list[tuple[float, np.ndarray]] = []
        for x0, y0, x1, y1 in regions:
            for d in self.detector.detect(self._image(rgb[y0:y1, x0:x1])).detections:
                b = d.bounding_box
                box = np.array([b.origin_x, b.origin_y, b.origin_x + b.width, b.origin_y + b.height], float)
                found.append((d.categories[0].score, box + [x0, y0, x0, y0]))
        keep: list[np.ndarray] = []
        for _, box in sorted(found, key=lambda f: -f[0]):
            if all(_iou(box, k) < 0.3 for k in keep):
                keep.append(box)
        return keep

    def landmarks(self, rgb: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """478 points for the face in `box`, measured on a square crop of original pixels."""
        center, side = (box[:2] + box[2:]) / 2, float(max(box[2:] - box[:2])) * 1.7
        out = int(np.clip(side, 256, 640))
        m = np.array(
            [[out / side, 0, out / 2 - center[0] * out / side], [0, out / side, out / 2 - center[1] * out / side]]
        )
        crop = cv2.warpAffine(rgb, m, (out, out), flags=cv2.INTER_LINEAR if side > out else cv2.INTER_CUBIC)
        r = self.landmarker.detect(self._image(crop))
        if not r.face_landmarks:
            return None
        pts = np.array([(p.x, p.y) for p in r.face_landmarks[0]], np.float32) * out
        pts = (pts - out / 2) * side / out + center
        return pts.astype(np.float32), np.array([b.score for b in r.face_blendshapes[0]], np.float32)


def analysis_fps(fps: float) -> float:
    """Lips are fast but not 60 fps fast; halve high-rate sources."""
    while fps > 31:
        fps /= 2
    return fps


def track(
    info: Info,
    start: float,
    duration: float,
    max_people: int = 6,
    progress: Callable[[float], None] = lambda _: None,
) -> tuple[list[Person], list[int], float]:
    """Returns people (left to right within each shot), cut frame indices, and the analysis fps."""
    fps = analysis_fps(info.fps)
    engine = FaceEngine()
    live: list[Track] = []
    done: list[Track] = []
    cuts: list[int] = [0]
    prev = None
    total = max(1, int(duration * fps))
    try:
        i = -1
        for i, bgr in enumerate(frames(info.path, fps, (info.width, info.height), start, duration)):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            thumb = cv2.resize(bgr, (48, 27), interpolation=cv2.INTER_AREA).astype(np.float32)
            cut = prev is not None and _is_cut(prev, thumb) and i - cuts[-1] > 3
            prev = thumb
            if cut:
                cuts.append(i)
                done += live
                live = []
            for t in list(live):
                hit = engine.landmarks(rgb, t.box)
                if hit and not t.missed and _is_someone_else(t.points, hit[0]):
                    hidden = round(fps * 0.15)  # already half covered, so the lips there are not theirs
                    del t.points[-hidden:], t.shapes[-hidden:]
                    done += [t] * bool(t.points)
                    live[live.index(t)] = Track(i, [hit[0]], [hit[1]], covers=t)
                elif hit and _plausible(t.points[-1], hit[0]):
                    if t.missed:  # bridge short dropouts with a straight line
                        a, b = t.points[-1], hit[0]
                        sa, sb = t.shapes[-1], hit[1]
                        for k in range(1, t.missed + 1):
                            f = k / (t.missed + 1)
                            t.points.append(a + (b - a) * f)
                            t.shapes.append(sa + (sb - sa) * f)
                        t.missed = 0
                    t.points.append(hit[0])
                    t.shapes.append(hit[1])
                else:
                    t.missed += 1
            for t in [t for t in live if t.missed > fps * 0.4]:
                live.remove(t)
                done.append(t)
            since = i - cuts[-1]
            if since % max(1, round(fps / 3)) == 0:
                for box in engine.detect(rgb, tiles=since % max(1, round(fps)) == 0):
                    if len(live) >= max_people:
                        break
                    if any(_iou(box, t.box) > 0.15 for t in live):
                        continue
                    hit = engine.landmarks(rgb, box)
                    if hit and all(_iou(_bounds(hit[0]), t.box) < 0.3 for t in live):
                        live.append(Track(i, [hit[0]], [hit[1]]))
            if i % 10 == 0:
                progress(min(1.0, i / total))
        done += live
        if i < 0:
            raise MediaError("No frames in that time range.")
    finally:
        engine.close()

    done = [t for t in done if len(t.points) >= fps * 0.4]
    shot = lambda t: sum(c <= t.first for c in cuts)  # noqa: E731
    done.sort(key=lambda t: (shot(t), float(np.median([p[:, 0].mean() for p in t.points]))))
    made = {id(t): Person("", t.first, np.stack(t.points), np.stack(t.shapes)) for t in done}
    strangers = {id(made[id(t)]): made.get(id(t.covers)) for t in done if t.covers}
    people = [p for p in made.values() if p.mouth_width >= 8]  # smaller is a false detection or hopeless
    for n, p in enumerate(people):
        p.label = _name(n)
    _reconnect(people, cuts, fps, strangers)
    return people, cuts, fps


def _reconnect(
    people: list[Person], cuts: list[int], fps: float, strangers: dict[int, Person | None] | None = None
) -> None:
    """Someone who looked away and came back in the same shot is the same person."""
    shot = lambda i: sum(c <= i for c in cuts)  # noqa: E731
    for p in people:
        best = None
        for q in people:
            wait = p.first - q.last
            if (
                q is p
                or q is (strangers or {}).get(id(p))
                or wait <= 0
                or wait > fps * 10
                or shot(p.first) != shot(q.first)
            ):
                continue
            size = q.face_height
            far = float(np.linalg.norm(p.points[0].mean(0) - q.points[-1].mean(0))) / size
            if far < 1.2 and 0.6 < p.face_height / size < 1.7 and (best is None or wait < best[0]):
                best = (wait, q)
        if best:
            p.again = best[1].again or best[1].label


def _bounds(p: np.ndarray) -> np.ndarray:
    return np.concatenate([p.min(0), p.max(0)])


def _name(n: int) -> str:
    return chr(65 + n) if n < 26 else f"P{n + 1}"


def _plausible(a: np.ndarray, b: np.ndarray) -> bool:
    """Reject a landmark jump onto a neighbouring face."""
    ha, hb = np.ptp(a[:, 1]), np.ptp(b[:, 1])
    return bool(np.linalg.norm(a.mean(0) - b.mean(0)) < 0.6 * ha and 0.55 < hb / (ha + 1e-6) < 1.8)


# Points that stay put while someone talks: eyes, nose, forehead, chin, cheeks
_STILL = [33, 263, 133, 362, 1, 168, 6, 10, 152, 234, 454, 127, 356]


def _is_someone_else(track: list[np.ndarray], new: np.ndarray) -> bool:
    """A face that passes in front takes over the box. It leaps and has other proportions in the same frame.

    A fast head turn changes the proportions without the leap, a camera shake leaps without changing them.
    """
    old = track[-1]
    height = float(np.ptp(old[:, 1])) + 1e-6
    n = min(3, len(track) - 1)
    drift = (old.mean(0) - track[-1 - n].mean(0)) / max(n, 1)
    if np.linalg.norm(new.mean(0) - old.mean(0) - drift) < 0.15 * height:
        return False
    a, b = old[_STILL] - old[_STILL].mean(0), new[_STILL] - new[_STILL].mean(0)
    u, s, v = np.linalg.svd(a.T @ b)
    fitted = a @ (u @ v) * (s.sum() / (a**2).sum())
    return float(np.linalg.norm(fitted - b, axis=1).mean()) > 0.06 * height


def _is_cut(a: np.ndarray, b: np.ndarray) -> bool:
    diff = float(np.abs(a - b).mean())
    if diff < 18:
        return False
    # A flash or fast pan changes pixels too; a cut also changes the colour distribution.
    ha, hb = (np.concatenate([np.histogram(x[..., c], 16, (0, 256))[0] for c in range(3)]) for x in (a, b))
    return float(np.minimum(ha, hb).sum() / ha.sum()) < 0.72 or diff > 45
