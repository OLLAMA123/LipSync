import cv2
import numpy as np
import pytest

from lipreading_mcp.faces import LIPS_INNER, LIPS_OUTER, OVAL, Person
from lipreading_mcp.media import Writer, probe

FPS = 25.0


def talking_face(label="A", center=(320, 240), height=160, seconds=4.0, talk=(1.0, 3.0), first=0) -> Person:
    """A cartoon of landmarks: an oval face whose mouth opens and closes 4 times a second while talking."""
    n = int(seconds * FPS)
    pts = np.zeros((n, 478, 2), np.float32) + center
    ring = np.linspace(0, 2 * np.pi, len(OVAL), endpoint=False)
    pts[:, OVAL] = np.stack([np.sin(ring) * height * 0.37, -np.cos(ring) * height * 0.5], 1) + center
    t = np.arange(n) / FPS
    on = (t >= talk[0]) & (t < talk[1])
    gap = np.where(on, (np.sin(2 * np.pi * 4 * t) * 0.5 + 0.5) * 0.09, 0.0) * height
    mouth = np.array(center) + [0, height * 0.25]
    ring = np.linspace(0, 2 * np.pi, 20, endpoint=False)  # starts at the left corner, runs along the lower lip
    for ids, w, lip in ((LIPS_OUTER, 0.19, 0.04), (LIPS_INNER, 0.15, 0.0)):
        x, y = -np.cos(ring) * w * height, np.sin(ring)
        for i in range(n):
            pts[i, ids] = np.stack([x, y * (gap[i] / 2 + lip * height)], 1) + mouth
    pts[:, 1] = np.array(center) + [0, height * 0.05]
    eye = height * 0.16
    for ids, sign in (([33, 160, 158, 133, 153, 144], -1), ([362, 385, 387, 263, 373, 380], 1)):
        pts[:, ids] = np.array(center) + [sign * eye, -height * 0.12]
    pts[:, [98, 97, 2, 326, 327]] = np.array(center) + [0, height * 0.12]
    return Person(label, first, pts, np.zeros((n, 52), np.float32))


@pytest.fixture(autouse=True)
def cache(tmp_path_factory, monkeypatch):
    path = tmp_path_factory.mktemp("cache")
    monkeypatch.setenv("LIPREADING_CACHE", str(path))
    monkeypatch.setenv("LIPREADING_READERS", "off")
    return path


@pytest.fixture(scope="session")
def clip(tmp_path_factory):
    """Four seconds of moving noise at 640x480."""
    path = tmp_path_factory.mktemp("clip") / "clip.mp4"
    base = np.random.default_rng(0).integers(60, 200, (48, 64, 3), np.uint8)
    base = cv2.resize(base, (640, 480), interpolation=cv2.INTER_CUBIC)
    with Writer(path, (640, 480), FPS) as w:
        for i in range(100):
            w.write(np.roll(base, i, 1))
    return probe(path)
