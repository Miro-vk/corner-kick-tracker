"""Turn whatever was uploaded into something the rest can rely on.

Phone recordings arrive rotated, with black bars and an uneven frame rate, in
formats many browsers cannot play. This keeps every frame with its true time
for analysis, and writes a small steady copy for the page to play.
"""
from __future__ import annotations

import json
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

MAX_SECONDS, MAX_FPS, MAX_WIDTH, PLAY_WIDTH, PLAY_FPS = 20, 30, 1920, 960, 30


def bars(frames) -> tuple[int, int, int, int]:
    """The part of the picture inside any black bars, as (x0, y0, x1, y1)."""
    top = np.max([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames], axis=0)
    h, w = top.shape
    out = []
    for frac in ((top > 28).mean(0), (top > 28).mean(1)):
        # A small logo may sit in a bar, so a few bright pixels do not count.
        on = np.flatnonzero(frac > .3)
        out.append((int(on[0]), int(on[-1]) + 1) if len(on) else (0, len(frac)))
    (x0, x1), (y0, y1) = out
    if x0 + w - x1 < .02 * w:
        x0, x1 = 0, w
    if y0 + h - y1 < .02 * h:
        y0, y1 = 0, h
    if (x1 - x0) * (y1 - y0) < .3 * w * h:   # a dark scene, not bars
        return 0, 0, w, h
    # a soft edge or two belongs to the bar
    x0, x1 = (x0 + 2 if x0 else 0), (x1 - 2 if x1 < w else w)
    y0, y1 = (y0 + 2 if y0 else 0), (y1 - 2 if y1 < h else h)
    return x0, y0, x1, y1


def prepare(src: Path, stem: Path) -> dict:
    """Write stem.frames, stem.json and stem.webm. Raises ValueError if unreadable."""
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 < fps < 1000 else 25.0
    stamps, i = [], 0
    first = []
    while len(first) < 6:   # look at a few spread-out frames for the bars
        ok, img = cap.read()
        if not ok or i > 6 * fps:
            break
        if i % max(1, int(fps * .5)) == 0:
            first.append(img)
        i += 1
    if not first:
        raise ValueError("That file could not be read as a video.")
    x0, y0, x1, y1 = bars(first)
    k = min(1.0, MAX_WIDTH / (x1 - x0))
    size = (int((x1 - x0) * k) // 2 * 2, int((y1 - y0) * k) // 2 * 2)
    k2 = min(1.0, PLAY_WIDTH / size[0])
    play = (int(size[0] * k2) // 2 * 2, int(size[1] * k2) // 2 * 2)
    cap.release()
    cap = cv2.VideoCapture(str(src))
    film = cv2.VideoWriter(str(stem.with_suffix(".webm")), cv2.VideoWriter_fourcc(*"VP80"), PLAY_FPS, play)
    pen = ThreadPoolExecutor(1)      # encoding is the slow part, so do it alongside
    offsets, last, start, i, shown, small, cut = [0], None, None, 0, 0, None, False
    with stem.with_suffix(".frames").open("wb") as f:
        while cap.grab():
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if last is not None and t <= last:      # some files carry no usable times
                t = last + 1 / fps
            start = t if start is None else start
            i, prev, last = i + 1, last, t
            if stamps and t - start - stamps[-1] < 1 / MAX_FPS - .004:
                last = t
                continue
            if t - start > MAX_SECONDS:
                cut = True
                break
            ok, img = cap.retrieve()
            if not ok:
                break
            img = cv2.resize(img[y0:y1, x0:x1], size, interpolation=cv2.INTER_AREA)
            while small is not None and shown / PLAY_FPS < t - start - 1e-6:
                pen.submit(film.write, small); shown += 1
            small = cv2.resize(img, play, interpolation=cv2.INTER_AREA)
            buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
            f.write(buf)
            offsets.append(offsets[-1] + len(buf)); stamps.append(t - start)
    cap.release()
    if len(stamps) < 5:
        pen.shutdown(); film.release()
        raise ValueError("That clip is too short to use.")
    step = float(np.median(np.diff(stamps)))
    end = stamps[-1] + step
    while shown / PLAY_FPS < end - 1e-6:
        pen.submit(film.write, small); shown += 1
    pen.shutdown()
    film.release()
    info = {"times": stamps, "offsets": offsets, "fps": 1 / step, "seconds": end, "cut": cut,
            "width": size[0], "height": size[1]}
    stem.with_suffix(".json").write_text(json.dumps(info))
    return info


class Clip:
    """Frames by number, read from disk when needed so long clips fit in memory."""

    def __init__(self, stem: Path, keep=24):
        info = json.loads(stem.with_suffix(".json").read_text())
        self.path, self.times, self.offsets = stem.with_suffix(".frames"), info["times"], info["offsets"]
        self.fps, self.seconds, self.keep, self._cache = info["fps"], info["seconds"], keep, OrderedDict()

    def __len__(self):
        return len(self.times)

    def __getitem__(self, i):
        i = range(len(self))[int(i)]
        if i not in self._cache:
            self._cache[i] = cv2.imdecode(np.frombuffer(self.jpeg(i), np.uint8), cv2.IMREAD_COLOR)
            if len(self._cache) > self.keep:
                self._cache.popitem(last=False)
        self._cache.move_to_end(i)
        return self._cache[i]

    def jpeg(self, i) -> bytes:
        with self.path.open("rb") as f:
            f.seek(self.offsets[i])
            return f.read(self.offsets[i + 1] - self.offsets[i])

    def at(self, t) -> int:
        """The frame on screen at time t."""
        return int(np.clip(np.searchsorted(self.times, t + 1e-4, side="right") - 1, 0, len(self) - 1))
