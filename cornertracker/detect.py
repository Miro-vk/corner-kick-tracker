"""Step 3: find players.

Like the American football version, the detector runs at two resolutions (the
whole frame, then zoomed-in tiles over the penalty area) and the results are
merged with non-maximum suppression. The pitch map then throws out the crowd,
ball kids and photographers, because their feet are not on the pitch.
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .pitch import PitchMap

URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx"
SHA256 = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"
WEIGHTS = Path(__file__).resolve().parent.parent / "models" / "yolox_s.onnx"
SIZE = 640


@dataclass
class Detection:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2
    score: float

    @property
    def foot(self) -> tuple[float, float]:
        return ((self.box[0] + self.box[2]) / 2, self.box[3])


def download() -> Path:
    if WEIGHTS.exists():
        return WEIGHTS
    WEIGHTS.parent.mkdir(exist_ok=True)
    data = urllib.request.urlopen(URL, timeout=120).read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise RuntimeError("The model download is damaged. Try again.")
    WEIGHTS.write_bytes(data)
    return WEIGHTS


def _engine(path):
    """OpenVINO if it is installed (much faster on most CPUs), otherwise ONNX Runtime."""
    try:
        # OpenVINO reports usage to Google Analytics unless this module is missing.
        sys.modules.setdefault("openvino_telemetry", None)
        import openvino as ov
        net = ov.Core().compile_model(path, "CPU", {"PERFORMANCE_HINT": "LATENCY"})
        return (lambda x: net(x)[0]), "openvino"
    except Exception:
        import onnxruntime as ort
        net = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        name = net.get_inputs()[0].name
        return (lambda x: net.run(None, {name: x})[0]), "onnxruntime"


class Detector:
    def __init__(self, path: Path = WEIGHTS):
        if not Path(path).exists():
            raise FileNotFoundError(
                "The detection model is missing. Run: python -m cornertracker.detect"
            )
        self.net, self.engine = _engine(str(path))
        g = [np.stack(np.meshgrid(np.arange(SIZE // s), np.arange(SIZE // s)), -1).reshape(-1, 2)
             for s in (8, 16, 32)]
        self.grid = np.vstack(g)
        self.stride = np.concatenate([np.full(len(a), s) for a, s in zip(g, (8, 16, 32))])[:, None]

    def _raw(self, img: np.ndarray):
        h, w = img.shape[:2]
        r = SIZE / max(h, w)
        pad = np.full((SIZE, SIZE, 3), 114, np.uint8)
        small = cv2.resize(img, (round(w * r), round(h * r)),
                           interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
        pad[: small.shape[0], : small.shape[1]] = small
        blob = pad.transpose(2, 0, 1)[None].astype(np.float32)
        return self.net(blob)[0], r

    def _run(self, img: np.ndarray, min_score: float):
        out, r = self._raw(img)
        score = out[:, 4] * out[:, 5]  # objectness x "person"
        keep = score > min_score
        c = (out[keep, :2] + self.grid[keep]) * self.stride[keep] / r
        s = np.exp(out[keep, 2:4]) * self.stride[keep] / r
        return np.c_[c - s / 2, c + s / 2], score[keep]

    def ball(self, img: np.ndarray):
        """The likeliest ball in a small crop, as (u, v, score)."""
        out, r = self._raw(img)
        score = out[:, 4] * out[:, 5 + 32]  # objectness x "sports ball"
        i = int(score.argmax())
        u, v = (out[i, :2] + self.grid[i]) * self.stride[i, 0] / r
        return float(u), float(v), float(score[i])

    def __call__(self, frame, pitch: PitchMap | None = None, min_score=0.25, iou=0.55, near=None):
        """Search the penalty area, or with `near`, only around those boxes (much faster)."""
        h, w = frame.shape[:2]
        if near is not None and len(near):
            boxes, scores, tiles = np.zeros((0, 4)), np.zeros(0), _cover(near, w, h)
        else:
            boxes, scores = self._run(frame, min_score)
            tiles = _tiles(w, h, pitch)
        for x0, y0, x1, y1 in tiles:
            b, s = self._run(frame[y0:y1, x0:x1], min_score)
            # A box cut off by a tile edge is a partial player. The next tile,
            # or the full frame, sees the whole one.
            e = 3
            cut = ((b[:, 0] < e) & (x0 > 0)) | ((b[:, 1] < e) & (y0 > 0)) | \
                  ((b[:, 2] > x1 - x0 - e) & (x1 < w)) | ((b[:, 3] > y1 - y0 - e) & (y1 < h))
            boxes = np.vstack([boxes, b[~cut] + [x0, y0, x0, y0]])
            scores = np.r_[scores, s[~cut]]
        keep = nms(boxes, scores, iou)
        dets = [Detection(tuple(map(float, boxes[i])), float(scores[i])) for i in keep]
        return on_pitch(dets, pitch) if pitch else dets


def _cover(boxes, w, h):
    """A few square tiles that between them hold every box, chosen greedily."""
    b = np.asarray(boxes, float)
    tall = b[:, 3] - b[:, 1]
    # Big enough to hold several players, small enough that the smallest still
    # comes out about 40 px tall once the tile is resized for the network.
    size = int(np.clip(min(11 * np.median(tall), SIZE / 30 * tall.min()), 256, min(w, h)))
    pad = .35 * tall[:, None]
    b = np.c_[b[:, :2] - pad, b[:, 2:] + pad]
    b = np.clip(b, 0, [w, h, w, h])
    left, tiles = list(range(len(b))), []
    while left:
        best, held = None, []
        for i in left:
            for j in left:  # tile whose left edge fits box i and top edge fits box j
                x = min(max(b[i, 0], 0), w - size)
                y = min(max(b[j, 1], 0), h - size)
                q = b[left]
                ok = (q[:, 0] >= x - 1) & (q[:, 1] >= y - 1) & (q[:, 2] <= x + size + 1) & (q[:, 3] <= y + size + 1)
                got = [k for k, o in zip(left, ok) if o]
                if len(got) > len(held):
                    best, held = (x, y), got
        if not held:  # a box bigger than a tile
            i = left[0]
            c = (b[i, :2] + b[i, 2:]) / 2
            best, held = np.clip(c - size / 2, 0, [w - size, h - size]), [i]
        else:  # centre the tile on what it holds, to see a little beyond them
            q = b[held]
            c = (q[:, :2].min(0) + q[:, 2:].max(0)) / 2
            best = np.clip(c - size / 2, 0, [w - size, h - size])
        x, y = int(best[0]), int(best[1])
        tiles.append((x, y, x + size, y + size))
        left = [k for k in left if k not in held]
    return tiles


def _tiles(w, h, pitch):
    """Overlapping square tiles over the penalty area (or the frame if unmapped)."""
    size = int(min(max(w / 4.5, 320), w, h))
    x0, y0, x1, y1 = 0, 0, w, h
    if pitch is not None:
        g = np.array([(x, y) for x in np.linspace(0, 20, 9) for y in np.linspace(-24, 24, 17)])
        p = pitch.to_image(g)
        p = p[np.isfinite(p).all(1)]
        p = p[(p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)]
        if len(p):
            # Feet are on the grass but bodies stand up above it.
            x0, x1 = max(0, p[:, 0].min() - size * .1), min(w, p[:, 0].max() + size * .1)
            y0, y1 = max(0, p[:, 1].min() - size * .3), min(h, p[:, 1].max() + size * .1)
    def starts(a, b, limit):
        n = max(1, int(np.ceil((b - a - size) / (size * .65))) + 1)
        return sorted({int(np.clip(v, 0, limit - size)) for v in np.linspace(a, max(a, b - size), n)})
    return [(x, y, x + size, y + size) for y in starts(y0, y1, h) for x in starts(x0, x1, w)]


def nms(boxes, scores, iou) -> list[int]:
    order, keep = list(np.argsort(-scores)), []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order:
        i = order.pop(0)
        keep.append(int(i))
        if not order:
            break
        o = np.array(order)
        wh = np.minimum(boxes[i, 2:], boxes[o, 2:]) - np.maximum(boxes[i, :2], boxes[o, :2])
        inter = np.clip(wh, 0, None).prod(1)
        order = list(o[inter / (area[i] + area[o] - inter) <= iou])
    return keep


def on_pitch(dets, pitch: PitchMap, margin=0.7, depth=45.0, half_width=36.0):
    if not dets:
        return []
    xy = pitch.to_pitch([d.foot for d in dets])
    ok = (xy[:, 0] > -margin) & (xy[:, 0] < depth) & (np.abs(xy[:, 1]) < half_width)
    out, spots = [], []
    for d, p in sorted(((d, p) for d, p, k in zip(dets, xy, ok) if k), key=lambda q: -q[0].score):
        # Two overlapping boxes standing on the same spot are one player.
        if any(np.linalg.norm(p - q) < .5 and _iou(d.box, e.box) > .3 for q, e in zip(spots, out)):
            continue
        out.append(d); spots.append(p)
    return out


def _iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(w, 0) * max(h, 0)
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter)


if __name__ == "__main__":
    print("Model ready at", download())
