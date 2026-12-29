"""A simulated broadcast camera. Every true position is known, in metres."""
import cv2
import numpy as np

from cornertracker.detect import Detection
from cornertracker.pitch import LINES, MARKS

W, H, PPM = 1280, 720, 14
CAM = np.array([42.0, -58.0, 17.0])
SHIRT = {"A": (235, 235, 240), "B": (30, 120, 235), "other": (60, 50, 40)}


def camera(look=(9.0, -4.0), f=2300.0):
    fwd = np.array([*look, 0.0]) - CAM
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    R = np.stack([right, np.cross(fwd, right), fwd])
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    return K @ np.c_[R, -R @ CAM]


def project(P, xyz):
    q = np.c_[np.atleast_2d(xyz).astype(float), np.ones(len(np.atleast_2d(xyz)))] @ P.T
    return q[:, :2] / q[:, 2:]


def clicks(P, names=None, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for k in names or MARKS:
        u, v = project(P, [(*MARKS[k], 0)])[0]
        if 0 <= u < W and 0 <= v < H:
            out[k] = tuple(np.array([u, v]) + rng.normal(0, noise, 2))
    return out


def _textures():
    rng = np.random.default_rng(1)
    g = np.zeros((70 * PPM, 100 * PPM, 3), np.uint8)
    g[:] = (60, 135, 95)
    for i in range(0, 70, 10):
        g[i * PPM:(i + 5) * PPM] = (55, 150, 110)
    n = cv2.resize(rng.integers(0, 26, (350, 500), np.uint8), (g.shape[1], g.shape[0]))
    g = cv2.subtract(g, cv2.merge([n, n, n]))
    for l in LINES:
        p = np.int32(np.c_[l[:, 1] + 50, l[:, 0] + 8] * PPM)
        cv2.polylines(g, [p], False, (240, 240, 240), 2, cv2.LINE_AA)
    crowd = cv2.resize(rng.integers(20, 210, (90, 500, 3), np.uint8), (100 * PPM, 18 * PPM),
                       interpolation=cv2.INTER_NEAREST)
    return g, crowd


GROUND, CROWD = _textures()


def _paint(img, tex, M):
    out = cv2.warpPerspective(tex, M, (W, H), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full(tex.shape[:2], 255, np.uint8), M, (W, H), flags=cv2.INTER_NEAREST)
    img[mask > 0] = out[mask > 0]


def render(P, players=()):
    """`players` holds (x, y, team). Returns the frame and one box per player."""
    img = np.full((H, W, 3), 25, np.uint8)
    s = 1 / PPM
    # texture pixel -> metres on the ground, then on a wall behind the goal
    _paint(img, GROUND, P @ np.array([[0, s, -8], [s, 0, -50], [0, 0, 0], [0, 0, 1.0]]))
    _paint(img, CROWD, P @ np.array([[0, 0, -8], [s, 0, -50], [0, -s, 18], [0, 0, 1.0]]))
    boxes = []
    for x, y, team in sorted(players, key=lambda p: p[1], reverse=True):  # far to near
        (u, v), (_, top) = project(P, [(x, y, 0), (x, y, 1.82)])
        h = v - top; w = h * .38
        a, b = (int(u - w / 2), int(top)), (int(u + w / 2), int(v))
        cv2.rectangle(img, (a[0], int(top + .14 * h)), (b[0], int(top + .52 * h)), SHIRT[team], -1)
        cv2.rectangle(img, (int(u - w * .3), int(top + .52 * h)), (int(u + w * .3), b[1]), (40, 40, 40), -1)
        cv2.circle(img, (int(u), int(top + .07 * h)), int(.07 * h), (110, 140, 190), -1)
        boxes.append(((u - w / 2, top, u + w / 2, v), (x, y, team)))
    return img, boxes


class FakeDetector:
    """Stands in for the neural net: true boxes with jitter, misses and false alarms."""

    def __init__(self, scenes, miss=.12, jitter=2.0, seed=0):
        self.scenes, self.i = scenes, 0
        self.miss, self.jitter = miss, jitter
        self.rng = np.random.default_rng(seed)

    def ball(self, img):
        return 0.0, 0.0, 0.0

    def __call__(self, frame, pitch=None, min_score=.25, near=None):
        boxes, r = self.scenes[self.i], self.rng
        first = self.i == 0
        self.i += 1
        out = []
        for b, _ in boxes:
            if not first and r.random() < self.miss:
                continue
            out.append(Detection(tuple(np.array(b) + r.normal(0, self.jitter, 4)), float(r.uniform(.3, .95))))
        if r.random() < .3:
            u, v = r.uniform([300, 300], [900, 600])
            out.append(Detection((u, v - 60, u + 24, v), .3))
        return out


STARTS = [(11.0, -2.0, "A"), (11.5, 1.0, "A"), (12.0, 4.0, "A"), (9.0, 6.5, "A"), (16.0, -3.0, "A"),
          (9.5, -3.5, "B"), (9.0, 0.0, "B"), (9.5, 3.0, "B"), (7.0, 6.0, "B"), (4.0, -5.0, "B"),
          (.6, .3, "other"), (17.5, 3.5, "other")]
ENDS = [(4.5, -4.5), (5.5, .5), (5.5, 5.5), (5.0, 8.0), (13.0, -1.5),
        (5.8, -6.2), (6.8, -1.3), (7.0, 4.2), (3.5, 7.0), (3.5, -3.0),
        (1.0, -.8), (17.0, 2.5)]


def scene(seconds=2.4, fps=8, pan=(5.0, 3.0), zoom=1.12):
    """Players run from STARTS to ENDS while the camera pans and zooms."""
    n = int(seconds * fps) + 1
    for i in range(n):
        a = i / (n - 1)
        e = a * a * (3 - 2 * a)
        P = camera((9 - pan[0] * a, -4 + pan[1] * a), 2300 * (1 + (zoom - 1) * a))
        ps = [(x + (p - x) * e, y + (q - y) * e, t) for (x, y, t), (p, q) in zip(STARTS, ENDS)]
        yield (i / fps, P, ps, *render(P, ps))
