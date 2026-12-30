"""A trained model's first guess at where the pitch is. Optional.

The model (see training/) finds eleven points of the box. On its own it is a
metre or two out on close-up footage, and it can be sure and wrong. So its
answer is only a hint: autopitch slides it onto the painted lines and scores it
against them like any other guess.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from .pitch import MARKS

WEIGHTS = Path(__file__).resolve().parent.parent / "models" / "pitch-points.onnx"
# Goalposts are left out: the dataset does not label them.
POINTS = ["box_goal_L", "box_L", "box_goal_R", "box_R", "six_goal_L", "six_L",
          "six_goal_R", "six_R", "spot", "d_L", "d_R"]
METRES = np.array([MARKS[p] for p in POINTS], float)
SIZE = 960
# It learnt from wide shots. Corners are filmed closer in, so show it the frame
# at several sizes: the box then looks as small as the ones it knows.
SCALES = (.33, .45, .6, .75, 1.0)


def camera(xy, w, h):
    """Fit a camera that could exist to the points. Returns (metres to pixels, error in px).

    A free fit to points a metre out often needs a camera below the ground or
    with stretched pixels, and nothing can be refined from there.
    """
    xy, best = np.asarray(xy, float), None
    world = np.c_[METRES[:len(xy)], np.zeros(len(xy))]
    for zoom in (.8, 1.5, 3.0, 6.0):
        K = np.array([[zoom * w, 0, w / 2], [0, zoom * w, h / 2], [0, 0, 1.0]])
        ok, rv, t = cv2.solvePnP(world, xy, K, None, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            continue
        def view(x):
            R = cv2.Rodrigues(x[1:4])[0]
            k = np.array([[np.exp(x[0]), 0, w / 2], [0, np.exp(x[0]), h / 2], [0, 0, 1.0]])
            return k @ np.c_[R[:, 0], R[:, 1], x[4:7] * 10]
        def miss(x):
            q = np.c_[METRES[:len(xy)], np.ones(len(xy))] @ view(x).T
            return (q[:, :2] / q[:, 2:] - xy).ravel()
        r = least_squares(miss, np.r_[np.log(zoom * w), rv.ravel(), t.ravel() / 10], loss="soft_l1",
                          f_scale=.004 * w, x_scale=[.05, .02, .02, .02, .5, .5, .5], max_nfev=80)
        if best is None or r.cost < best[0]:
            best = r.cost, view(r.x), np.median(np.linalg.norm(miss(r.x).reshape(-1, 2), axis=1))
    return best and best[1:]


class PointFinder:
    def __init__(self, path=WEIGHTS):
        from .detect import _engine
        self.net, self.engine = _engine(str(path))

    def points(self, img, scale=1.0, sure=.25):
        """The clearest goal end: (score, 11 x (x, y, seen)) in pixels, or None."""
        h, w = img.shape[:2]
        r = SIZE / max(h, w) * scale
        small = cv2.resize(img, (round(w * r), round(h * r)), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
        x, y = (SIZE - small.shape[1]) // 2, (SIZE - small.shape[0]) // 2
        pad = np.full((SIZE, SIZE, 3), 114, np.uint8)
        pad[y:y + small.shape[0], x:x + small.shape[1]] = small
        out = np.asarray(self.net(pad[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255))[0].T
        best = out[out[:, 4].argmax()]
        if best[4] < sure:
            return None
        k = best[5:].reshape(-1, 3).copy()
        k[:, :2] = (k[:, :2] - (x, y)) / r
        return float(best[4]), k

    def __call__(self, img, enough=3) -> list[np.ndarray]:
        """Hints for autopitch.find: homographies from metres to pixels."""
        h, w = img.shape[:2]
        out = []
        for s in SCALES:
            got = self.points(img, s)
            if got is None:
                continue
            fit = camera(got[1][:, :2], w, h)
            if fit and fit[1] < .03 * w:
                out.append(fit[0])
            if len(out) >= enough:
                break
        return out
