"""Find the goal frame and work out which cameras could have seen it.

Small grounds are filmed from low down, where long grass and a flat angle hide
most of the paint. The goal is still there, white, and always the same size.
On its own it only says roughly where the camera is, so it gives guesses for
autopitch, which then have to match the painted lines as well.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

HALF, HIGH = 3.66, 2.44
# Foot and top of the left post, then of the right one, as the attackers see them
CORNERS = np.array([(0, -HALF, 0), (0, -HALF, HIGH), (0, HALF, 0), (0, HALF, HIGH)])


@dataclass
class Goal:
    px: np.ndarray     # (4, 2), same order as CORNERS
    score: float

    @property
    def tall(self):
        return (np.linalg.norm(self.px[0] - self.px[1]) + np.linalg.norm(self.px[2] - self.px[3])) / 2


def _ridge(L, axis, reach):
    """How much brighter each pixel is than both sides of it."""
    return L - np.maximum(np.roll(L, reach, axis), np.roll(L, -reach, axis))


def _posts(L, most=36):
    """Upright bright streaks, as (top, foot, how clear). Pieces in line are joined."""
    h, w = L.shape
    r = np.maximum(_ridge(L, 1, 5), _ridge(L, 1, 9))
    m = ((r > 10) & (L > 95)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 1), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    bits = []
    for i in range(1, n):
        x, y, bw, bh, _ = st[i]
        if bh < 12 or bw > max(12, .3 * bh) or bh > .5 * h:
            continue
        yy, xx = np.nonzero(lab[y:y + bh, x:x + bw] == i)
        k = np.polyfit(yy + y, xx + x, 1)
        if bh > 25 and abs(k[0]) > .12 or np.abs(np.polyval(k, yy + y) - xx - x).mean() > 2.5:
            continue
        bits.append([y, y + bh - 1, np.median(xx) + x, float(r[y:y + bh, x:x + bw][lab[y:y + bh, x:x + bw] == i].mean())])
    out = []
    for a in bits:                       # a net, a player or a bright board can cut a post in two
        y0, y1, xs = a[0], a[1], [(a[0], a[1], a[2])]
        for _ in range(2):
            for b in bits:
                if b is not a and abs(b[2] - a[2]) < 3 + .04 * abs((b[0] + b[1]) / 2 - (a[0] + a[1]) / 2) and b[0] - y1 < 45 and y0 - b[1] < 45 and max(y1, b[1]) - min(y0, b[0]) < .45 * h:
                    y0, y1 = min(y0, b[0]), max(y1, b[1])
                    if (b[0], b[1], b[2]) not in xs:
                        xs.append((b[0], b[1], b[2]))
        long = sum(q - p for p, q, _ in xs)
        for p0, p1, part in ((y0, y1, xs), (a[0], a[1], xs[:1])):
            if p1 - p0 < 26:
                continue
            mid = np.array([((p + q) / 2, x, q - p + 1) for p, q, x in part])
            k = np.polyfit(mid[:, 0], mid[:, 1], 1, w=np.sqrt(mid[:, 2])) if len(mid) > 1 and np.ptp(mid[:, 0]) > 20 else (0, mid[0, 1])
            if abs(k[0]) > .1:
                continue
            out.append((np.array([np.polyval(k, p0), p0]), np.array([np.polyval(k, p1), p1]), min(a[3], 40) * min(long, 80)))
    out.sort(key=lambda q: -q[2])
    keep = []
    for q in out:
        if all(np.abs(q[0] - k[0]).max() > 5 or np.abs(q[1] - k[1]).max() > 5 for k in keep):
            keep.append(q)
    return keep[:most]


def find(img, grass, limit=6) -> list[Goal]:
    """Likely goals in a frame, best first. grass is the pitch mask."""
    L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    h, w = L.shape
    near = cv2.dilate(grass, np.ones((25, 25), np.uint8)) > 0
    bar = (np.maximum(_ridge(L, 0, 4), _ridge(L, 0, 7)) > 10) & (L > 95)
    bar = cv2.dilate(bar.astype(np.uint8), np.ones((3, 1), np.uint8))
    out, posts, t = [], _posts(L), np.linspace(.05, .95, 48)
    for i, (ta, fa, ca) in enumerate(posts):
        for tb, fb, cb in posts[i + 1:]:
            (t1, f1), (t2, f2) = ((ta, fa), (tb, fb)) if ta[0] < tb[0] else ((tb, fb), (ta, fa))
            wide, foot = t2[0] - t1[0], max(f1[1], f2[1])
            tall = max(f1[1] - t1[1], f2[1] - t2[1])
            if not .3 * tall < wide < 7 * tall or wide < 24:
                continue
            # The posts say where the bar must start and end; try every height.
            y1 = np.arange(t1[1] - 6, t1[1] + .6 * (f1[1] - t1[1]), 2)[:, None]
            y2 = np.arange(t2[1] - 6, t2[1] + .6 * (f2[1] - t2[1]), 2)[None]
            slope = np.abs(y2 - y1) < .3 * wide
            u = (t1[0] + wide * t).round().astype(int).clip(0, w - 1)
            v = (y1[..., None] * (1 - t) + y2[..., None] * t).round().astype(int).clip(0, h - 1)
            s = bar[v, u].mean(-1) * slope
            j, k = np.unravel_index(s.argmax(), s.shape)
            if s[j, k] < .6:
                continue
            a, b = np.array([t1[0], y1[j, 0]]), np.array([t2[0], y2[0, k]])
            h1, h2 = f1[1] - a[1], f2[1] - b[1]
            if h1 < .85 * h2:            # a player may hide the foot of one post
                f1 = f1 + (0, h2 - h1)
            elif h2 < .85 * h1:
                f2 = f2 + (0, h1 - h2)
            tall = (f1[1] - a[1] + f2[1] - b[1]) / 2
            if tall < 24 or not .3 * tall < wide < 3.5 * tall or min(h1, h2) < .3 * tall:
                continue
            if not all(near[int(np.clip(f[1], 0, h - 1)), int(np.clip(f[0], 0, w - 1))] for f in (f1, f2)):
                continue
            # above the pitch's far edge, so a goal's top is never on grass
            if any(grass[int(np.clip(q[1] - 4, 0, h - 1)), int(np.clip(q[0], 0, w - 1))] for q in (a, b)):
                continue
            out.append(Goal(np.array([f1, a, f2, b]), float(s[j, k] * min(1, (ca * cb) ** .5 / 3200) * min(1, tall / 45))))
    out.sort(key=lambda g: -g.score)
    keep = []
    for g in out:
        if all(np.abs(g.px - k.px).max() > 8 for k in keep):
            keep.append(g)
    return keep[:limit]


def cameras(goal: Goal, w, h, slack=.09) -> np.ndarray:
    """Pitch maps (metres to pixels) for every upright camera that fits the goal."""
    X, Y, Z = np.meshgrid(np.arange(4, 86, 3.), np.arange(-84, 85, 3.), np.geomspace(2.5, 28, 14), indexing="ij")
    C = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    # Aim each camera so the middle of the goal lands where it was seen. The
    # focal length follows from how tall the goal looks from that distance.
    aim, mid = np.array([0, 0, HIGH / 2]), goal.px.mean(0)
    d = np.linalg.norm(C - aim, axis=1)
    f = goal.tall * d / HIGH
    ok = (f > .6 * w) & (f < 10 * w)
    C, f = C[ok], f[ok]
    v = aim - C
    pan, tilt = np.arctan2(v[:, 1], v[:, 0]), np.arctan2(v[:, 2], np.hypot(v[:, 0], v[:, 1]))
    G = R = None
    for _ in range(3):
        fwd = np.c_[np.cos(tilt) * np.cos(pan), np.cos(tilt) * np.sin(pan), np.sin(tilt)]
        right = np.c_[np.sin(pan), -np.cos(pan), np.zeros(len(pan))]
        down = np.c_[np.sin(tilt) * np.cos(pan), np.sin(tilt) * np.sin(pan), -np.cos(tilt)]
        R = np.stack([right, down, fwd], 1)
        q = np.einsum("nij,nj->ni", R, aim - C)
        at = q[:, :2] / q[:, 2:] * f[:, None] + (w / 2, h / 2)
        pan = pan - (at[:, 0] - mid[0]) / f / np.maximum(np.cos(tilt), .2)
        tilt = tilt - (at[:, 1] - mid[1]) / f
    q = np.einsum("nij,nkj->nki", R, CORNERS[None] - C[:, None])
    px = q[..., :2] / q[..., 2:] * f[:, None, None] + (w / 2, h / 2)
    miss = np.abs(px - goal.px).max((1, 2)) / goal.tall
    ok = miss < slack
    R, C, f = R[ok], C[ok], f[ok]
    K = np.zeros((len(f), 3, 3))
    K[:, 0, 0] = K[:, 1, 1] = f
    K[:, 0, 2], K[:, 1, 2], K[:, 2, 2] = w / 2, h / 2, 1
    P = np.concatenate([R[:, :, :2], -np.einsum("nij,nj->ni", R, C)[:, :, None]], 2)
    return K @ P
