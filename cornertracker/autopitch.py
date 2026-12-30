"""Find the pitch in a frame without any clicks, and without a trained model.

1. Pick out thin white lines on grass.
2. Suppose two of them run along the goal line direction and two run across it,
   and try every way that could match the real markings.
3. Throw out guesses that need an impossible camera (below ground, mirrored,
   stretched pixels).
4. Score the rest by how well *all* the real markings land on white pixels, and
   how much of the white is explained, then refine the best few.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np
from scipy.optimize import least_squares

from . import goal
from .pitch import LINES, PitchMap

WORK = 1280
XS = (0.0, 5.5, 16.5)                          # lines running along the goal line
YS = (-20.16, -9.16, 9.16, 20.16)              # lines running away from it


@dataclass
class Found:
    pitch: PitchMap
    score: float      # 0 to 1
    sure: bool


# ------------------------------------------------------------------ white lines
def grass_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    g = cv2.inRange(hsv, (30, 45, 25), (92, 255, 235))
    # Most of the lower half is this pitch, so learn its own shade of green.
    low = hsv[img.shape[0] // 2:][g[img.shape[0] // 2:] > 0]
    if len(low) > 1000:
        hue, sat = np.median(low[:, 0]), np.median(low[:, 1])
        g = cv2.inRange(hsv, (int(max(28, hue - 14)), int(.45 * sat), 25), (int(min(95, hue + 14)), 255, 235))
    k = max(3, img.shape[1] // 160) | 1
    g = cv2.morphologyEx(g, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((k * 3, k * 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(g)
    if n < 2:
        return np.zeros_like(g)
    big = 1 + st[1:, cv2.CC_STAT_AREA].argmax()
    return np.where(lab == big, 255, 0).astype(np.uint8)


def _streaks(v, reach=17, turns=24):
    """Average along short segments in every direction and keep the best one.

    A faint painted line survives this because the paint goes on; grain does not.
    """
    best = np.full(v.shape, -1e9, np.float32)
    for k in range(turns):
        a = np.pi * k / turns
        K = np.zeros((2 * reach + 1, 2 * reach + 1), np.float32)
        d = np.array([np.cos(a), np.sin(a)]) * reach
        cv2.line(K, tuple(int(round(q)) for q in reach - d), tuple(int(round(q)) for q in reach + d), 1.0, 1)
        best = np.maximum(best, cv2.filter2D(v, cv2.CV_32F, K / K.sum()))
    return best


def line_mask(img, boxes=(), skip=None, faint=False):
    """White, thin, on grass. Players and on-screen graphics are blanked out.

    Faint lets worn paint through, and some mown stripes and shadows with it.
    """
    grass = grass_mask(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L = lab[..., 0]
    k = max(7, img.shape[1] // 100) | 1
    el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    hat = cv2.morphologyEx(cv2.GaussianBlur(L, (3, 3), 0), cv2.MORPH_TOPHAT, el).astype(np.float32)
    white = cv2.morphologyEx(cv2.GaussianBlur(lab[..., 1], (3, 3), 0), cv2.MORPH_TOPHAT, el).astype(np.float32)
    inner = cv2.erode(grass, np.ones((3, 3), np.uint8)) > 0
    for x1, y1, x2, y2 in np.asarray(boxes, float).reshape(-1, 4).astype(int):
        inner[max(0, y1 - 3):y2 + 3, max(0, x1 - 3):x2 + 3] = False
    if skip is not None:
        inner &= ~skip
    if not inner.any():
        return np.zeros_like(grass), grass, L
    # Colour is stored coarsely in video, so it can only add to the evidence.
    v = np.where(inner, np.minimum(hat + white, 40), 0).astype(np.float32)
    run = _streaks(v)
    # How bright a line looks depends on the floodlights and the video quality,
    # so measure it against the grain of the grass in this picture.
    mid = np.median(run[inner])
    grain = 1.48 * np.median(np.abs(run[inner] - mid)) + .3
    lo = min(mid + (max(1.2, 2 * grain) if faint else max(3.0, 5 * grain)), 24.0)   # v stops at 40, so crisp turf cannot hide a line
    weak = ((run > lo) & (v > .55 * run) & inner).astype(np.uint8) * 255
    fat = cv2.morphologyEx(weak, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    weak[cv2.dilate(fat, np.ones((5, 5), np.uint8)) > 0] = 0   # shirts, boots, boards
    n, lab_, st, _ = cv2.connectedComponentsWithStats(weak, connectivity=8)
    keep = np.hypot(st[:, 2], st[:, 3]) >= 14
    keep[0] = False
    return np.where(keep[lab_], 255, 0).astype(np.uint8), grass, L


def find_lines(mask, limit=16):
    """Long straight lines as (nx, ny, c, length, end, end), strongest first."""
    seg = cv2.HoughLinesP(mask, 1, np.pi / 360, 35, minLineLength=mask.shape[1] // 32, maxLineGap=14)
    if seg is None:
        return []
    seg = seg.reshape(-1, 4).astype(float)
    ln = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
    ys, xs = np.nonzero(mask)
    P = np.c_[xs, ys].astype(float)
    out = []
    used = np.zeros(len(seg), bool)
    for i in np.argsort(-ln):
        if used[i] or len(out) >= limit:
            continue
        a, b = seg[i, :2], seg[i, 2:]
        for tol in (4.0, 2.5, 2.5):  # fit, gather more pixels, fit again
            d = (b - a) / np.linalg.norm(b - a)
            n = np.array([-d[1], d[0]])
            near = np.abs((P - a) @ n) < tol
            t = np.sort((P[near] - a) @ d)
            t0, t1 = 0.0, np.linalg.norm(b - a)
            # Grow the line outwards while there are pixels, allowing for gaps
            # where players stand in the way.
            gap = mask.shape[1] * .06
            for v in t[t > t1]:
                if v - t1 > gap: break
                t1 = v
            for v in t[t < t0][::-1]:
                if t0 - v > gap: break
                t0 = v
            q = P[near]
            s = (q - a) @ d
            q = q[(s >= t0) & (s <= t1)]
            c = q.mean(0)
            d2 = np.linalg.svd(q - c, full_matrices=False)[2][0]
            d2 = d2 if d2 @ d > 0 else -d2
            s = (q - c) @ d2
            a, b = c + d2 * s.min(), c + d2 * s.max()
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0]])
        filled = len(np.unique(((q - a) @ d).astype(int))) / max(np.linalg.norm(b - a), 1)
        off = np.maximum(np.abs((seg[:, :2] - a) @ n), np.abs((seg[:, 2:] - a) @ n))
        used |= off < 5
        if filled > .35:
            out.append((n[0], n[1], -n @ a, np.linalg.norm(b - a) * filled, a, b))
    out.sort(key=lambda l: -l[3])
    return out


# ------------------------------------------------------------------ the guesses
def _model(step=.4):
    pts, tan = [], []
    for i, line in enumerate(LINES):
        if i == 0:
            line = np.array([(0, -30.), (0, 30.)])
        for a, b in zip(line[:-1], line[1:]):
            n = max(1, int(np.linalg.norm(b - a) / step))
            u = np.linspace(0, 1, n, endpoint=False)[:, None]
            pts.append(a + (b - a) * u)
            tan.append(np.repeat(((b - a) / np.linalg.norm(b - a))[None], n, 0))
    return np.vstack(pts), np.vstack(tan)


MODEL, TANGENT = _model()
COARSE = MODEL[::4]


def _camera(G, w, h):
    """Focal length, position and rotation for a batch of metre-to-pixel maps.

    Returns a mask of maps that a real camera above the pitch could produce.
    """
    T = np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1.0]])
    A = T @ G
    a, b = A[:, :, 0], A[:, :, 1]
    # With the right focal length the two columns are at right angles and equally
    # long. Real pictures are cropped and lenses bend lines, so allow some slack.
    fs = w * np.geomspace(.6, 10, 24)
    aa, bb = (a[:, :2] ** 2).sum(1)[:, None] / fs**2 + a[:, 2:] ** 2, (b[:, :2] ** 2).sum(1)[:, None] / fs**2 + b[:, 2:] ** 2
    ab = (a[:, :2] * b[:, :2]).sum(1)[:, None] / fs**2 + (a[:, 2] * b[:, 2])[:, None]
    with np.errstate(all="ignore"):
        cos, rat = ab / np.sqrt(aa * bb), .5 * np.log(aa / bb)
    bad = np.nan_to_num(cos**2 + rat**2, nan=9.0)
    k = bad.argmin(1)
    ok, f = bad[np.arange(len(k)), k] < .05, fs[k]
    U = A / np.stack([f, f, np.ones_like(f)], 1)[:, :, None]
    na, nb = np.linalg.norm(U[:, :, 0], axis=1), np.linalg.norm(U[:, :, 1], axis=1)
    U = U / np.maximum((na + nb) / 2, 1e-12)[:, None, None]
    # The pitch must be in front of the camera
    c = np.array([8.0, 0, 1])
    sg = np.sign((U @ c)[:, 2])
    U = U * sg[:, None, None]
    r1, r2, t = U[:, :, 0], U[:, :, 1], U[:, :, 2]
    r3 = np.cross(r1, r2)
    C = -np.stack([(r1 * t).sum(1), (r2 * t).sum(1), (r3 * t).sum(1)], 1)
    # x runs into the pitch and y to the attackers' right, so "up" is r1 x r2
    # as seen from above. A mirrored guess puts the camera underground.
    ok &= (C[:, 2] > 3) & (C[:, 2] < 60) & (np.hypot(C[:, 0] - 8, C[:, 1]) < 160)
    ok &= r3[:, 1] < -.3  # and the camera is the right way up
    return ok, f, C, np.stack([r1, r2, r3], 2)


def _sized(G, w):
    """A corner view shows a few dozen metres. Drop pitches the size of a stamp."""
    c = _project(G, np.array([(8.0, -4.0), (8.0, 4.0), (4.0, 0.0), (12.0, 0.0)]))
    across = np.linalg.norm(c[:, 0] - c[:, 1], axis=1) / 8 * 1280 / w
    away = np.linalg.norm(c[:, 2] - c[:, 3], axis=1) / 8 * 1280 / w
    a, b = (c[:, 1] - c[:, 0]) / 8 * 1280 / w, (c[:, 3] - c[:, 2]) / 8 * 1280 / w
    area = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])  # pixels per square metre
    ok = (across > 7) & (across < 120) & (away > 3) & (away < 120)
    ok &= (area > 25) & (area > .08 * across * away)  # not squashed onto one line
    near = _project(G, np.array([(5.5, 0.0), (9.0, -9.0), (9.0, 9.0)]))
    return ok & ((near[..., 0] > -.1 * w) & (near[..., 0] < 1.1 * w)).any(1)


def _three_line_guesses(lines, w, h):
    """Two lines along the goal line direction and only one across it.

    Three lines are not enough for a map, but a camera with square pixels has
    fewer unknowns: once the focal length is fixed, the three lines settle the
    rest. So try a range of focal lengths.
    """
    N = np.array([l[:3] for l in lines])
    T = np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1.0]])
    M = N @ np.linalg.inv(T)  # the same lines with the origin mid-picture
    ang = np.arctan2(-N[:, 0], N[:, 1])
    gap = lambda i, j: abs((ang[i] - ang[j] + np.pi / 2) % np.pi - np.pi / 2)
    f = w * np.geomspace(.8, 6, 18)
    out = []
    for i, j in combinations(range(min(len(N), 12)), 2):
        if gap(i, j) > np.deg2rad(25):
            continue
        va = np.cross(M[i], M[j])
        for k in range(min(len(N), 14)):
            if k in (i, j) or min(gap(i, k), gap(j, k)) < np.deg2rad(6):
                continue
            p1, p2 = np.cross(M[i], M[k]), np.cross(M[j], M[k])
            for g in f:
                Kinv = np.diag([1 / g, 1 / g, 1.0])
                vb = np.cross(M[k], np.array([va[0] / g**2, va[1] / g**2, va[2]]))
                r2, r1 = Kinv @ va, Kinv @ vb
                r1, r2 = r1 / np.linalg.norm(r1), r2 / np.linalg.norm(r2)
                q1, q2 = Kinv @ p1, Kinv @ p2
                for s1, s2 in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                    R1, R2 = s1 * r1, s2 * r2
                    if np.cross(R1, R2)[1] > -.3:
                        continue  # upside down
                    for xa, xb in ((0, 5.5), (0, 16.5), (5.5, 16.5), (5.5, 0), (16.5, 0), (16.5, 5.5)):
                        # q1 ~ R1 xa + u and q2 ~ R1 xb + u, with u = R2 y + t
                        A = np.c_[q1, -q2]
                        d = R1 * (xa - xb)
                        lam = np.linalg.lstsq(A, d, rcond=None)[0]
                        if np.linalg.norm(A @ lam - d) > .02 * abs(xa - xb) or lam[0] * q1[2] <= 0:
                            continue
                        u = lam[0] * q1 - R1 * xa
                        for y in YS:
                            out.append(np.linalg.inv(T) @ np.diag([g, g, 1.0]) @ np.c_[R1, R2, u - R2 * y])
    if not out:
        return np.zeros((0, 3, 3))
    G = np.array(out)
    return G[_camera(G, w, h)[0]]


def _guesses(lines, w, h):
    N = np.array([l[:3] for l in lines])
    ang = np.arctan2(-N[:, 0], N[:, 1])
    def pairs(vals, wide):
        P, V = [], []
        for i, j in combinations(range(len(N)), 2):
            d = abs((ang[i] - ang[j] + np.pi / 2) % np.pi - np.pi / 2)
            if d > np.deg2rad(wide):
                continue
            for a, b in combinations(vals, 2):
                P += [(i, j), (i, j)]; V += [(a, b), (b, a)]
        return np.array(P).reshape(-1, 2), np.array(V).reshape(-1, 2)
    PA, VA = pairs(XS, 25)
    PB, VB = pairs(YS, 40)
    if not len(PA) or not len(PB):
        return np.zeros((0, 3, 3))
    I, J = np.meshgrid(np.arange(len(PA)), np.arange(len(PB)), indexing="ij")
    I, J = I.ravel(), J.ravel()
    shared = (PA[I][:, :, None] == PB[J][:, None, :]).any((1, 2))
    apart = np.abs((ang[PA[I, 0]] - ang[PB[J, 0]] + np.pi / 2) % np.pi - np.pi / 2) > np.deg2rad(6)
    I, J = I[~shared & apart], J[~shared & apart]
    out = []
    for s in range(0, len(I), 60000):
        i, j = I[s:s + 60000], J[s:s + 60000]
        img, wor = [], []
        for a in (0, 1):
            for b in (0, 1):
                x = np.cross(N[PA[i, a]], N[PB[j, b]])
                with np.errstate(all="ignore"):
                    img.append(x[:, :2] / x[:, 2:])
                wor.append(np.c_[VA[i, a], VB[j, b]])
        img, wor = np.stack(img, 1), np.stack(wor, 1)
        good = np.isfinite(img).all((1, 2)) & (np.abs(img) < 20 * w).all((1, 2))
        img, wor = img[good] / w, wor[good] / 10
        if not len(img):
            continue
        X, Y, u, v = wor[..., 0], wor[..., 1], img[..., 0], img[..., 1]
        o, z = np.ones_like(X), np.zeros_like(X)
        A = np.concatenate([np.stack([X, Y, o, z, z, z, -u * X, -u * Y], -1),
                            np.stack([z, z, z, X, Y, o, -v * X, -v * Y], -1)], 1)
        rhs = np.concatenate([u, v], 1)
        okd = np.abs(np.linalg.det(A)) > 1e-9
        if not okd.any():
            continue
        g = np.linalg.solve(A[okd], rhs[okd][..., None])[..., 0]
        G = np.concatenate([g, np.ones((len(g), 1))], 1).reshape(-1, 3, 3)
        G = np.diag([w, w, 1.0]) @ G @ np.diag([.1, .1, 1.0])
        ok = _camera(G, w, h)[0]
        out.append(G[ok])
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


# ------------------------------------------------------------------ scoring
def _project(G, pts):
    q = np.c_[pts, np.ones(len(pts))] @ np.swapaxes(G, -1, -2)
    # A guess with its sign flipped would put the pitch behind the camera
    sg = np.sign((np.array([8.0, 0, 1]) @ np.swapaxes(G, -1, -2))[..., 2])
    z = q[..., 2] * sg[..., None]
    with np.errstate(all="ignore"):
        p = q[..., :2] / q[..., 2:]
    p[z <= 1e-9] = -1e6
    return p


def _score(G, pts, dist, field, soft):
    """Share of the visible markings that land on white."""
    h, w = dist.shape
    p = _project(G, pts)
    q = np.where(np.abs(p) < 1e5, p, -1e5).round().astype(int)
    inside = (q[..., 0] >= 0) & (q[..., 0] < w) & (q[..., 1] >= 0) & (q[..., 1] < h)
    u, v = np.where(inside, q[..., 0], 0), np.where(inside, q[..., 1], 0)
    d = dist[v, u]
    hit = np.exp(-(d / soft) ** 2) * inside
    # Markings that should be on grass but land on the crowd count against it.
    seen = inside.sum(-1)
    off = (inside & (field[v, u] == 0)).sum(-1)
    with np.errstate(all="ignore"):
        s = hit.sum(-1) / np.maximum(seen, 1) - .5 * off / np.maximum(seen, 1)
    enough = seen >= .22 * pts.shape[0]
    return np.where(enough, s, 0), seen


def _evidence(G, L, dist, field, boxes):
    """How much of the visible model really has a line under it, faint or not.

    A far line can be too faint to pick out pixel by pixel. But once a guess
    says exactly where to look, averaging along a few metres makes it stand out.
    """
    h, w = L.shape
    p = _project(G[None], MODEL)[0]
    q = _project(G[None], MODEL + TANGENT * .05)[0] - p
    n = np.linalg.norm(q, axis=1)
    see = (p[:, 0] > 6) & (p[:, 0] < w - 7) & (p[:, 1] > 6) & (p[:, 1] < h - 7) & (n > 1e-6)
    if see.sum() < .22 * len(p):
        return 0.0
    for x1, y1, x2, y2 in boxes:  # hidden behind a player is not missing
        see &= ~((p[:, 0] > x1 - 2) & (p[:, 0] < x2 + 2) & (p[:, 1] > y1 - 2) & (p[:, 1] < y2 + 2))
    if see.sum() < 20:
        return 0.0
    nor = np.c_[-q[:, 1], q[:, 0]] / np.maximum(n, 1e-9)[:, None]
    off = np.arange(-9, 10)
    c = np.where(see[:, None, None], p[:, None] + nor[:, None] * off[None, :, None], 0)
    u, v = np.clip(c[..., 0].round().astype(int), 0, w - 1), np.clip(c[..., 1].round().astype(int), 0, h - 1)
    prof = L[v, u].astype(np.float32)
    prof -= np.median(prof, 1, keepdims=True)
    k = np.ones(13) / 13
    w8 = np.convolve(see.astype(float), k, "same")
    avg = np.stack([np.convolve(prof[:, j] * see, k, "same") for j in range(len(off))], 1) / np.maximum(w8, 1e-6)[:, None]
    peak = avg[:, 6:13].max(1)                      # within 3 px of the guess
    side = np.maximum(avg[:, :5].max(1), avg[:, 14:].max(1))
    faint = np.clip((peak - np.maximum(side, 0)) / 5.0, 0, 1)
    d = dist[p[see, 1].astype(int), p[see, 0].astype(int)]
    ok = np.maximum(np.exp(-(d / 3.0) ** 2), faint[see])
    out = field[p[see, 1].astype(int), p[see, 0].astype(int)] == 0
    # Each pixel of line counts once, however many metres it covers.
    wt = np.minimum(n[see] / .05, 40)
    return float((wt * (ok - .5 * out)).sum() / wt.sum())


def _explained(G, pix, w, h):
    """Share of all the white pixels that some marking accounts for."""
    art = np.full((h, w), 255, np.uint8)
    p = _project(G[None], MODEL)[0]
    ends = _project(G[None], MODEL + TANGENT * .45)[0]
    ok = (np.abs(p) < 3 * w).all(1) & (np.abs(ends) < 3 * w).all(1)
    for a, b in zip(p[ok].astype(int), ends[ok].astype(int)):
        cv2.line(art, tuple(map(int, a)), tuple(map(int, b)), 0, 1)
    d = cv2.distanceTransform(art, cv2.DIST_L2, 3)[pix[:, 1], pix[:, 0]]
    hit = d < 5
    # The touchline and halfway line are real too, but how far out they are
    # differs between grounds. Accept white where they could be.
    with np.errstate(all="ignore"):
        m = np.c_[pix, np.ones(len(pix))] @ np.linalg.inv(G).T
        m = m[:, :2] / m[:, 2:]
    other = ((np.abs(m[:, 1]) > 29) & (np.abs(m[:, 1]) < 40) & (m[:, 0] > -1)) | (m[:, 0] > 43)
    return float((hit * 1.0 + (~hit & other) * .5).mean())


def _refine(G, mask, w, h, frame=None):
    """Slide the camera until each marking sits on the white next to it.

    With a goal frame (4 pixels), the camera must keep the goal in place too.
    """
    ok, f, C, R = _camera(G[None], w, h)
    if not ok[0]:
        return G
    rv = cv2.Rodrigues(R[0])[0].ravel()
    x = np.r_[np.log(f[0]), C[0] / 10, rv]
    def build(x):
        Rm = cv2.Rodrigues(x[4:7])[0]
        K = np.array([[np.exp(x[0]), 0, w / 2], [0, np.exp(x[0]), h / 2], [0, 0, 1.0]])
        c = x[1:4] * 10
        return K @ np.c_[Rm[:, 0], Rm[:, 1], -Rm @ c]
    def hold(x):
        if frame is None:
            return np.zeros(0)
        q = (goal.CORNERS - x[1:4] * 10) @ cv2.Rodrigues(x[4:7])[0].T
        px = q[:, :2] / q[:, 2:] * np.exp(x[0]) + (w / 2, h / 2)
        return ((px - frame) * 2).ravel()
    # First match the ideal camera to the guess itself.
    grid = np.array([(a, b, 1.0) for a in (0, 8, 16.5, 28) for b in (-24, -8, 8, 24)])
    want = _project(G[None], grid[:, :2])[0]
    use = (np.abs(want) < 3 * w).all(1)
    if use.sum() < 6:
        return G
    size = [.05, .5, .5, .3, .02, .02, .02]
    def res0(x):
        q = grid[use] @ build(x).T
        return (q[:, :2] / q[:, 2:] - want[use]).ravel()
    x = least_squares(res0, x, loss="soft_l1", f_scale=5, x_scale=size, max_nfev=60).x
    white = mask > 0
    pts, tan = MODEL, TANGENT
    for reach in (26, 18, 12, 8, 5, 4):
        G = build(x)
        p = _project(G[None], pts)[0]
        p2 = _project(G[None], pts + tan * .05)[0]
        d = p2 - p
        n = np.linalg.norm(d, axis=1)
        good = (p[:, 0] > 2) & (p[:, 0] < w - 3) & (p[:, 1] > 2) & (p[:, 1] < h - 3) & (n > 1e-6) & (n < 1e4)
        nor = np.c_[-d[:, 1], d[:, 0]] / np.maximum(n, 1e-9)[:, None]
        off = np.arange(-reach, reach + 1)
        c = p[:, None] + nor[:, None] * off[None, :, None]
        c = np.where(np.abs(c) < 1e5, c, 0).round().astype(int)
        u, v = np.clip(c[..., 0], 0, w - 1), np.clip(c[..., 1], 0, h - 1)
        hit = white[v, u]
        # centre of the white run closest to the marking
        cost = np.where(hit, np.abs(off), 99)
        j = cost.argmin(1)
        good &= cost.min(1) < 99
        lo, hi = j.copy(), j.copy()
        for _ in range(8):
            step = (lo > 0) & hit[np.arange(len(j)), np.maximum(lo - 1, 0)]; lo -= step
            step = (hi < len(off) - 1) & hit[np.arange(len(j)), np.minimum(hi + 1, len(off) - 1)]; hi += step
        good &= hi - lo < 8  # wider than a line is a player's sock or a shirt
        if good.sum() < 30:
            return G
        target = p[good] + nor[good] * ((off[lo] + off[hi]) / 2)[good][:, None]
        N, W = nor[good], pts[good]
        # Give each marking an equal say per metre, not per pixel it covers.
        wt = np.clip(1 / np.sqrt(np.maximum(n[good] / .05, 1)), .1, 1)
        def res(x):
            q = np.c_[W, np.ones(len(W))] @ build(x).T
            return np.r_[((q[:, :2] / q[:, 2:] - target) * N).sum(1) * wt, hold(x)]
        x = least_squares(res, x, loss="soft_l1", f_scale=.5, x_scale=size, max_nfev=25).x
    # The lens and the crop are never quite the ideal camera, so finish with a
    # little freedom, held close to the camera solution by a grid of anchors.
    G = build(x)
    G = G / np.linalg.norm(G)
    base = grid @ G.T
    base = base[:, :2] / base[:, 2:]
    S = np.diag([10.0, 10.0, 1.0])
    def res2(d):
        H = (G @ S + (G @ S) * d.reshape(3, 3)) @ np.linalg.inv(S)
        q = np.c_[W, np.ones(len(W))] @ H.T
        g = grid @ H.T
        return np.r_[((q[:, :2] / q[:, 2:] - target) * N).sum(1) * wt,
                     ((g[:, :2] / g[:, 2:] - base) * .05).ravel()]
    r = least_squares(res2, np.zeros(9), loss="soft_l1", f_scale=.5, max_nfev=30)
    return (G @ S + (G @ S) * r.x.reshape(3, 3)) @ np.linalg.inv(S)


def _by_goal(img, mask, grass, L, dist, field, boxes, pix, each=12):
    """Guesses that start from a goal frame, refined and scored: [(score, G)]."""
    h, w = mask.shape
    look = np.array([(5.5, -9.16), (5.5, 9.16), (16.5, -9), (16.5, 9), (11, 0)])
    out = []
    for g in goal.find(img, grass):
        G = goal.cameras(g, w, h)
        G = G[_camera(G, w, h)[0]] if len(G) else G
        if not len(G):
            continue
        best = []
        for i in np.argsort(-_score(G, COARSE, dist, field, 8.0)[0]):
            c = _project(G[i][None], look)[0]
            if all(np.abs(c - q).max() > 10 for q, _ in best):
                best.append((c, G[i]))
            if len(best) >= each:
                break
        done = []
        for _, x in best:
            r = _refine(x, mask, w, h, g.px)
            p = _project(r[None], look)[0]
            if any(np.abs(p - q).max() < 3 for q in done) or not _camera(r[None], w, h)[0][0]:
                continue
            done.append(p)
            feet = np.abs(_project(r[None], goal.CORNERS[[0, 2], :2])[0] - g.px[[0, 2]]).max() / g.tall
            if feet > .2:      # the lines pulled it off the goal, so one of them is not what it seems
                continue
            # The goal already agrees, so stray white (other sports' lines,
            # touchlines, hoardings) counts against it less.
            out.append((_evidence(r, L, dist, field, boxes) * (.6 + .4 * _explained(r, pix, w, h)), r))
    return out


def find(frame, boxes=(), skip=None, hints=(), search=True) -> Found | None:
    """Map the pitch in one frame, or None if the markings are not clear enough.

    Three sources of guesses: the painted lines themselves, the goal frame, and
    hints (metres to pixels) from a trained model. None gets credit for where it
    came from: all are refined and scored against the painted lines. With
    search=False the slow first source is left out.
    """
    s = WORK / frame.shape[1]
    img = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    h, w = img.shape[:2]
    boxes = np.asarray(boxes, float).reshape(-1, 4) * s
    if skip is not None:
        skip = cv2.resize(skip.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    out = []
    for faint in (False, True):          # worn paint only gets a look if nothing else worked
        mask, grass, L = line_mask(img, boxes, skip, faint)
        dist = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 3)
        ys, xs = np.nonzero(mask)
        pix = np.c_[xs, ys][:: max(1, len(xs) // 4000)]
        if len(pix) < 50:
            continue
        field = cv2.dilate(grass, np.ones((9, 9), np.uint8))
        out += _by_goal(img, mask, grass, L, dist, field, boxes, pix)
        if not faint:
            best = _by_lines(mask, dist, field, w, h) if search else []
            for g in best + [np.diag([s, s, 1.0]) @ g for g in hints]:
                g = _refine(g, mask, w, h)
                if _sized(g[None], w)[0]:
                    out.append((_evidence(g, L, dist, field, boxes) * (.1 + .9 * _explained(g, pix, w, h)), g))
        if out and max(q[0] for q in out) > .7:
            break
    if not out:
        return None
    out.sort(key=lambda q: -q[0])
    top, g = out[0]
    if top < .3:
        return None
    # Sure only if nothing clearly different scores nearly as well.
    grid = np.array([(0, -9.), (0, 9.), (16.5, -9.), (16.5, 9.)])
    here = _project(g[None], grid)[0]
    rival = max((a for a, q in out[1:] if np.abs(_project(q[None], grid)[0] - here).max() > 40), default=0)
    G_full = np.diag([1 / s, 1 / s, 1.0]) @ g
    ref = _project(G_full[None], np.array([[9.0, 0.0]]))[0, 0]
    return Found(PitchMap(G_full, ref), top, top > .5 and top - rival > .08)


def _by_lines(mask, dist, field, w, h, most=60):
    """The best guesses from supposing what each line could be."""
    lines = find_lines(mask)
    if len(lines) < 4:
        return []
    G = np.concatenate([_guesses(lines, w, h), _three_line_guesses(lines, w, h)])
    G = G[_sized(G, w)] if len(G) else G
    if not len(G):
        return []
    sc = np.concatenate([_score(G[i:i + 4000], COARSE, dist, field, 6.0)[0] for i in range(0, len(G), 4000)])
    best = []
    for i in np.argsort(-sc)[:1500]:
        # keep guesses that differ from the ones already kept
        c = _project(G[i][None], np.array([(0, -9.), (0, 9.), (16.5, -9.), (16.5, 9.)]))[0]
        if all(np.abs(c - q).max() > 12 for q, _ in best):
            best.append((c, G[i]))
        if len(best) >= most:
            break
    return [g for _, g in best]
