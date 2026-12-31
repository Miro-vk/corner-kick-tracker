"""Find the corner spot, the kick and the first touch.

The ball is a few pixels wide, so looking for it frame by frame is hopeless.
Two things make it possible. Before the kick it sits still in a known place.
After the kick it flies along a smooth curve, and since the camera only turns
and zooms, every frame can be lined up with one reference where that curve
shows. A crowd full of white specks does not produce one.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

SPOT_X = (-1.6, 2.2)      # metres from the goal line: the map can be a metre out this far from the box
SPOT_Y = (30.0, 38.5)     # metres from the middle of the goal: pitches vary


@dataclass
class Flight:
    side: str | None = None             # "L" or "R"
    spot: tuple[float, float] | None = None   # metres
    kick: float | None = None           # seconds
    kick_sure: bool = False
    contact: float | None = None
    contact_sure: bool = False
    seen: list | None = None            # (seconds, u, v) in each frame's own pixels
    end: tuple | None = None            # (seconds, u, v) at first touch


def find_spots(frames, maps, detector, looks=14):
    """Look for a still ball by either corner flag. Returns [(spot, frames it was seen in)]."""
    hits = []
    n = len(frames)
    for i in np.unique(np.linspace(0, max(0, int(n * .8) - 1), looks).astype(int)):
        img, m = frames[i], maps[i]
        if m is None:
            continue
        h, w = img.shape[:2]
        for sign in (-1, 1):
            c = m.to_image([(.5, sign * 34)])[0]
            if not (np.isfinite(c).all() and -40 < c[0] < w + 40 and -40 < c[1] < h + 40):
                continue
            for r in (int(w * .035), int(w * .065), int(w * .1)):
                x0, y0 = int(np.clip(c[0] - r, 0, w - r)), int(np.clip(c[1] - r, 0, h - r))
                u, v, s = detector.ball(img[y0:y0 + 2 * r, x0:x0 + 2 * r])
                at = m.to_pitch([(u + x0, v + y0)])[0]
                if s > .02 and SPOT_X[0] < at[0] < SPOT_X[1] and SPOT_Y[0] < sign * at[1] < SPOT_Y[1]:
                    hits.append((s, i, *at))
    spots, left = [], hits
    while left and len(spots) < 3:   # takers often put the ball down twice
        best = None
        for s, i, x, y in left:
            same = [q for q in left if np.hypot(q[2] - x, q[3] - y) < .3]
            score = sum(q[0] for q in same)
            looks_seen = len({q[1] for q in same})
            if looks_seen > 1 and (score > .15 or looks_seen > 3) and (best is None or score > best[0]):
                best = (score, same)
        if best is None:
            break
        at = np.median([q[2:] for q in best[1]], axis=0)
        spots.append(((float(at[0]), float(at[1])), sorted({int(q[1]) for q in best[1]})))
        left = [q for q in left if q not in best[1]]
    return spots


def ball_radius(m, at):
    p = m.to_image([(at[0], at[1] - .5), (at[0], at[1] + .5), (at[0] - .5, at[1]), (at[0] + .5, at[1])])
    return max(2.0, .11 * max(np.linalg.norm(p[0] - p[1]), np.linalg.norm(p[2] - p[3])))


def _patches(frames, maps, spot, ids, size=33):
    """The spot in each frame, scaled so the ball is always 12 pixels wide."""
    out = {}
    for i in ids:
        c, k = maps[i].to_image([spot])[0], 6 / ball_radius(maps[i], spot)
        A = np.array([[k, 0, size / 2 - k * c[0]], [0, k, size / 2 - k * c[1]]])
        out[i] = cv2.cvtColor(cv2.warpAffine(frames[i], A, (size, size), flags=cv2.INTER_LINEAR), cv2.COLOR_BGR2LAB)
    return out


def find_kicks(frames, maps, spot, seen, most=4):
    """Frames where the ball may have just left, best first, and the ball's own colour.

    The ball is compared with how it looked while it sat there, so a boot or a
    sock of the same colour beside it does not pass for the ball.
    """
    n = len(frames)
    P = _patches(frames, maps, spot, range(min(seen), n))
    yy, xx = np.mgrid[:33, :33] - 16
    disc = (np.hypot(xx, yy) < 6.5).astype(np.float32)
    ref = np.median([P[i] for i in seen], axis=0).astype(np.float32)
    ring = (np.hypot(xx, yy) > 11)
    ground = np.median(ref[ring], axis=0)
    # centre the disc on the ball itself, which stands a little above its foot
    stand = cv2.filter2D(np.linalg.norm(ref - ground, axis=2), -1, disc / disc.sum())[9:24, 9:24]
    cy, cx = np.unravel_index(stand.argmax(), stand.shape)
    cy, cx = cy + 9, cx + 9
    box = np.s_[cy - 6:cy + 7, cx - 6:cx + 7]
    want, d = ref[box], disc[10:23, 10:23]
    scale = max(np.linalg.norm(want - ground, axis=2)[d > 0].mean(), 5)
    q = np.full(n, np.nan)
    for i, img in P.items():
        gap = [(np.linalg.norm(img[cy - 6 + dy:cy + 7 + dy, cx - 6 + dx:cx + 7 + dx].astype(np.float32) - want, axis=2) * d).sum() / d.sum()
               for dy in (-2, -1, 0, 1, 2) for dx in (-2, -1, 0, 1, 2)]
        u, v = maps[i].to_image([spot])[0]
        if 2 * ball_radius(maps[i], spot) < u < frames[i].shape[1] - 2 * ball_radius(maps[i], spot) and v < frames[i].shape[0]:
            q[i] = min(gap) / scale          # 0 looks the same, 1 is bare grass
    # A boot swinging through can hide the ball without it leaving, and a white
    # sock left in its place changes little, so offer every sharp change.
    def jump(k):
        a, b = q[max(min(seen), k - 4):k], q[k:k + 6]
        if np.isfinite(a).sum() < 2 or np.isfinite(b).sum() < 2:
            return -1.0
        return float(np.nanmedian(b) - np.nanmax(a))
    j = np.array([jump(k) if k > min(seen) else -1.0 for k in range(n)])
    ends = [k for k in range(1, n - 1) if j[k] > .04 and j[k] >= j[max(0, k - 3):k + 4].max()]
    ends = sorted(ends, key=lambda k: -j[k])
    colour = np.median(want[d > 0], axis=0)
    return [(k, bool(j[k] > .3)) for k in ends[:most]], colour


def specks(frames, maps, i, colour=None, gap=2):
    """Small bright things in frame i that were somewhere else a moment before and after."""
    img = frames[i]
    h, w = img.shape[:2]
    L = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    move = None
    for j in (i - gap, i + gap):
        if not 0 <= j < len(frames):
            continue
        A = maps[i].G @ np.linalg.inv(maps[j].G)
        other = cv2.warpPerspective(cv2.GaussianBlur(cv2.cvtColor(frames[j], cv2.COLOR_BGR2GRAY), (3, 3), 0),
                                    A, (w, h), borderMode=cv2.BORDER_REPLICATE)
        other = cv2.dilate(other, np.ones((3, 3), np.uint8))  # forgives small misalignment
        d = cv2.subtract(L, other)
        move = d if move is None else cv2.min(move, d)
    if move is None:
        return np.zeros((0, 3))
    c = maps[i].to_image([(6, -4), (6, 4), (2, 0), (10, 0)])
    size = np.linalg.norm(c[0] - c[1]) / 8 * .22 if np.isfinite(c).all() else w / 90
    n, _, st, ce = cv2.connectedComponentsWithStats((move > 22).astype(np.uint8))
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    tint = np.zeros(2) if colour is None else np.array(colour[1:], np.float32) - 128
    floor = 105 if colour is None else .5 * colour[0]
    out = []
    # A channel logo stays put on screen while the camera moves.
    j = i - gap if i >= gap else i + gap
    still = cv2.absdiff(L, cv2.GaussianBlur(cv2.cvtColor(frames[j], cv2.COLOR_BGR2GRAY), (3, 3), 0)) < 12
    slid = abs(cv2.perspectiveTransform(np.float32([[[w / 2, h / 2]]]), maps[i].G @ np.linalg.inv(maps[j].G))[0, 0]
               - (w / 2, h / 2)).max() > size / 2
    for k in range(1, n):
        ww, hh, a = st[k, 2:5]
        if slid and still[int(ce[k][1]), int(ce[k][0])]:
            continue
        if not (max(3, .2 * size**2) <= a and max(ww, hh) < 3.2 * size + 3 and min(ww, hh) >= 2):
            continue
        u, v = ce[k]
        l, *ab = lab[int(v), int(u)].astype(np.float32)
        # Blur mixes in some background, so the colour only has to be close.
        if l > floor and np.linalg.norm(np.array(ab) - 128 - tint) < 30:
            out.append((u, v, float(move[int(v), int(u)])))
    out.sort(key=lambda q: -q[2])
    return np.array(out[:60]).reshape(-1, 3)


def _curve(t, p, deg):
    A = np.vander(t, deg + 1, increasing=True)
    return np.linalg.lstsq(A, p, rcond=None)[0]


def _at(C, t):
    return np.vander(np.atleast_1d(t), len(C), increasing=True) @ C


def _smooth(t, p):
    """Typical distance of a chain of sightings from a smooth curve."""
    deg = 3 if len(t) > 7 else 2
    e = np.linalg.norm(_at(_curve(t - t[0], p, deg), t - t[0]) - p, axis=1)
    return float(np.sqrt((e**2).mean()))


def _extend(path, times, cands, order, tol, patience):
    """Carry a chain on in one direction with what the last few sightings predict."""
    keys = sorted(path, reverse=order[0] > order[-1] if len(order) > 1 else False)
    for i in order:
        if abs(times[i] - times[keys[-1]]) > patience:
            break
        near = keys[-8:]
        t = np.array([times[k] for k in near]) - times[i]
        guess = _at(_curve(t, np.array([path[k] for k in near]), 2 if len(near) > 5 else 1), 0)[0]
        c = cands.get(i)
        if c is None:
            continue
        d = np.linalg.norm(c - guess, axis=1)
        if d.min() < tol * (.7 + 5 * abs(times[i] - times[keys[-1]])):
            path[i] = c[d.argmin()]
            keys.append(i)


def find_flights(times, cands, metre, tol, first=0):
    """Specks that move fast and smoothly for a while, longest first.

    `cands` maps frame number to (n, 2) positions in one common frame, and
    `metre` is how many pixels a metre is there. Each answer maps frame number
    to position.
    """
    ids = sorted(i for i in cands if i >= first)
    out, used = [], set()
    for i in ids:
        for j in (i + 1, i + 2):
            if j not in cands:
                continue
            dt = times[j] - times[i]
            v = (cands[j][None] - cands[i][:, None]) / dt
            speed = np.linalg.norm(v, axis=2)
            for a, b in zip(*np.nonzero((speed > 9 * metre) & (speed < 70 * metre))):
                if (i, a, j, b) in used:
                    continue
                for k in (j + 1, j + 2):
                    if k not in cands:
                        continue
                    d = np.linalg.norm(cands[j][b] + v[a, b] * (times[k] - times[j]) - cands[k], axis=1)
                    if d.min() < tol * .8:
                        path = {i: cands[i][a], j: cands[j][b], k: cands[k][d.argmin()]}
                        _extend(path, times, cands, [q for q in ids if q > k], tol, .2)
                        if len(path) < 7:
                            break
                        back = dict(path)
                        _extend(back, times, cands, [q for q in ids[::-1] if q < i], tol, .2)
                        out.append(back)
                        # do not start again from every link of the same chain
                        ks = sorted(back)
                        for x, y in list(zip(ks, ks[1:])) + list(zip(ks, ks[2:])):
                            ax = np.linalg.norm(cands[x] - back[x], axis=1).argmin()
                            ay = np.linalg.norm(cands[y] - back[y], axis=1).argmin()
                            used.add((x, ax, y, ay))
                        break
    good = []
    for path in out:
        k = sorted(path)
        t, p = np.array([times[q] for q in k]), np.array([path[q] for q in k])
        full = len(k) / (k[-1] - k[0] + 1)
        gone = np.linalg.norm(p[-1] - p[0]) / metre      # metres it covered
        if len(k) >= 8 and full > .55 and gone > 5 and _smooth(t, p) < tol * .45:
            good.append((len(k) * full, path))
    good.sort(key=lambda q: -q[0])
    return [q[1] for q in good]


def _back(path, times, t):
    """Where a flight was at an earlier time, from its first sightings."""
    k = sorted(path)[:10]
    s = np.array([times[q] for q in k])
    return _at(_curve(s - s[0], np.array([path[q] for q in k]), 2), np.asarray(t) - s[0])


def _joins(path, times, t0, start):
    """How badly one smooth curve explains both the spot at t0 and the flight."""
    k = [q for q in sorted(path) if times[q] > t0][:20]
    if len(k) < 6:
        return np.inf
    t = np.array([times[q] for q in k]) - t0
    p = np.array([path[q] for q in k])
    w = np.r_[4.0, np.ones(len(k))][:, None]
    A = np.vander(np.r_[0, t], 4, increasing=True)
    C = np.linalg.lstsq(A * w, np.vstack([start, p]) * w, rcond=None)[0]
    e = np.linalg.norm(A @ C - np.vstack([start, p]), axis=1)
    # A ball slows a little in the air. It does not set off at a crawl and speed up.
    v0, v1 = np.linalg.norm(C[1]), np.linalg.norm(_curve(t - t[0], p, 2)[1])
    if t[0] > .15 and not .5 < v0 / max(v1, 1e-6) < 3:
        return np.inf
    return float(max(np.sqrt((e[1:]**2).mean()), e[0] / 2))


def _slips_away(times, maps, spot, kick, w, h):
    """True if the camera loses sight of the spot around the kick.

    A ball that leaves the picture looks just like a ball that was kicked.
    """
    near = [m.to_image([spot])[0] for t, m in zip(times, maps) if kick - .1 <= t <= kick + .25]
    inside = [.01 * w < u < .99 * w and .01 * h < v < .99 * h for u, v in near]
    return any(inside) and not all(inside)


def find(frames, times, maps, detector) -> Flight:
    """Everything about the ball in one corner: side, kick, flight and first touch."""
    out, n = Flight(), len(frames)
    h, w = frames[0].shape[:2]
    lost = lambda spot, t: _slips_away(times, maps, spot, t, w, h)
    options = []
    for spot, seen in find_spots(frames, maps, detector):
        kicks, colour = find_kicks(frames, maps, spot, seen)
        options += [(spot, k, sure, colour) for k, sure in kicks]
    mid = n // 2
    p = maps[mid].to_image([(6, -4), (6, 4)])
    metre = np.linalg.norm(p[0] - p[1]) / 8
    tol = max(4.0, frames[mid].shape[1] / 160)
    best = None
    colours = []
    for *_, c in options:
        if not any(np.abs(c - q).max() < 12 for q in colours):
            colours.append(c)
    for colour in colours[:2] + [None]:
        cands = {}
        for i in range(n):
            c = specks(frames, maps, i, colour)
            if len(c):
                q = np.c_[c[:, :2], np.ones(len(c))] @ (maps[mid].G @ np.linalg.inv(maps[i].G)).T
                cands[i] = q[:, :2] / q[:, 2:]
        for path in find_flights(times, cands, metre, tol)[:12]:
            first = times[min(path)]
            worth = len(path) + np.linalg.norm(path[max(path)] - path[min(path)]) / metre
            # Does it come from a ball that has just left its spot?
            for spot, k, sure, _ in options:
                t0 = (times[k - 1] + times[k]) / 2
                gap = first - t0
                if not -.1 < gap < 1.1:
                    continue
                miss = _joins(path, times, t0, maps[mid].to_image([spot])[0]) / tol
                if miss < 1.0:
                    key = worth + 6 - 12 * miss - 12 * max(gap, 0)
                    if best is None or key > best[0]:
                        best = (key, spot, t0, path, True)
            # Or, failing that, from either corner at all?
            t = np.arange(first - .6, first + .1, 1 / 60)
            way = _back(path, times, t)
            for sign in (-1, 1):
                y = np.arange(31, 38.1, .5)
                strip = maps[mid].to_image(np.c_[np.full(len(y), .5), sign * y])
                if np.isnan(strip).any():
                    continue
                d = np.linalg.norm(way[:, None] - strip[None], axis=2) / metre
                a, b = np.unravel_index(d.argmin(), d.shape)
                toward = (path[max(path)] - path[min(path)]) @ (maps[mid].to_image([(6, 0)])[0] - strip[b])
                if d[a, b] < 1.5 and toward > 0:
                    key = worth - 3 * d[a, b] - 12 * max(first - t[a], 0)
                    if best is None or key > best[0]:
                        best = (key, (.5, float(sign * y[b])), float(t[a]), path,
                                len(path) >= 18 and first - t[a] < .3)
    if best is None:
        if options:                      # a kick, but the ball was lost after it
            spot, k, sure, _ = max(options, key=lambda q: (q[2], q[1]))
            out.spot, out.side = spot, "L" if spot[1] < 0 else "R"
            out.kick, out.kick_sure = float((times[k - 1] + times[k]) / 2), sure and not lost(spot, (times[k - 1] + times[k]) / 2)
        return out
    _, spot, kick, path, sure = best
    out.spot, out.side = spot, "L" if spot[1] < 0 else "R"
    out.kick, out.kick_sure = float(max(kick, times[0])), sure and not lost(spot, kick)
    out.seen = []
    for i in sorted(path):
        q = maps[i].G @ np.linalg.inv(maps[mid].G) @ (*path[i], 1)
        if times[i] >= out.kick:
            out.seen.append((float(times[i]), float(q[0] / q[2]), float(q[1] / q[2])))
    _reach(out, frames, times, maps, detector, path, mid, metre)
    return out


def _reach(out, frames, times, maps, detector, path, mid, metre):
    """First touch: where the flight meets a player, following on a little if the
    ball was lost against the crowd just before."""
    last = max(path)
    keys = sorted(path)[-12:]
    s = np.array([times[k] for k in keys])
    C = _curve(s - s[-1], np.array([path[k] for k in keys]), 2)
    out.end, out.contact = out.seen[-1], out.seen[-1][0]
    for i in range(last, len(frames)):
        if times[i] - times[last] > .6:
            break
        p = path[i] if i in path else _at(C, times[i] - s[-1])[0]
        q = maps[i].G @ np.linalg.inv(maps[mid].G) @ (*p, 1)
        u, v = q[:2] / q[2]
        for d in detector(frames[i], maps[i]):
            x1, y1, x2, y2 = d.box
            r = .25 * (x2 - x1)
            if d.score > .3 and x1 - r < u < x2 + r and y1 - .15 * (y2 - y1) < v < y2:
                out.end, out.contact = (float(times[i]), float(u), float(v)), float(times[i])
                out.contact_sure = True
                return
