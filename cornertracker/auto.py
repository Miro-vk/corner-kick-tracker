"""Do the whole job from a clip alone, and say which parts are uncertain."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import autopitch, ball
from .camera import CameraLost, CameraTracker
from .pitch import PitchMap

SURE = .7      # single-frame mappings below this were sometimes wrong in testing
MOST, WORN = 4, .6   # with worn paint, this many frames of five must agree, one of them this clear
_GRID = np.array([(0, -9.), (0, 9.), (16.5, -9.), (16.5, 9.), (5.5, 0)])


@dataclass
class Shot:
    first: int                  # frame number where this shot starts
    maps: list                  # one PitchMap per frame
    sure: bool


class NoPitch(RuntimeError):
    """The markings could not be found."""


def shots(frames, tick=lambda f: None):
    """How the camera moved, as one homography per frame, split where the shot cuts."""
    out, cam, n = [], None, len(frames)
    still = PitchMap(np.eye(3), (0, 0))
    for i in range(n):
        tick(i / n)
        try:
            if cam is None:
                cam = CameraTracker(frames[i], still)
                out.append((i, [np.eye(3)]))
            else:
                G = cam.update(frames[i]).G
                out[-1][1].append(G / G[2, 2])
        except CameraLost:
            try:
                cam = CameraTracker(frames[i], still)
                out.append((i, [np.eye(3)]))
            except CameraLost:
                cam = None
    return out


def graphics(frames, first, moves, width=autopitch.WORK):
    """Captions and logos: things that stay put on screen while the camera turns."""
    n = len(moves)
    pick = np.unique(np.linspace(0, n - 1, 9).astype(int))
    img = [frames[first + i] for i in pick]
    h, w = img[0].shape[:2]
    size = (width, round(h * width / w))
    g = np.array([cv2.cvtColor(cv2.resize(f, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY) for f in img], np.float32)
    centre = np.array([w / 2, h / 2, 1.0])
    at = np.array([(moves[i] @ centre)[:2] / (moves[i] @ centre)[2] for i in pick]) * width / w
    out = np.zeros(size[::-1], np.uint8)
    # A caption may come and go, so look at a few frames in a row at a time.
    for a in range(len(pick) - 2):
        if np.ptp(at[a:a + 3], axis=0).max() < 6:
            continue
        still = np.ptp(g[a:a + 3], axis=0) < 12
        edge = cv2.morphologyEx(g[a + 1], cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 60
        out |= (still & edge).astype(np.uint8)
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(out)
    big = st[:, 4] > 500
    big[0] = False
    out = big[lab].astype(np.uint8)
    return cv2.dilate(out, np.ones((9, 9), np.uint8)) > 0


def steady(frames, first, moves, i, reach=12, step=3, width=autopitch.WORK):
    """Frame i with its neighbours laid over it: players fade and faint lines stand out."""
    h, w = frames[first + i].shape[:2]
    s = width / w
    S, size = np.diag([s, s, 1.0]), (width, round(h * s))
    stack = []
    for j in range(max(0, i - reach), min(len(moves), i + reach + 1), step):
        A = S @ moves[i] @ np.linalg.inv(moves[j])
        # shrink first, so thin lines are averaged and not skipped over
        small = cv2.resize(frames[first + j], size, interpolation=cv2.INTER_AREA)
        stack.append(cv2.warpPerspective(small, A @ np.linalg.inv(S), size, borderMode=cv2.BORDER_REPLICATE))
    return np.median(stack, axis=0).astype(np.uint8)


def map_shot(frames, first, moves, detector, tick=lambda f: None, tries=(.1, .45, .8, .28, .62), finder=None):
    """Map several frames separately and keep the answer they agree on.

    Guesses from the goal frame, and from a trained model (finder) if there is
    one, are tried first because they are quick. If the frames do not clearly
    agree, every frame gets the full search.
    """
    n = len(moves)
    skip = graphics(frames, first, moves)
    if skip.mean() > .12:      # no caption is this big: the camera has hardly moved
        skip[:] = False
    seen, best = {}, []
    def look(i):
        if i not in seen:
            img = frames[first + i]
            s = img.shape[1] / autopitch.WORK
            view = steady(frames, first, moves, i)
            seen[i] = s, view, [np.array(d.box) / s for d in detector(img)], finder(view) if finder else []
        return seen[i]
    for search in (False, True):
        got = []
        for k, f in enumerate(tries):
            tick((k / len(tries) + search) / 2)
            i = min(n - 1, int(f * n))
            s, view, boxes, hints = look(i)
            r = autopitch.find(view, boxes, skip, hints, search)
            if r is None:
                continue
            got.append((r.score, i, np.linalg.inv(moves[i]) @ np.diag([s, s, 1.0]) @ r.pitch.G))   # as seen from the shot's first frame
            best = _agree(got, moves)
            top = max(best, key=lambda q: q[0])
            clear = sum(q[0] > SURE for q in got)
            # Two clear frames will do, or most of the frames if the paint is worn.
            if len(best) >= 2 and top[0] > SURE and 2 * sum(q[0] > SURE for q in best) > clear or len(best) >= MOST and top[0] > WORN:
                return Shot(first, _maps(moves, top[2]), True)
    if not best:
        raise NoPitch("The pitch lines were not clear enough to read.")
    return Shot(first, _maps(moves, max(best, key=lambda q: q[0])[2]), False)


def _agree(got, moves):
    """The strongest group of answers that put the box in the same place."""
    def places(q, i):
        p = np.c_[_GRID, np.ones(len(_GRID))] @ (moves[i] @ q[2]).T
        return p[:, :2] / p[:, 2:]
    def same(a, b):
        A, B = places(a, a[1]), places(b, a[1])
        size = max(np.linalg.norm(A[0] - A[1]), np.linalg.norm(A[2] - A[3]))   # 18 m
        return np.median(np.linalg.norm(A - B, axis=1)) < size / 18
    groups = [[b for b in got if same(a, b)] for a in got]
    return max(groups, key=lambda g: sum(q[0] for q in g))


def _maps(moves, G0):
    """One PitchMap per frame, from the map of the shot's first frame."""
    ref, out = np.array([9.0, 0.0, 1.0]), []
    for A in moves:
        G = A @ G0
        p = G @ ref
        out.append(PitchMap(G, tuple(p[:2] / p[2])))
    return out


def longest(parts):
    return max(parts, key=lambda p: len(p[1]))


def map_by_hand(clip, parts, pitch, t) -> Shot:
    """Carry a map made by hand at time t through the shot it belongs to."""
    i = clip.at(t)
    first, moves = next(p for p in parts if p[0] <= i < p[0] + len(p[1]))
    return Shot(first, _maps(moves, np.linalg.inv(moves[i - first]) @ pitch.G), True)


class _Part:
    """A run of frames that looks like a list of its own."""
    def __init__(self, clip, first, n):
        self.clip, self.first, self.n = clip, first, n
    def __len__(self):
        return self.n
    def __getitem__(self, i):
        return self.clip[self.first + range(self.n)[int(i)]]


def find_ball(clip, shot, detector) -> ball.Flight:
    n = len(shot.maps)
    return ball.find(_Part(clip, shot.first, n), clip.times[shot.first:shot.first + n], shot.maps, detector)


def taker(players, spot, reach=3.5):
    """Whoever is standing over the ball when it is kicked."""
    d = [np.hypot(p["x"] - spot[0], p["y"] - spot[1]) for p in players]
    return int(np.argmin(d)) if d and min(d) < reach else None


def _shares(img, box, centres):
    """How much of a player's top, and of the strip beside it, is each team's colour."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32) * (.6, 1, 1)
    near = np.stack([np.linalg.norm(lab - c, axis=2) for c in centres])
    reach = min(26, .5 * np.linalg.norm(centres[0] - centres[1]))
    hit = (near < reach) & (near == near.min(0))
    rows = slice(int(max(0, y1 + .12 * h)), int(y1 + .5 * h) + 1)
    def share(a, b):
        part = hit[:, rows, int(max(0, a)):int(max(0, b)) + 1]
        return part.mean((1, 2)) if part.size else np.zeros(2)
    out = [share(x1 - .7 * w, x1 - .15 * w), share(x2 + .15 * w, x2 + .7 * w)]
    return share(x1 + .1 * w, x2 - .1 * w), np.mean(out, axis=0)


def attacking(clip, shot, spot, kick, detector, teams, players):
    """Which team is taking it, and whether that is certain.

    The taker's shirt decides. They stand far from the rest, often in different
    light, so it is enough that the shirt is clearly nearer one team than the other.
    """
    votes = {"A": 0.0, "B": 0.0}
    if teams is not None and spot is not None:
        for t in np.arange(kick - .5, kick + .55, .15):
            i = clip.at(t)
            j = i - shot.first
            if not 0 <= j < len(shot.maps):
                continue
            m, img = shot.maps[j], clip[i]
            h, w = img.shape[:2]
            c = m.to_image([spot])[0]
            r = max(5 * ball.ball_radius(m, spot) / .11, .05 * w)
            x0, y0 = int(np.clip(c[0] - r, 0, w)), int(np.clip(c[1] - r, 0, h))
            crop = img[y0:int(np.clip(c[1] + r, 0, h)), x0:int(np.clip(c[0] + r, 0, w))]
            if min(crop.shape[:2]) < 40:
                continue
            best = np.zeros(2)       # one say per frame, from the clearest box
            for d in detector(crop):
                foot = m.to_pitch([(d.foot[0] + x0, d.foot[1] + y0)])[0]
                if d.score < .3 or np.hypot(*(foot - spot)) > 3.5:
                    continue
                inside, beside = _shares(crop, d.box, teams.centres)
                # Boards and crowd behind them can match a shirt too, so only
                # count what the player adds to the background.
                gain = inside - beside
                if gain.max() > max(.08, best.max()):
                    best = gain
            if best.max() > 0:
                votes["AB"[int(best.argmax())]] += float(best.max() - max(best.min(), 0))
    a, b = votes["A"], votes["B"]
    if max(a, b) > .3 and max(a, b) > 2 * min(a, b):
        return ("A" if a > b else "B"), True
    # Otherwise guess: defenders tend to stand nearer their own goal.
    x = {k: [p["x"] for p in players if p["team"] == k and p["x"] < 18 and not p.get("taker")] for k in "AB"}
    if min(map(len, x.values())) < 2:
        return None, False
    return max("AB", key=lambda k: np.median(x[k])), False


def touched(players, pitch, end):
    """The player the ball reached, judged in the picture since it is in the air."""
    best, near = None, 1.4
    for i, p in enumerate(players):
        e = p["end"]
        foot = pitch.to_image([(e["x"], e["y"])])[0]
        m = pitch.to_image([(e["x"], e["y"] - .5), (e["x"], e["y"] + .5), (e["x"] - .5, e["y"]), (e["x"] + .5, e["y"])])
        metre = max(np.linalg.norm(m[0] - m[1]), np.linalg.norm(m[2] - m[3]))
        if not np.isfinite(metre):
            continue
        # distance from the ball to the line from their feet to just above their head
        du, dv = (end[1] - foot[0]) / metre, (foot[1] - end[2]) / metre
        d = np.hypot(du, dv - np.clip(dv, 0, 2.0))
        if d < near:
            best, near = i, d
    return best
