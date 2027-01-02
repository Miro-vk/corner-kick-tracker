"""Step 4: sort players into teams by what they wear.

A still picture only allows a quick look: k-means on the average shirt colour,
with grass masked out (TeamModel). The same model helps the tracker keep
crossing players apart.

A clip shows each player many times, so once the runs are known the teams are
settled again from whole runs (Kits). That compares the full mix of colours in
the shirt and the shorts, because stripes average out to a grey nobody wears,
and it trusts the frames where nobody stands in the way.

Players who match neither team (keepers, the referee) are marked "other".
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

TEAMS = ("A", "B")


def shirt_colour(frame, box) -> np.ndarray | None:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    a, b = int(max(0, x1 + .22 * w)), int(x2 - .22 * w) + 1
    c, d = int(max(0, y1 + .17 * h)), int(y1 + .48 * h) + 1
    crop = frame[c:d, a:b]
    if crop.size < 30:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    grass = (hsv[..., 0] > 32) & (hsv[..., 0] < 88) & (hsv[..., 1] > 70)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[~grass]
    if len(lab) < 12:
        return None
    v = lab.astype(np.float32)
    # Brightness counts for less than hue, since shadows change it.
    return np.array([v[:, 0].mean() * .6, v[:, 1].mean(), v[:, 2].mean()], np.float32)


class TeamModel:
    def __init__(self, centres: np.ndarray, radius: np.ndarray):
        self.centres, self.radius = centres, radius

    @classmethod
    def fit(cls, colours) -> "TeamModel | None":
        X = np.array([c for c in colours if c is not None], np.float32)
        if len(X) < 4:
            return None
        cv2.setRNGSeed(0)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, .1)
        best, best_score = None, 0.0
        # With exactly two groups, a keeper and referee in dark kit can become a
        # "team" while both real teams merge. So also try three and four groups
        # and keep the pair that is large, tight and far apart.
        for k in range(2, min(4, len(X) - 1) + 1):
            _, lab, C = cv2.kmeans(X, k, None, crit, 10, cv2.KMEANS_PP_CENTERS)
            lab = lab.ravel()
            size = np.bincount(lab, minlength=k)
            spread = np.array([np.linalg.norm(X[lab == i] - C[i], axis=1).mean() for i in range(k)])
            for i in range(k):
                for j in range(i):
                    gap = np.linalg.norm(C[i] - C[j])
                    score = min(size[i], size[j]) * gap / (spread[i] + spread[j] + 8)
                    if score > best_score:
                        best_score, best = score, (C[[i, j]], spread[[i, j]], gap)
        if best is None:
            return None
        C, spread, gap = best
        r = np.clip(3 * spread, .3 * gap, .5 * gap)
        # Brighter shirt first, so the labels do not depend on player order.
        order = np.argsort(-C[:, 0])
        return cls(C[order], r[order])

    def like(self, other: "TeamModel") -> "TeamModel":
        """Keep the same A and B as an earlier model of the same teams."""
        a = np.linalg.norm(self.centres - other.centres, axis=1).sum()
        b = np.linalg.norm(self.centres[::-1] - other.centres, axis=1).sum()
        return self if a <= b else TeamModel(self.centres[::-1], self.radius[::-1])

    def assign(self, colour) -> str:
        if colour is None:
            return "other"
        d = np.linalg.norm(self.centres - colour, axis=1)
        i = int(d.argmin())
        return TEAMS[i] if d[i] <= self.radius[i] else "other"


# ------------------------------------------------------------------ whole runs
_BINS = (10, 20, 20)                         # lightness, green-red, blue-yellow
_ZONES = ((.17, .46), (.5, .66))             # shirt and shorts, as shares of the box height
_SAY = np.array([1.0, .4])                   # how much each zone counts
FIT = .75                                    # less like either team than this share of a typical member: "other"


@dataclass
class Look:
    """One sighting of one player."""
    mix: np.ndarray            # (2, bins) share of each colour in the shirt and the shorts
    seen: np.ndarray           # (2,) whether that zone could be read
    colour: np.ndarray | None  # average shirt colour
    clear: float               # 1 when nobody is in the way


def _mix(frame, box, zone):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    crop = frame[int(max(0, y1 + zone[0] * h)):int(y1 + zone[1] * h) + 1,
                 int(max(0, x1 + .28 * w)):int(x1 + .72 * w) + 1]
    if crop.size < 30:
        return None, None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    grass = (hsv[..., 0] > 32) & (hsv[..., 0] < 88) & (hsv[..., 1] > 70)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[~grass].astype(int)
    if len(lab) < max(6, .15 * grass.size):
        return None, None
    a, b = (np.clip((lab[:, i] - 68) // 6, 0, 19) for i in (1, 2))
    at = np.ravel_multi_index((lab[:, 0] * 10 // 256, a, b), _BINS)
    return np.bincount(at, minlength=np.prod(_BINS)).astype(np.float32) / len(lab), lab.mean(0) * (.6, 1, 1)


def look(frame, box, others=()) -> Look:
    """What a player is wearing, and how much someone else covers it."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    body, hidden = (x1 + .25 * w, y1 + .1 * h, x2 - .25 * w, y1 + .65 * h), 0.0
    for q in others:
        if q is box or np.allclose(q, box):
            continue
        a, b = min(q[2], body[2]) - max(q[0], body[0]), min(q[3], body[3]) - max(q[1], body[1])
        if a > 0 and b > 0:      # someone standing nearer the camera hides more
            hidden = max(hidden, a * b / (.275 * w * h) * (1 if q[3] > y2 else .4))
    got = [_mix(frame, box, z) for z in _ZONES]
    mix = np.stack([np.zeros(np.prod(_BINS), np.float32) if m is None else m for m, _ in got])
    return Look(mix, np.array([m is not None for m, _ in got]), got[0][1], float(np.exp(-5 * hidden)))


def _together(looks):
    """Several sightings as one: smoothed colour mixes, ready to compare."""
    w = np.array([k.clear for k in looks])[:, None] * np.array([k.seen for k in looks])
    total = np.einsum("nz,nzb->zb", w, np.stack([k.mix for k in looks])) / np.maximum(w.sum(0), 1e-9)[:, None]
    out = np.stack([np.sqrt(gaussian_filter(t.reshape(_BINS), 1.0)).ravel() for t in total])
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def _middle(v, w):
    i = np.argsort(v)
    c = np.cumsum(w[i])
    return v[i][np.searchsorted(c, c[-1] / 2)]


def _alike(a, kits):
    """How alike each look is to each kit, 0 to 1."""
    has = (np.linalg.norm(a, axis=-1) > 0) * _SAY
    return np.stack([((a * k).sum(-1) * has).sum(-1) / np.maximum(has.sum(-1), 1e-9) for k in kits], -1)


class Kits:
    """Both teams' kits, learned from every run in the clip."""

    def __init__(self, kits, typical, second=None):
        self.kits, self.typical = kits, typical
        self.second = second    # the same two kits learned another way, to check a reading against

    @classmethod
    def sort(cls, runs) -> "tuple[Kits | None, list[str]]":
        """Learn the kits from a list of runs (each a list of looks) and name each run's team."""
        ok = [i for i, r in enumerate(runs) if any(k.colour is not None for k in r)]
        names = ["other"] * len(runs)
        if len(ok) < 4:
            return None, names
        X = []
        for i in ok:
            r = [k for k in runs[i] if k.colour is not None]
            c, w = np.array([k.colour for k in r]), np.array([k.clear for k in r])
            X.append([_middle(c[:, j], w) for j in range(3)])
        X, side = np.array(X, np.float32), None
        side, C = _two_groups(X)
        if side is None:
            return None, names
        A = np.stack([_together(runs[i]) for i in ok])
        for _ in range(8):
            kits = np.stack([np.sqrt((A[side == t] ** 2).mean(0)) for t in (0, 1)])
            kits /= np.maximum(np.linalg.norm(kits, axis=2, keepdims=True), 1e-9)
            s = _alike(A, kits)
            new = s.argmax(1)
            typical = np.array([np.median(s[new == t, t]) if (new == t).any() else 1.0 for t in (0, 1)])
            new[s.max(1) < FIT * typical[new]] = -1
            if (new == side).all() or not ((new == 0).any() and (new == 1).any()):
                break
            side = new
        # Brighter shirt first, so the labels do not depend on player order.
        if np.median(X[side == 0, 0]) < np.median(X[side == 1, 0]):
            side = np.where(side < 0, -1, 1 - side)
            kits, typical = kits[::-1], typical[::-1]
        for i, t in zip(ok, side):
            names[i] = TEAMS[t] if t >= 0 else "other"
        return cls(kits, typical), names

    def swapped(self, other) -> bool:
        """Whether our A is the other's B."""
        like = np.einsum("azb,czb->ac", self.kits, other.kits)
        return bool(like[0, 1] + like[1, 0] > like[0, 0] + like[1, 1])

    def judge(self, looks) -> tuple[str | None, float]:
        """The nearer kit for someone seen a few times, and by how much (0 to 1)."""
        looks = [k for k in looks if k.seen.any()]
        if not looks:
            return None, 0.0
        s = _alike(_together(looks), self.kits) / self.typical
        i = int(s.argmax())
        return (TEAMS[i], float(s[i] - s[1 - i])) if s[i] >= .8 * FIT else (None, 0.0)


def _two_groups(X):
    """The two teams among average shirt colours: group 0, 1 or -1 for each."""
    cv2.setRNGSeed(0)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, .1)
    best, C = 0.0, None
    for k in range(2, min(6, len(X) - 1) + 1):
        _, lab, c = cv2.kmeans(X, k, None, crit, 20, cv2.KMEANS_PP_CENTERS)
        lab = lab.ravel()
        n = np.bincount(lab, minlength=k)
        spread = np.array([np.linalg.norm(X[lab == i] - c[i], axis=1).mean() for i in range(k)])
        for i in range(k):
            for j in range(i):
                gap = np.linalg.norm(c[i] - c[j])
                score = min(n[i], n[j]) * (n[i] + n[j]) ** .5 * gap / (spread[i] + spread[j] + 10)
                if score > best:
                    best, C = score, c[[i, j]]
    if C is None:
        return None, None
    for _ in range(5):
        d = np.linalg.norm(X[:, None] - C[None], axis=2)
        side = np.where(d.min(1) > .6 * np.linalg.norm(C[0] - C[1]), -1, d.argmin(1))
        C = np.array([np.median(X[side == t], axis=0) if (side == t).any() else C[t] for t in (0, 1)])
    return (side, C) if (side == 0).any() and (side == 1).any() else (None, None)
