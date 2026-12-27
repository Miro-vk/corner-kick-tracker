"""Step 4: sort players into teams by shirt colour.

K-means on the shirt colour, with grass masked out. The two team
colours are locked after the first frame and later players are matched to the
nearest one, so teams cannot swap halfway through a clip. Players who match
neither (keepers, the referee) are marked "other".
"""
from __future__ import annotations

import cv2
import numpy as np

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
