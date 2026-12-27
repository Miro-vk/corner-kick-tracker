"""Step 5b: join detections into runs.

Matching happens in metres on the pitch, so camera movement does not look like
player movement. Following ByteTrack, confident detections are matched first and
weak ones are then used to keep existing players alive through a crowd.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment

MAX_SPEED = 9.5  # m/s


@dataclass
class Track:
    id: int
    t: list[float]
    xy: list[np.ndarray]
    votes: dict[str, int] = field(default_factory=dict)
    v: np.ndarray = field(default_factory=lambda: np.zeros(2))

    @property
    def team(self) -> str:
        return max(self.votes, key=self.votes.get) if self.votes else "other"

    def predict(self, t):
        # Trust the speed less the longer a player has been out of sight.
        dt = t - self.t[-1]
        return self.xy[-1] + self.v * min(dt, .5)

    def add(self, t, xy, team):
        dt = t - self.t[-1]
        if dt > 0:
            v = (xy - self.xy[-1]) / dt
            v *= min(1, MAX_SPEED / (np.linalg.norm(v) + 1e-9))
            self.v = .75 * self.v + .25 * v
        self.t.append(t); self.xy.append(xy)
        self.votes[team] = self.votes.get(team, 0) + 1

    def path(self, smooth_s=.15) -> np.ndarray:
        """Smoothed positions, one row (t, x, y) per sighting."""
        t, p = np.array(self.t), np.array(self.xy)
        if len(t) > 3:
            sig = smooth_s / max(np.median(np.diff(t)), 1e-3)
            p = gaussian_filter1d(p, sig, axis=0, mode="nearest")
        return np.c_[t, p]


class Tracker:
    def __init__(self, high=.45, patience=.8, slack=.9):
        self.high, self.patience, self.slack = high, patience, slack
        self.live: list[Track] = []
        self.done: list[Track] = []

    def update(self, t, xy, teams, scores):
        xy, scores = np.asarray(xy, float).reshape(-1, 2), np.asarray(scores, float)
        gone = [k for k in self.live if t - k.t[-1] > self.patience]
        self.done += gone
        self.live = [k for k in self.live if t - k.t[-1] <= self.patience]
        strong = [i for i in range(len(xy)) if scores[i] >= self.high]
        weak = [i for i in range(len(xy)) if scores[i] < self.high]
        left = self._match(t, self.live, strong, xy, teams)
        unmatched = [k for k in self.live if k.t[-1] < t]
        self._match(t, unmatched, weak, xy, teams)
        for i in left:
            k = Track(len(self.live) + len(self.done), [t], [xy[i]])
            k.votes[teams[i]] = 1
            self.live.append(k)

    def _match(self, t, tracks, idx, xy, teams):
        if not tracks or not idx:
            return idx
        cost = np.full((len(tracks), len(idx)), 1e6)
        for a, k in enumerate(tracks):
            gate = self.slack + MAX_SPEED * (t - k.t[-1]) * .6
            p = k.predict(t)
            for b, i in enumerate(idx):
                d = np.linalg.norm(p - xy[i])
                if d <= gate:
                    clash = {k.team, teams[i]} == {"A", "B"}
                    cost[a, b] = d + (1.5 if clash else 0)
        used = set()
        for a, b in zip(*linear_sum_assignment(cost)):
            if cost[a, b] < 1e6:
                tracks[a].add(t, xy[idx[b]], teams[idx[b]])
                used.add(idx[b])
        return [i for i in idx if i not in used]

    def runs(self, min_seconds=.6) -> list[Track]:
        return [k for k in self.done + self.live if k.t[-1] - k.t[0] >= min_seconds]


def follow(frames, pitch, detector, times=None):
    """Run detection, teams, camera and tracking over a clip.

    `frames` yields (seconds, image) and `pitch` is the map for the first frame.
    Returns the tracks and the pitch map at the last frame.
    """
    from .camera import CameraTracker
    from .teams import TeamModel, shirt_colour
    cam = model = None
    tr = Tracker()
    for t, img in frames:
        if cam is not None:
            pitch = cam.update(img, last_boxes)
        dets = detector(img, pitch, min_score=.15)
        last_boxes = [d.box for d in dets]
        if cam is None:
            cam = CameraTracker(img, pitch, last_boxes)
        cols = [shirt_colour(img, d.box) for d in dets]
        if model is None:
            model = TeamModel.fit([c for c, d in zip(cols, dets) if d.score > .25])
        teams = [model.assign(c) if model else "other" for c in cols]
        tr.update(t, pitch.to_pitch([d.foot for d in dets]) if dets else [], teams,
                  [d.score for d in dets])
    return tr, pitch
