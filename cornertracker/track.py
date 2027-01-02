"""Step 5b: join detections into runs.

Matching happens in metres on the pitch, so camera movement does not look like
player movement. Each player has a Kalman filter that knows how uncertain every
sighting is: from a broadcast camera, depth is much less certain than side to
side. Following ByteTrack, confident detections are matched first and weak ones
then keep existing players alive through a crowd.

A clip is followed twice. The first pass finds out what each team wears, and the
second uses that to stop two players who cross from swapping markers (`again`).
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .teams import Kits, TeamModel, look, shirt_colour

MAX_SPEED = 9.5  # m/s
ACCEL = 5.0      # m/s^2, how sharply players change speed
GATE = 13.8      # chi-square, 2 degrees of freedom, 99.9%
NEVER = 1e6
CLEAR = .1       # how far a sighting must lean to one kit, allowing for anyone in the way, to rule out the other team
SHARED = .17     # seconds over which one sighting repeats the last one's mistake
NEW = 5          # a run with fewer sightings than this is still unproven
FAINT = .35      # detector score that can start a run once the kits are known, .45 before that


@dataclass
class Track:
    id: int
    t: list[float]
    z: list[np.ndarray]                 # sightings
    R: list[np.ndarray]                 # their covariances
    votes: dict[str, float] = field(default_factory=dict)
    box: tuple | None = None
    s: np.ndarray = None                # x, y, vx, vy
    P: np.ndarray = None
    looks: list = field(default_factory=list)
    side: str | None = None             # settled from the whole run
    ids: list = None                    # every broken-off piece this run was joined from

    def __post_init__(self):
        self.ids = self.ids or [self.id]
        if self.s is None:
            self.s = np.r_[self.z[0], 0, 0]
            self.P = _blocks(self.R[0], np.eye(2) * 3.0**2)

    @property
    def team(self) -> str:
        if self.side:
            return self.side
        return max(self.votes, key=self.votes.get) if self.votes else "other"

    def predict(self, t):
        F, Q = _motion(t - self.t[-1])
        s = F @ self.s
        speed = np.linalg.norm(s[2:])
        if speed > MAX_SPEED:
            s[2:] *= MAX_SPEED / speed
        return s, F @ self.P @ F.T + Q

    def add(self, t, z, R, team, box=None, look=None, weight=1.0):
        s, P = self.predict(t)
        K = P[:, :2] @ np.linalg.inv(P[:2, :2] + R)
        self.s, self.P = s + K @ (z - s[:2]), P - K @ P[:2]
        self.t.append(t); self.z.append(z); self.R.append(R)
        self.votes[team] = self.votes.get(team, 0) + weight
        self.box = box
        if look is not None:
            self.looks.append(look)

    def path(self) -> np.ndarray:
        """Best estimate at each sighting, one row (t, x, y).

        A filter run forwards then backwards, so every position uses what came
        after it as well as before.
        """
        s, P, fwd = np.r_[self.z[0], 0, 0], _blocks(self.R[0], np.eye(2) * 9.0), []
        for i in range(len(self.t)):
            F, Q = _motion(self.t[i] - self.t[i - 1] if i else 0.0)
            sp, Pp = F @ s, F @ P @ F.T + Q
            if i:
                K = Pp[:, :2] @ np.linalg.inv(Pp[:2, :2] + self.R[i])
                s, P = sp + K @ (self.z[i] - sp[:2]), Pp - K @ Pp[:2]
            fwd.append((s, P, sp, Pp, F))
        out = [fwd[-1][0]]
        for i in range(len(fwd) - 2, -1, -1):
            s, P = fwd[i][:2]
            _, _, sp, Pp, F = fwd[i + 1]
            out.append(s + P @ F.T @ np.linalg.pinv(Pp) @ (out[-1] - sp))
        return np.c_[self.t, np.array(out[::-1])[:, :2]]


def _motion(dt):
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    a = np.array([dt * dt / 2, dt])
    q = np.outer(a, a) * ACCEL**2
    return F, np.kron(q, np.eye(2))


def _blocks(A, B):
    P = np.zeros((4, 4))
    P[:2, :2], P[2:, 2:] = A, B
    return P


class Tracker:
    def __init__(self, high=.45, patience=1.2, known=None):
        self.high, self.patience = high, patience
        self.known = known                  # kits learned on an earlier pass
        self.live: list[Track] = []
        self.done: list[Track] = []
        self.kits = None                    # both teams' kits, known once runs() is called
        self.early: Tracker | None = None
        self.last = None                    # time of the frame before

    def update(self, t, xy, teams, scores, cov=None, boxes=None, looks=None):
        xy, scores = np.asarray(xy, float).reshape(-1, 2), np.asarray(scores, float)
        cov = np.tile(np.eye(2) * .04, (len(xy), 1, 1)) if cov is None else np.asarray(cov)
        cov = cov + np.eye(2) * .15**2  # feet are never exactly under the player
        # Frames close together see the same blur or the same half-hidden body, so they
        # agree with each other more than they are right. Count each for less.
        self.less = 1 if self.last is None else max(1, SHARED / max(t - self.last, 1e-3))
        cov, self.last = cov * self.less, t
        sure = [0.0] * len(xy)
        if self.known and looks:
            judged = [self.known.judge([k]) for k in looks]
            teams = [name or "other" for name, _ in judged]
            sure = [lean * k.clear for (_, lean), k in zip(judged, looks)]
        obs = [(xy[i], cov[i], (teams[i], sure[i]), boxes[i] if boxes is not None else None, looks[i] if looks else None) for i in range(len(xy))]
        self.done += [k for k in self.live if t - k.t[-1] > self.patience]
        self.live = [k for k in self.live if t - k.t[-1] <= self.patience]
        # Established players choose first, so a second box on one of them cannot start
        # a new run and then take the player over.
        left = [i for i in range(len(obs)) if scores[i] >= self.high]
        for some in ([k for k in self.live if len(k.t) >= NEW], [k for k in self.live if len(k.t) < NEW]):
            left = self._match(t, some, left, obs)
        rest = [k for k in self.live if k.t[-1] < t]
        self._match(t, rest, [i for i in range(len(obs)) if scores[i] < self.high], obs)
        for i in left:
            z, R, (team, sure), box, look = obs[i]
            # A second box on a player who already has one is not a new player.
            # Unless it is plainly the other team: then it is someone marking them.
            if any(k.t[-1] == t and np.linalg.norm(k.z[-1] - z) < .6
                   and not (sure >= CLEAR and {team, k.team} == {"A", "B"}) for k in self.live):
                continue
            self.live.append(Track(len(self.live) + len(self.done), [t], [z], [R], {team: self._weight(sure)}, box, looks=[look] if look else []))

    def _weight(self, sure):
        return .05 + sure if self.known else 1.0

    def _match(self, t, tracks, idx, obs):
        if not tracks or not idx:
            return idx
        cost = np.full((len(tracks), len(idx)), NEVER)
        for a, k in enumerate(tracks):
            s, P = k.predict(t)
            reach = 1.0 + MAX_SPEED * (t - k.t[-1])
            for b, i in enumerate(idx):
                z, R, (team, sure), box, look = obs[i]
                d, S = z - s[:2], P[:2, :2] + R
                m = d @ np.linalg.solve(S, d)
                if m > GATE or np.linalg.norm(z - k.z[-1]) > reach + 2 * np.sqrt(np.trace(R) / self.less):
                    continue
                # The usual likelihood cost. The log term stops a lost, very
                # uncertain track from stealing someone else's detection.
                c = m + np.log(np.linalg.det(S))
                if sure >= CLEAR and {team, k.team} == {"A", "B"}:
                    continue  # plainly the other kit, so leave this player unseen for now
                if team != k.team:
                    c += 9 if "other" not in (team, k.team) else 4
                cost[a, b] = c
        # Leaving a pair unmatched must beat a poor match, so shift costs down.
        used = set()
        for a, b in zip(*linear_sum_assignment(np.where(cost < NEVER, cost - 100, 0))):
            if cost[a, b] < NEVER:
                z, R, (team, sure), box, look = obs[idx[b]]
                tracks[a].add(t, z, R, team, box, look, self._weight(sure))
                used.add(idx[b])
        return [i for i in idx if i not in used]

    def runs(self, min_seconds=.6) -> list[Track]:
        ks = stitch(self.done + self.live)
        need = 4
        if self.known:  # the kit is known, so a player glimpsed in a crowd can be trusted sooner
            need, min_seconds = 3, min(min_seconds, .4)
        ks = [k for k in ks if k.t[-1] - k.t[0] >= min_seconds and len(k.t) >= need]
        if any(k.looks for k in ks):
            self.kits, names = Kits.sort([k.looks for k in ks])
            if self.known:
                # Keep the first pass's letters, and its kits: they were learned from messier
                # runs, which makes them better at reading a small, blurred corner taker.
                # This pass's own are kept too, as a second opinion on that taker.
                own = self.kits
                if own and own.swapped(self.known):
                    names = [{"A": "B", "B": "A"}.get(n, n) for n in names]
                    own = Kits(own.kits[::-1], own.typical[::-1])
                self.kits = own and Kits(self.known.kits, self.known.typical, own)
            for k, name in zip(ks, names):
                k.side = name if self.kits else None
        return ks


def stitch(tracks, max_gap=1.6):
    """Join a run that broke off with the one that picks it up again."""
    tracks = sorted(tracks, key=lambda k: k.t[0])
    while True:
        best = None
        for a in tracks:
            for b in tracks:
                gap = b.t[0] - a.t[-1]
                if a is b or not 0 < gap <= max_gap or {a.team, b.team} == {"A", "B"}:
                    continue
                s, P = a.predict(b.t[0])
                d, S = b.z[0] - s[:2], P[:2, :2] + b.R[0]
                m = d @ np.linalg.solve(S, d)
                if m < 6 and np.linalg.norm(d) < 3 and (best is None or m < best[0]):
                    best = (m, a, b)
        if best is None:
            return tracks
        _, a, b = best
        for v, n in b.votes.items():
            a.votes[v] = a.votes.get(v, 0) + n
        a.looks, a.ids = a.looks + b.looks, a.ids + b.ids
        a.t, a.z, a.R, a.s, a.P, a.box = a.t + b.t, a.z + b.z, a.R + b.R, b.s, b.P, b.box
        tracks = [k for k in tracks if k is not b]


def follow(frames, pitch, detector, full_every=6, progress=None, known=None, mark=None):
    """Run detection, teams, camera and tracking over a clip.

    `frames` yields (seconds, image) and `pitch` is the map for the first frame.
    If the map is already `known` for every frame, the camera is not followed again.
    The whole penalty area is searched every `full_every` frames. In between,
    only the areas around known players are, which is several times faster.
    Returns the tracks and the pitch map at each time. With `mark`, the tracks as
    they stood after that many frames are kept in `.early`, untouched by what follows.
    """
    from .camera import CameraTracker
    cam = model = None
    tr, maps, seen, sightings = Tracker(), [], [], []
    for n, (t, img) in enumerate(frames):
        if known is not None:
            pitch = known[n]
        elif cam is not None:
            pitch = cam.update(img, last)
        near = None
        if n % full_every and tr.live:
            near = [_ahead(k, t, pitch) for k in tr.live if t - k.t[-1] < .6 and k.box]
            near = [b for b in near if b is not None]
        dets = detector(img, pitch, min_score=.15, near=near)
        last = [d.box for d in dets]
        if cam is None and known is None:
            cam = CameraTracker(img, pitch, last)
        cols = [shirt_colour(img, d.box) for d in dets]
        if n < 4:  # learn the shirts from the first few frames, then lock them
            seen += [c for c, d in zip(cols, dets) if d.score > .25]
            new = TeamModel.fit(seen)
            model = new.like(model) if new and model else new or model
        teams = [model.assign(c) if model else "other" for c in cols]
        feet = [d.foot for d in dets]
        sightings.append((t, pitch.to_pitch(feet) if dets else [], teams, [d.score for d in dets],
                          pitch.spread(feet) if dets else None, last,
                          [look(img, b, last) for b in last]))
        tr.update(*sightings[-1])
        maps.append((t, pitch))
        if mark == n + 1:
            tr.early = deepcopy(tr)
        if progress:
            progress(t)
    return again(tr, sightings, mark), maps


def again(tr, sightings, mark=None):
    """Follow the same sightings a second time, now that both kits are known.

    The first pass only has a rough idea of the shirts, so when two players cross
    and one is hidden, their marker can move to the other. This time a sighting that
    is plainly one team is never given to a player of the other.
    """
    kits = deepcopy(tr.early or tr)
    kits.runs()
    if kits.kits is None:
        return tr
    # The kits also make a faint sighting easier to trust, so it can start a run sooner.
    new = Tracker(high=FAINT, known=kits.kits)
    for n, s in enumerate(sightings):
        new.update(*s)
        if mark == n + 1:
            new.early = deepcopy(new)
    return new


def _ahead(k, t, pitch):
    """Where a player's box should be now, given their run and the camera."""
    s, _ = k.predict(t)
    p = pitch.to_image([s[:2]])[0]
    if not np.isfinite(p).all():
        return None
    x1, y1, x2, y2 = k.box
    return p[0] - (x2 - x1) / 2, p[1] - (y2 - y1), p[0] + (x2 - x1) / 2, p[1]
