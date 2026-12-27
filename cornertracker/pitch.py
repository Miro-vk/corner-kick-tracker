"""Step 1: map pixels to metres.

Pitch coordinates: x is the distance from the goal line into the pitch, y runs
along the goal line with 0 at the centre of the goal. Negative y is the
attacking team's left when they face the goal. Only markings whose size is fixed
by the Laws of the Game are used, because pitch length and width vary.
"""
from __future__ import annotations

import cv2
import numpy as np

_ARC = float(np.sqrt(9.15**2 - 5.5**2))  # where the D meets the box line

MARKS: dict[str, tuple[float, float]] = {
    "box_goal_L": (0, -20.16), "box_L": (16.5, -20.16),
    "box_goal_R": (0, 20.16), "box_R": (16.5, 20.16),
    "six_goal_L": (0, -9.16), "six_L": (5.5, -9.16),
    "six_goal_R": (0, 9.16), "six_R": (5.5, 9.16),
    "post_L": (0, -3.66), "post_R": (0, 3.66),
    "spot": (11, 0), "d_L": (16.5, -_ARC), "d_R": (16.5, _ARC),
}

_t = np.linspace(-np.arccos(5.5 / 9.15), np.arccos(5.5 / 9.15), 24)
LINES: list[np.ndarray] = [
    np.array([(0, -34), (0, 34)], float),
    np.array([(0, -20.16), (16.5, -20.16), (16.5, 20.16), (0, 20.16)], float),
    np.array([(0, -9.16), (5.5, -9.16), (5.5, 9.16), (0, 9.16)], float),
    np.stack([11 + 9.15 * np.cos(_t), 9.15 * np.sin(_t)], 1),
]


class PitchMap:
    """A fitted camera view. `G` maps metres to pixels, `H` pixels to metres."""

    def __init__(self, G: np.ndarray, ref_px):
        self.G = G / np.linalg.norm(G)
        self.H = np.linalg.inv(self.G)
        # The sign of the third coordinate tells us which side of the horizon
        # a pixel is on. Anything above the horizon is not on the pitch.
        self.ref_px = np.asarray(ref_px, float)
        w = self.H[2] @ np.array([*self.ref_px, 1.0])
        self.H *= np.sign(w)
        xy = self.to_pitch([self.ref_px])[0]
        self.G *= np.sign(self.G[2] @ np.array([*xy, 1.0]))

    def to_pitch(self, px) -> np.ndarray:
        """Pixels (n, 2) to metres. Points above the horizon come back as NaN."""
        return _apply(self.H, px)

    def to_image(self, xy) -> np.ndarray:
        """Metres (n, 2) to pixels. Points behind the camera come back as NaN."""
        return _apply(self.G, xy)

    def spread(self, px, sigma=3.0) -> np.ndarray:
        """How a pixel error of `sigma` spreads on the grass, as (n, 2, 2) covariances.

        From a low camera, one pixel up or down is worth far more metres than
        one pixel left or right. The tracker needs to know that.
        """
        px = np.asarray(px, float).reshape(-1, 2)
        J = np.stack([(self.to_pitch(px + d) - self.to_pitch(px - d)) / 2 for d in ([1, 0], [0, 1])], -1)
        return J @ J.transpose(0, 2, 1) * sigma**2

    def moved(self, A: np.ndarray) -> "PitchMap":
        """The map after the camera moves, where A takes old pixels to new ones."""
        ref = _apply(A, [self.ref_px])[0]
        return PitchMap(A @ self.G, ref)

    def overlay(self, step: float = 0.5) -> list[list[list[float]]]:
        """Pitch lines as pixel polylines, for checking the fit by eye."""
        out = []
        for line in LINES:
            pts = [line[:1]]
            for a, b in zip(line[:-1], line[1:]):
                n = max(2, int(np.linalg.norm(b - a) / step))
                pts.append(a + (b - a) * np.linspace(0, 1, n + 1)[1:, None])
            px = self.to_image(np.vstack(pts))
            out.append(px[np.isfinite(px).all(1)].round(1).tolist())
        return out


def _apply(M, pts) -> np.ndarray:
    pts = np.asarray(pts, float).reshape(-1, 2)
    q = np.c_[pts, np.ones(len(pts))] @ M.T
    out = np.full((len(pts), 2), np.nan)
    ok = q[:, 2] > 1e-9
    out[ok] = q[ok, :2] / q[ok, 2:]
    return out


def fit(clicks: dict[str, tuple[float, float]]) -> PitchMap:
    """Fit the view from at least four clicked markings, {name: (u, v)}."""
    unknown = set(clicks) - set(MARKS)
    if unknown:
        raise ValueError(f"Unknown markings: {', '.join(sorted(unknown))}")
    if len(clicks) < 4:
        raise ValueError("Click at least four markings.")
    world = np.array([MARKS[k] for k in clicks], float)
    img = np.array([clicks[k] for k in clicks], float)
    if not _well_spread(world) or not _well_spread(img):
        raise ValueError(
            "These markings nearly all sit on one line. Add another one off that "
            "line, such as a corner of the penalty box or six-yard box."
        )
    # Fitting metres -> pixels minimises the error where it happens: the click.
    G, _ = cv2.findHomography(world, img, 0)
    if G is None or not np.isfinite(G).all() or abs(np.linalg.det(G)) < 1e-12:
        raise ValueError("Could not fit the pitch. Check that no marking is mislabelled.")
    m = PitchMap(G, img.mean(0))
    if np.isnan(m.to_pitch(img)).any():
        raise ValueError("The markings contradict each other. Check left and right.")
    return m


def _well_spread(p: np.ndarray) -> bool:
    """True if some four points have no three on a line (a homography needs that)."""
    from itertools import combinations
    scale = np.ptp(p, axis=0).max()
    def area(a, b, c):
        u, v = b - a, c - a
        return abs(u[0] * v[1] - u[1] * v[0])
    return any(
        all(area(*(p[i] for i in tri)) > 0.004 * scale**2 for tri in combinations(q, 3))
        for q in combinations(range(len(p)), 4)
    )


def check(clicks) -> dict[str, float]:
    """Leave each marking out, refit, and see how far off it lands, in metres.

    This is an honest accuracy figure, unlike the error on markings used in the
    fit. It needs five markings, and skips any whose removal breaks the fit.
    """
    errors = {}
    for name in clicks if len(clicks) >= 5 else ():
        rest = {k: v for k, v in clicks.items() if k != name}
        try:
            got = fit(rest).to_pitch([clicks[name]])[0]
        except ValueError:
            continue
        if np.isfinite(got).all():
            errors[name] = float(np.linalg.norm(got - MARKS[name]))
    return errors
