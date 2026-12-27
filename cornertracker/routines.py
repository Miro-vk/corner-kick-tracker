"""Step 6: group similar corners into routines and count what a team does.

Corners from the right are mirrored so both sides can be compared. Two corners
are close when their attackers can be paired up with similar runs and the ball
goes to a similar place.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform

ZONES = {"short": "Short", "near": "Near post", "central": "Central",
         "far": "Far post", "edge": "Edge of the box"}


def zone(xy, side) -> str:
    """Where the ball was delivered, from the taker's point of view."""
    x, y = xy
    y = y if side == "L" else -y  # the taker is now always at negative y
    if y < -14:
        return "short"
    if x > 11:
        return "edge"
    return "near" if y < -2.5 else "far" if y > 2.5 else "central"


def attacker_runs(corner) -> np.ndarray:
    """(n, 4) array of start x, y and end x, y, mirrored to the left side."""
    f = 1 if corner["side"] == "L" else -1
    rows = [(p["x"], f * p["y"], (p.get("end") or p)["x"], f * (p.get("end") or p)["y"])
            for p in corner["players"]
            if p["team"] == corner["attacking"] and not p.get("taker")]
    return np.array(rows, float).reshape(-1, 4)


def distance(a, b, miss=6.0) -> float:
    """Average gap in metres between two corners, 0 meaning identical."""
    A, B = attacker_runs(a), attacker_runs(b)
    n = max(len(A), len(B))
    gap = 0.0
    if n:
        C = np.full((n, n), miss)  # a run with no partner costs `miss`
        if len(A) and len(B):
            d = np.linalg.norm(A[:, None, :2] - B[None, :, :2], axis=2) * .4 \
                + np.linalg.norm(A[:, None, 2:] - B[None, :, 2:], axis=2) * .6
            C[:len(A), :len(B)] = np.minimum(d, miss)
        gap = C[linear_sum_assignment(C)].mean()
    if a.get("delivery") and b.get("delivery"):
        fa, fb = (1 if c["side"] == "L" else -1 for c in (a, b))
        pa = np.array([a["delivery"]["x"], fa * a["delivery"]["y"]])
        pb = np.array([b["delivery"]["x"], fb * b["delivery"]["y"]])
        gap = .65 * gap + .35 * min(np.linalg.norm(pa - pb), 2 * miss)
    return float(gap)


def group(corners, threshold=3.0) -> list[list[int]]:
    """Indices of similar corners, biggest group first."""
    n = len(corners)
    if n < 2:
        return [[i] for i in range(n)]
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i):
            D[i, j] = D[j, i] = distance(corners[i], corners[j])
    labels = fcluster(linkage(squareform(D), "average"), threshold, "distance")
    groups = [np.flatnonzero(labels == k).tolist() for k in np.unique(labels)]
    return sorted(groups, key=lambda g: (-len(g), g[0]))


def tendencies(corners) -> dict:
    """Raw counts, on purpose: a handful of corners does not support percentages."""
    out = {}
    for side in ("L", "R"):
        cs = [c for c in corners if c["side"] == side]
        zs = Counter(zone((c["delivery"]["x"], c["delivery"]["y"]), side)
                     for c in cs if c.get("delivery"))
        out[side] = {
            "seen": len(cs),
            "zones": {ZONES[k]: v for k, v in zs.most_common()},
            "swing": dict(Counter(c["swing"] for c in cs if c.get("swing"))),
            "outcome": dict(Counter(c["outcome"] for c in cs if c.get("outcome"))),
        }
    return out


def typical(corners, idx) -> dict:
    """The most representative corner in a group."""
    return corners[min(idx, key=lambda i: sum(distance(corners[i], corners[j]) for j in idx))]
