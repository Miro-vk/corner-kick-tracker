"""Score a way of finding the pitch by what matters to the tracker: metres."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .points import POINTS, fit, load, project

TOL = .012      # of the picture's width


def from_model(model, img, sure=.5, size=960):
    """Metres to pixels for each goal end the trained model sees, best first."""
    r = model.predict(img, imgsz=size, conf=.25, verbose=False)[0]
    out = []
    if r.keypoints is None or not len(r.boxes):
        return out
    for i in np.argsort(-r.boxes.conf.cpu().numpy()):
        k = r.keypoints.data[i].cpu().numpy()
        got = fit(k[:, :2], k[:, 2] > sure, TOL * img.shape[1])
        if got is not None:
            out.append(got[0])
    return out


def from_lines(img, detector=None):
    """The same from the tracker's own line finder, on this one frame."""
    from cornertracker import autopitch, auto
    r = autopitch.find(img, [d.box for d in detector(img)] if detector else [])
    return [r.pitch.G] if r is not None and r.score > auto.SURE else []


def error(G, end, w, h):
    """Median distance in metres between where G and the label put the same pixels."""
    truth = fit(end.xy, end.seen, TOL * w)
    if truth is None:
        return None
    grid = np.array([(x, y) for x in (0, 5.5, 11, 16.5) for y in (-16, -8, 0, 8, 16)], float)
    px = project(truth[0], grid)
    px = px[(px > 0).all(1) & (px < (w, h)).all(1)]
    if len(px) < 3:
        px = end.xy[end.seen]
    a, b = project(np.linalg.inv(truth[0]), px), project(np.linalg.inv(G), px)
    e = float(np.median(np.linalg.norm(a - b, axis=1)))
    return e if np.isfinite(e) else np.inf


def score(folder, find) -> list[dict]:
    """Run find(img) on every image in a split. One row per labelled goal end."""
    rows = []
    for f in sorted((Path(folder) / "images").glob("*.jpg")):
        img = cv2.imread(str(f))
        h, w = img.shape[:2]
        got = find(img)
        ends = load(Path(folder) / "labels" / (f.stem + ".txt"), w, h)
        if not ends:
            rows.append({"image": f.name, "error": None, "answered": bool(got), "empty": True})
        for e in ends:
            errs = [x for x in (error(G, e, w, h) for G in got) if x is not None]
            rows.append({"image": f.name, "error": min(errs) if errs else None, "answered": bool(got), "empty": False})
    return rows


def summary(rows) -> dict:
    ends = [r for r in rows if not r["empty"]]
    e = np.array([r["error"] for r in ends if r["error"] is not None])
    n = max(len(ends), 1)
    return {"goal ends": len(ends), "right (within 1 m)": f"{100 * (e < 1).sum() / n:.0f}%",
            "wrong (over 1 m)": f"{100 * (e >= 1).sum() / n:.0f}%",
            "no answer": f"{100 * (n - len(e)) / n:.0f}%",
            "typical error when right": f"{np.median(e[e < 1]):.2f} m" if (e < 1).any() else "none right"}


def draw(img, G=None, end=None):
    """Labelled points in pink, a fitted pitch in yellow."""
    from cornertracker.pitch import LINES
    out = img.copy()
    if G is not None:
        for line in LINES[1:]:
            t = np.linspace(0, len(line) - 1, 80)
            p = np.c_[np.interp(t, range(len(line)), line[:, 0]), np.interp(t, range(len(line)), line[:, 1])]
            q = project(G, p)
            q = q[np.isfinite(q).all(1) & (np.abs(q) < 1e4).all(1)]
            cv2.polylines(out, [q.astype(np.int32).reshape(-1, 1, 2)], False, (0, 220, 255), 2, cv2.LINE_AA)
    if end is not None:
        for (x, y), s, name in zip(end.xy, end.seen, POINTS):
            if s:
                cv2.circle(out, (int(x), int(y)), 5, (147, 20, 255), -1)
                cv2.putText(out, name, (int(x) + 7, int(y) - 7), 0, .5, (255, 255, 255), 1, cv2.LINE_AA)
    return out
