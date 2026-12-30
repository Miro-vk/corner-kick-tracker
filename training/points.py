"""Turn labelled football frames into training data for finding one goal end.

The public dataset labels 32 points over a whole pitch. A corner only shows one
end, and both ends are painted the same, so each labelled end becomes one
example with the points this project already uses. The conversion checks every
image: the points of an end must agree on one camera view of a real pitch.
"""
from __future__ import annotations

import re
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from cornertracker.pitch import MARKS

# Goalposts are left out: the dataset does not label them.
POINTS = ["box_goal_L", "box_L", "box_goal_R", "box_R", "six_goal_L", "six_L",
          "six_goal_R", "six_R", "spot", "d_L", "d_R"]
METRES = np.array([MARKS[p] for p in POINTS], float)
FLIP = [POINTS.index(p[:-1] + {"L": "R", "R": "L"}.get(p[-1], p[-1])) for p in POINTS]

# The dataset's own numbers (from 1) for the same points at each end. Left and
# right are as the attackers see them, facing that goal.
ENDS = [
    dict(box_goal_L=5, box_L=13, box_goal_R=2, box_R=10, six_goal_L=4, six_L=8,
         six_goal_R=3, six_R=7, spot=9, d_L=12, d_R=11),
    dict(box_goal_L=26, box_L=18, box_goal_R=29, box_R=21, six_goal_L=27, six_L=23,
         six_goal_R=28, six_R=24, spot=22, d_L=19, d_R=20),
]
_ARC = [POINTS.index("d_L"), POINTS.index("d_R")]
IMAGES = {".jpg", ".jpeg", ".png"}


@dataclass
class End:
    xy: np.ndarray      # (11, 2) pixels
    seen: np.ndarray    # (11,) bool


def fit(xy, seen, tol):
    """Metres to pixels from the points that agree, or None. Returns (G, kept)."""
    ids = np.flatnonzero(seen)
    if len(ids) < 4:
        return None
    G, ok = cv2.findHomography(METRES[ids], np.asarray(xy, float)[ids], cv2.RANSAC, tol)
    if G is None or ok.sum() < 4:
        return None
    kept = ids[ok.ravel() > 0]
    # At least two points must lie off any one line, or the view is not pinned down.
    if any(np.isclose(METRES[kept, a], v).sum() > len(kept) - 2 for a in (0, 1) for v in METRES[kept, a]):
        return None
    # Seen from above ground, left stays left. A mirrored fit means mixed-up labels.
    c = np.append(METRES[kept].mean(0), 1)
    J = np.array([[(G[i, j] * (G[2] @ c) - G[2, j] * (G[i] @ c)) for j in (0, 1)] for i in (0, 1)])
    if np.linalg.det(J) >= 0:
        return None
    return G, kept


def project(G, metres):
    q = np.c_[metres, np.ones(len(metres))] @ G.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return q[:, :2] / q[:, 2:]


def read(path, w, h) -> list[np.ndarray]:
    """The 32 points of each pitch in a YOLO pose label file, as (32, 3) in pixels."""
    out = []
    for line in Path(path).read_text().splitlines():
        v = np.array(line.split(), float)
        if len(v) == 5 + 32 * 3:
            p = v[5:].reshape(32, 3)
            out.append(p * (w, h, 1))
        elif len(v):
            raise ValueError(f"{path}: expected 32 points with visibility, got {len(v) - 5} numbers")
    return out


def match_of(name: str) -> str:
    """Which match a frame came from, so that no match is in two splits."""
    stem = re.sub(r"_(jpe?g|png)\.rf\..*$", "", Path(name).stem)     # Roboflow's own suffix
    return re.sub(r"[-_ ]*(frame)?[-_ ]*\d+$", "", stem) or stem


def arc_error(ends, tol) -> dict:
    """Where the dataset puts its two points on the box line, in metres from the middle."""
    out = []
    for e in ends:
        seen = e.seen.copy()
        seen[_ARC] = False
        r = fit(e.xy, seen, tol)
        if r is None:
            continue
        back = np.linalg.inv(r[0])
        out += [abs(project(back, e.xy[i][None])[0, 1]) for i in _ARC if e.seen[i]]
    return {"points": len(out), "metres": float(np.median(out)) if out else None}


def write_label(path, ends, w, h):
    rows = []
    for e in ends:
        p = e.xy[e.seen]
        lo, hi = np.clip(p.min(0) - .02 * w, 0, (w, h)), np.clip(p.max(0) + .02 * w, 0, (w, h))
        box = [*((lo + hi) / 2 / (w, h)), *((hi - lo) / (w, h))]
        k = [f"{x / w:.6f} {y / h:.6f} 2" if s else "0 0 0" for (x, y), s in zip(e.xy, e.seen)]
        rows.append("0 " + " ".join(f"{v:.6f}" for v in box) + " " + " ".join(k))
    Path(path).write_text("\n".join(rows))


def convert(src, dst, aspect=16 / 9, tol=.012, seed=0) -> dict:
    """Convert a Roboflow download into dst, split by match. Returns a report."""
    src, dst = Path(src), Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    report = defaultdict(int)
    items, seen_names = [], set()
    for f in sorted(p for p in src.rglob("*") if p.suffix.lower() in IMAGES and p.parent.name == "images"):
        original = re.sub(r"\.rf\..*$", "", f.name)
        if original in seen_names:                  # ready-made augmented copies
            report["copies skipped"] += 1
            continue
        seen_names.add(original)
        img, label = cv2.imread(str(f)), f.parent.parent / "labels" / (f.stem + ".txt")
        if img is None or not label.exists():
            report["unreadable"] += 1
            continue
        h, w = img.shape[:2]
        if abs(w / h - 1) < .02:    # squashed to a square, which no match footage is
            w = round(h * aspect)
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)
            report["unsquashed"] += 1
        ends = []
        for p in read(label, w, h):
            for table in ENDS:
                q = p[[table[n] - 1 for n in POINTS]]
                s = (q[:, 2] > 0) & (q[:, 0] > 0) & (q[:, 1] > 0) & (q[:, 0] < w) & (q[:, 1] < h)
                ends.append(End(q[:, :2].copy(), s))
        items.append((f, img, ends))
    if not items:
        raise ValueError(f"No labelled images found in {src}")
    w = float(np.median([i[1].shape[1] for i in items]))
    where = arc_error([e for _, _, es in items for e in es], tol * w)
    report["box line points, metres from middle"] = where["metres"]
    # They should be where the D meets the box line (7.3 m), not level with the six-yard box (9.2 m).
    redo = bool(where["metres"] is not None and abs(where["metres"] - METRES[_ARC[1], 1]) > .6)
    report["box line points moved"] = redo

    good = []
    for f, img, ends in items:
        h, w = img.shape[:2]
        keep, bad = [], False
        for e in ends:
            if redo:
                e.seen[_ARC] = False
            if e.seen.sum() < 4:
                # A corner of the box peeking in cannot be mapped. Leaving it
                # unlabelled teaches the model to stay quiet about it.
                report["ends barely in view, ignored"] += bool(e.seen.any())
                continue
            r = fit(e.xy, e.seen, tol * w)
            if r is None or len(r[1]) < .75 * e.seen.sum():
                bad = True      # labels that contradict each other
                break
            G, kept = r
            e.seen = np.isin(np.arange(len(POINTS)), kept)
            if redo:
                q = project(G, METRES[_ARC])
                for i, p in zip(_ARC, q):
                    if 0 < p[0] < w and 0 < p[1] < h:
                        e.xy[i], e.seen[i] = p, True
            keep.append(e)
        if bad:
            report["dropped"] += 1
            continue
        report["goal ends" if keep else "no goal end in view"] += max(len(keep), 1)
        good.append((f, img, keep))

    groups = defaultdict(list)
    for g in good:
        groups[match_of(g[0].name)].append(g)
    report["matches"] = len(groups)
    names = sorted(groups)
    np.random.default_rng(seed).shuffle(names)
    if len(names) < 6:
        # Better to say so than to report a score on frames the model has nearly seen.
        report["warning"] = "Could not tell the matches apart by file name, so the original split is used. Scores may be too good."
        split = {id(g): {"valid": "val", "test": "test"}.get(g[0].parent.parent.name, "train") for g in good}
    else:
        split, n = {}, 0
        for name in names:
            part = "test" if n < .15 * len(good) else "val" if n < .3 * len(good) else "train"
            n += len(groups[name])
            split.update({id(g): part for g in groups[name]})
    for part in ("train", "val", "test"):
        (dst / part / "images").mkdir(parents=True)
        (dst / part / "labels").mkdir()
    for g in good:
        f, img, ends = g
        part = split[id(g)]
        report[part] += 1
        cv2.imwrite(str(dst / part / "images" / (f.stem + ".jpg")), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        write_label(dst / part / "labels" / (f.stem + ".txt"), ends, img.shape[1], img.shape[0])
    write_yaml(dst)
    return dict(report)


def write_yaml(dst):
    dst = Path(dst)
    (dst / "data.yaml").write_text(yaml.safe_dump({
        "path": str(dst.resolve()), "train": "train/images", "val": "val/images", "test": "test/images",
        "kpt_shape": [len(POINTS), 3], "flip_idx": FLIP, "names": {0: "goal end"}}, sort_keys=False))


def add_clips(folder, dst, test=()) -> dict:
    """Add frames saved by the app. Clips named in `test` are held back for the final score."""
    folder, dst, n = Path(folder), Path(dst), defaultdict(int)
    for f in sorted((folder / "images").glob("*.jpg")):
        clip = f.stem.rsplit("_", 1)[0]
        part = "test" if clip in test else "train"
        shutil.copy(f, dst / part / "images" / f.name)
        shutil.copy(folder / "labels" / (f.stem + ".txt"), dst / part / "labels" / (f.stem + ".txt"))
        n[f"{part}: {clip}"] += 1
    return dict(n)


def roughen(img, rng):
    """Make a clean broadcast frame look more like a small club's stream."""
    out = img.astype(np.float32)
    h, w = img.shape[:2]
    if rng.random() < .7:                         # worn lines: pull bright thin paint towards the grass
        base = cv2.morphologyEx(img, cv2.MORPH_OPEN, np.ones((max(3, w // 110),) * 2, np.uint8)).astype(np.float32)
        out = base + (out - base) * rng.uniform(.3, .8)
    if rng.random() < .6:                         # floodlights: dark, with one bright side
        side = np.linspace(rng.uniform(.4, .8), rng.uniform(.7, 1.1), w)[None, :, None]
        out *= side[:, ::rng.choice([-1, 1])]
    if rng.random() < .3:                         # mist
        out = out * .75 + rng.uniform(30, 60)
    out = np.clip(out, 0, 255).astype(np.uint8)
    k = rng.uniform(.35, .8)                      # a cheap camera, then a cheap stream
    out = cv2.resize(cv2.resize(out, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), (w, h))
    noise = rng.normal(0, rng.uniform(1, 7), (h, w, 1)).astype(np.float32)
    out = np.clip(out + noise, 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(25, 70))])[1], 1)


def add_rough_copies(dst, copies=2, seed=0) -> int:
    """Training images only: the test set stays as it was filmed."""
    rng, n = np.random.default_rng(seed), 0
    for f in sorted((Path(dst) / "train" / "images").glob("*.jpg")):
        if "_rough" in f.stem:
            continue
        for i in range(copies):
            name = f"{f.stem}_rough{i}"
            cv2.imwrite(str(f.with_name(name + ".jpg")), roughen(cv2.imread(str(f)), rng))
            lab = f.parent.parent / "labels"
            shutil.copy(lab / (f.stem + ".txt"), lab / (name + ".txt"))
            n += 1
    return n


def load(path, w, h) -> list[End]:
    """Read back labels written here."""
    out = []
    for line in Path(path).read_text().splitlines():
        p = np.array(line.split()[5:], float).reshape(-1, 3)
        out.append(End(p[:, :2] * (w, h), p[:, 2] > 0))
    return out
