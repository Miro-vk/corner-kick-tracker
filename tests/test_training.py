"""The converter, checked against pitches drawn by a simulated camera."""
import cv2
import numpy as np
import pytest

pytest.importorskip("yaml")
from tests import synth
from training import points, score

# The dataset's 32 points on a real pitch seen from above, in metres, x along
# the pitch and y down the page, written out here and not taken from the converter.
L, W, BOX, SIX, CIRCLE = 105, 68, 20.16, 9.16, 9.15


def plan(arc):
    m = W / 2
    end = [(0, 0), (0, m - BOX), (0, m - SIX), (0, m + SIX), (0, m + BOX), (0, W), (5.5, m - SIX), (5.5, m + SIX), (11, m),
           (16.5, m - BOX), (16.5, m - arc), (16.5, m + arc), (16.5, m + BOX)]
    far = [(L - 16.5, m - BOX), (L - 16.5, m - arc), (L - 16.5, m + arc), (L - 16.5, m + BOX), (L - 11, m), (L - 5.5, m - SIX),
           (L - 5.5, m + SIX), (L, 0), (L, m - BOX), (L, m - SIX), (L, m + SIX), (L, m + BOX), (L, W)]
    mid = [(L / 2, 0), (L / 2, m - CIRCLE), (L / 2, m + CIRCLE), (L / 2, W)]
    return np.array(end + mid + far + [(L / 2 - CIRCLE, m), (L / 2 + CIRCLE, m)], float)


def fake_dataset(root, arc=7.31, matches=8, frames=3, square=False, spoil=False):
    """A Roboflow-style download of simulated frames, showing the left or right end."""
    rng = np.random.default_rng(0)
    for i in range(matches * frames):
        P = synth.camera((9 + rng.uniform(-2, 2), rng.uniform(-8, 6)), rng.uniform(1700, 2300))
        img, _ = synth.render(P, [(8, -3, "A"), (6, 2, "B")])
        p = plan(arc)
        # Stand the simulated goal end on the left or the right end of the plan.
        # A half turn, not a mirror: the attackers' right is up the page on the left.
        xy = np.c_[p[:, 0], W / 2 - p[:, 1]] if i % 2 else np.c_[L - p[:, 0], p[:, 1] - W / 2]
        q = np.c_[xy, np.zeros(len(xy)), np.ones(len(xy))] @ P.T
        px = q[:, :2] / q[:, 2:]
        seen = (q[:, 2] > 0) & (px > 0).all(1) & (px < (synth.W, synth.H)).all(1)
        if spoil and i == 0:
            px[seen] = rng.permutation(px[seen])
        part = root / ("valid" if i % 5 == 0 else "train")
        (part / "images").mkdir(parents=True, exist_ok=True)
        (part / "labels").mkdir(exist_ok=True)
        name = f"game{'abcdefgh'[i // frames]}_{i:03d}_png.rf.{i:032x}"
        if square:
            img = cv2.resize(img, (640, 640))
        cv2.imwrite(str(part / "images" / f"{name}.jpg"), img)
        row = [0, .5, .5, 1, 1]
        for (x, y), s in zip(px, seen):
            row += [x / synth.W, y / synth.H, 2] if s else [0, 0, 0]
        (part / "labels" / f"{name}.txt").write_text(" ".join(map(str, row)))


def frames(folder):
    for part in ("train", "val", "test"):
        for f in (folder / part / "images").glob("*.jpg"):
            yield part, f


@pytest.mark.parametrize("arc,moved", [(7.31, False), (9.16, True)])
def test_labels_land_on_the_painted_lines(tmp_path, arc, moved):
    fake_dataset(tmp_path / "in", arc)
    r = points.convert(tmp_path / "in", tmp_path / "out")
    assert r["box line points moved"] is moved and not r.get("dropped")
    checked = 0
    for _, f in frames(tmp_path / "out"):
        img = cv2.imread(str(f))
        h, w = img.shape[:2]
        for e in points.load(f.parent.parent / "labels" / (f.stem + ".txt"), w, h):
            for (x, y), s, name in zip(e.xy, e.seen, points.POINTS):
                if s and name != "spot" and 8 < x < w - 8 and 8 < y < h - 8:   # the spot itself is not painted
                    patch = img[int(y) - 5:int(y) + 6, int(x) - 5:int(x) + 6].min(2)
                    checked += 1
                    assert patch.max() > 150, (f.name, name)
    assert checked > 60


def test_no_match_is_in_two_splits(tmp_path):
    fake_dataset(tmp_path / "in")
    r = points.convert(tmp_path / "in", tmp_path / "out")
    where = {}
    for part, f in frames(tmp_path / "out"):
        assert where.setdefault(points.match_of(f.name), part) == part
    assert r["matches"] == 8 and min(r["train"], r["val"], r["test"]) > 0


def test_squashed_images_are_restored_and_bad_labels_dropped(tmp_path):
    fake_dataset(tmp_path / "in", square=True, spoil=True)
    r = points.convert(tmp_path / "in", tmp_path / "out")
    assert r["unsquashed"] == 24 and r["dropped"] == 1
    _, f = next(frames(tmp_path / "out"))
    h, w = cv2.imread(str(f)).shape[:2]
    assert abs(w / h - 16 / 9) < .01


def test_score_counts_right_wrong_and_silent(tmp_path):
    fake_dataset(tmp_path / "in")
    points.convert(tmp_path / "in", tmp_path / "out")
    split = tmp_path / "out" / "train"
    truth = {}
    for f in sorted((split / "images").glob("*.jpg")):
        img = cv2.imread(str(f))
        e = points.load(split / "labels" / (f.stem + ".txt"), img.shape[1], img.shape[0])[0]
        truth[img.tobytes()] = points.fit(e.xy, e.seen, 12)[0]
    shift = np.array([[1, 0, 0], [0, 1, 3], [0, 0, 1.0]])
    good = score.summary(score.score(split, lambda i: [truth[i.tobytes()]]))
    off = score.summary(score.score(split, lambda i: [truth[i.tobytes()] @ shift]))
    none = score.summary(score.score(split, lambda i: []))
    assert good["right (within 1 m)"] == off["wrong (over 1 m)"] == none["no answer"] == "100%"


def test_rough_copies_keep_their_labels(tmp_path):
    fake_dataset(tmp_path / "in")
    points.convert(tmp_path / "in", tmp_path / "out")
    before = len(list((tmp_path / "out/test/images").iterdir()))
    n = points.add_rough_copies(tmp_path / "out", copies=1)
    train = tmp_path / "out" / "train"
    assert n and {f.stem for f in (train / "images").iterdir()} == {f.stem for f in (train / "labels").iterdir()}
    assert len(list((tmp_path / "out/test/images").iterdir())) == before


def test_a_sliver_of_the_other_end_does_not_cost_the_image(tmp_path):
    fake_dataset(tmp_path / "in")
    for f in (tmp_path / "in").rglob("labels/*.txt"):
        v = f.read_text().split()
        k = np.array(v[5:], float).reshape(32, 3)
        other = 17 if k[:13, 2].sum() else 1        # one point of the end that is not in view
        k[other] = (.98, .5, 2)
        f.write_text(" ".join(v[:5] + [str(x) for x in k.ravel()]))
    r = points.convert(tmp_path / "in", tmp_path / "out")
    assert r["goal ends"] == 24 and r["ends barely in view, ignored"] == 24 and not r.get("dropped")
