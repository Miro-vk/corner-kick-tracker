import json
import time

import cv2
import numpy as np
import pytest

import app as web
from cornertracker import detect, pitch, routines, track
from cornertracker.camera import CameraLost, CameraTracker
from cornertracker.teams import TeamModel, shirt_colour
from cornertracker.track import follow
from tests import synth

GRID = np.array([(x, y) for x in (1, 5, 11, 16) for y in (-12, -5, 0, 5, 9)], float)


def truth_px(P, xy):
    return synth.project(P, np.c_[xy, np.zeros(len(xy))])


# --- step 1 -----------------------------------------------------------------
def test_exact_clicks_give_exact_positions():
    P = synth.camera()
    m = pitch.fit(synth.clicks(P))
    assert np.abs(m.to_pitch(truth_px(P, GRID)) - GRID).max() < 1e-6


def test_careless_clicks_stay_within_half_a_metre():
    P = synth.camera()
    err = [np.linalg.norm(pitch.fit(synth.clicks(P, noise=1.5, seed=s)).to_pitch(truth_px(P, GRID)) - GRID, axis=1)
           for s in range(40)]
    print("\n1.5 px click noise: median %.2f m, 95%% within %.2f m" % (np.median(err), np.quantile(err, .95)))
    assert np.quantile(err, .95) < .5


def test_markings_on_one_line_are_refused():
    P = synth.camera()
    with pytest.raises(ValueError, match="one line"):
        pitch.fit(synth.clicks(P, ["box_goal_L", "six_goal_L", "post_L", "post_R", "six_L"]))


def test_leave_one_out_catches_a_mislabelled_marking():
    P = synth.camera()
    c = synth.clicks(P)
    c["six_L"] = tuple(truth_px(P, np.array([[5.5, -3.66]]))[0])
    assert max(pitch.check(c).values()) > 2


def test_above_the_horizon_is_not_pitch():
    m = pitch.fit(synth.clicks(synth.camera()))
    assert np.isnan(m.to_pitch([(640, -3000)])).all()


# --- step 3 -----------------------------------------------------------------
def test_crowd_and_duplicates_are_removed():
    P = synth.camera()
    m = pitch.fit(synth.clicks(P))
    def at(x, y, s, dx=0):
        u, v = truth_px(P, np.array([[x, y]]))[0]
        return detect.Detection((u - 12 + dx, v - 60, u + 12 + dx, v), s)
    got = detect.on_pitch([at(8, 0, .9), at(8, 0, .5, 5), at(-5, 0, .9), at(8, 3, .6)], m)
    assert [d.score for d in got] == [.9, .6]


@pytest.mark.skipif(not detect.WEIGHTS.exists(), reason="model not downloaded")
def test_detector_runs():
    img, _ = synth.render(synth.camera())
    assert isinstance(detect.Detector()(img), list)


# --- step 4 -----------------------------------------------------------------
def test_teams_and_odd_shirts():
    img, boxes = synth.render(synth.camera(), [(6 + 2 * (i % 4), -12 + 2 * i, "AB"[i % 2]) for i in range(10)]
                              + [(3, 11, "other")])
    cols = [shirt_colour(img, b) for b, _ in boxes]
    model = TeamModel.fit(cols)
    assert [model.assign(c) for c in cols] == [p[2] for _, p in boxes]


# --- step 5 -----------------------------------------------------------------
def test_camera_is_followed_through_a_pan_and_zoom():
    cam = None
    for _, P, _, img, boxes in synth.scene():
        b = [q for q, _ in boxes]
        if cam is None:
            cam = CameraTracker(img, pitch.fit(synth.clicks(P)), b)
        else:
            m = cam.update(img, b)
    err = np.linalg.norm(m.to_pitch(truth_px(P, GRID)) - GRID, axis=1)
    print("\nafter the pan: mean %.2f m, worst %.2f m" % (err.mean(), err.max()))
    assert err.max() < .3


def test_a_cut_to_another_shot_is_reported():
    *_, img, _ = next(synth.scene())
    cam = CameraTracker(img, pitch.fit(synth.clicks(synth.camera())))
    other = cv2.resize(np.random.default_rng(3).integers(0, 255, (45, 80, 3), np.uint8), (synth.W, synth.H))
    with pytest.raises(CameraLost):
        cam.update(other)


@pytest.mark.parametrize("seed", range(20))
def test_runs_are_recovered(seed):
    sc = list(synth.scene())
    tr, _ = follow(((s[0], s[3]) for s in sc), pitch.fit(synth.clicks(sc[0][1], noise=1)),
                   synth.FakeDetector([s[4] for s in sc], seed=seed))
    runs, good, errs = tr.runs(), 0, []
    for (x, y, team), end in zip(synth.STARTS, synth.ENDS):
        k = min(runs, key=lambda k: np.linalg.norm(k.path()[0, 1:] - (x, y)))
        e = np.linalg.norm(k.path()[-1, 1:] - end)
        errs.append(e)
        good += e < 1.2 and k.team == team
    print("\nseed %d: %d of 12 runs right, median end error %.2f m, %d tracks" % (seed, good, np.median(errs), len(runs)))
    assert good >= 10


@pytest.mark.skipif(not detect.WEIGHTS.exists(), reason="model not downloaded")
def test_real_footage():
    """Real players, real detector, moving camera, positions marked by eye."""
    root = web.ROOT / "samples"
    truth = json.loads((root / "university-attack.json").read_text())
    cap, job = cv2.VideoCapture(str(root / "university-attack.mp4")), {}
    start = time.time()
    out = web.run_track(cap, detect.Detector(), pitch.fit(truth["markings"]), 0, 3.76, job)
    runs = [np.array(p["path"]) for p in out["players"]]
    good = []
    for name, p in truth["players"].items():
        at = {float(t): np.array(q) for t, q in p["metres"].items()}
        r = min(runs, key=lambda r: np.linalg.norm(r[0, 1:] - at[0.0]) + 5 * r[0, 0])
        err = max(np.hypot(np.interp(t, r[:, 0], r[:, 1]) - q[0], np.interp(t, r[:, 0], r[:, 2]) - q[1])
                  for t, q in at.items())
        if err < 1.5 and r[-1, 0] > 3.4:
            good.append(name)
    print("\nreal clip: %d of %d right, %.1f s of work per second of video"
          % (len(good), len(truth["players"]), (time.time() - start) / 3.76))
    assert len(good) >= 5


# --- step 6 -----------------------------------------------------------------
ROUTINES = [
    dict(delivery=(4, -4), runs=[((11, -2), (4, -4)), ((12, 1), (6, 0)), ((11, 4), (5, 5)), ((8, -6), (7, -3))]),
    dict(delivery=(5, 6), runs=[((12, 5), (5, 6)), ((13, 2), (6, 2)), ((9, -2), (3, -3)), ((14, 7), (8, 8))]),
    dict(delivery=(2, -18), runs=[((4, -10), (2, -17)), ((12, 0), (9, 0)), ((13, 3), (10, 4)), ((16, -6), (15, -7))]),
]


def corner(r, side, rng, noise=.7):
    f = 1 if side == "L" else -1
    j = lambda p: tuple(np.array(p) + rng.normal(0, noise, 2))
    ps = []
    for a, b in r["runs"]:
        (x, y), (p, q) = j(a), j(b)
        ps.append(dict(x=x, y=f * y, team="A", end=dict(x=p, y=f * q)))
    rng.shuffle(ps)
    ps.append(dict(x=5, y=0, team="B", end=None))
    d = j(r["delivery"])
    return dict(side=side, attacking="A", players=ps, delivery=dict(x=d[0], y=f * d[1]))


@pytest.mark.parametrize("seed", range(10))
def test_routines_are_grouped_across_both_sides(seed):
    rng = np.random.default_rng(seed)
    label = [0] * 6 + [1] * 4 + [2] * 3
    cs = [corner(ROUTINES[k], "LR"[i % 2], rng) for i, k in enumerate(label)]
    assert [sorted({label[i] for i in g}) for g in routines.group(cs)] == [[0], [1], [2]]


def test_zones_mirror():
    assert routines.zone((4, -4), "L") == routines.zone((4, 4), "R") == "near"
    assert routines.zone((4, 5), "L") == "far" and routines.zone((2, 18), "R") == "short"


# --- web app ----------------------------------------------------------------
@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setattr(web, "DATA", tmp_path)
    monkeypatch.setattr(web, "STORE", tmp_path / "corners.json")
    return TestClient(web.app)


def test_save_report_delete(client):
    c = corner(ROUTINES[0], "L", np.random.default_rng(0))
    c["team"] = "<b>X"
    c["notes"] = "<script>alert(1)</script>"
    r = client.post("/api/corners", json=c)
    assert r.status_code == 200
    html = client.get("/report", params={"team": "<b>X", "note": "Block"}).text
    assert "<script>alert" not in html and "&lt;b&gt;X" in html and "near post 1" in html
    client.delete("/api/corners/" + r.json()["id"])
    assert client.get("/api/corners").json() == []


def test_errors_are_readable(client):
    assert "four" in client.post("/api/fit", json={"clicks": {}}).json()["detail"]
    assert client.get("/api/video/..%2f..%2fetc/frame").status_code == 404


def test_video_to_runs(client, tmp_path, monkeypatch):
    sc = list(synth.scene(fps=24, seconds=2))
    path = tmp_path / "c.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, (synth.W, synth.H))
    for s in sc:
        w.write(s[3])
    w.release()
    monkeypatch.setattr(web, "_detector", synth.FakeDetector([s[4] for s in sc[::3]]))
    v = client.post("/api/video", files={"file": ("c.mp4", path.read_bytes())}).json()
    assert abs(v["seconds"] - 49 / 24) < .1
    assert client.get(f"/api/video/{v['id']}/frame?t=0.5").headers["content-type"] == "image/jpeg"
    r = client.post("/api/track", json=dict(vid=v["id"], clicks=synth.clicks(sc[0][1]), kick=0, contact=2))
    assert r.status_code == 200, r.text
    for _ in range(400):
        j = client.get("/api/job/" + r.json()["job"]).json()
        assert j["error"] is None
        if j["result"]:
            break
        time.sleep(.05)
    out = j["result"]
    assert 10 <= len(out["players"]) <= 14
    assert len(out["players"][0]["path"]) > 5 and out["maps"][-1]["t"] == pytest.approx(2, abs=.05)


def test_saving_again_replaces_and_reports_split_by_team(client):
    rng = np.random.default_rng(0)
    c = client.post("/api/corners", json={**corner(ROUTINES[0], "L", rng), "team": "Reds"}).json()
    client.post("/api/corners", json={**c, "outcome": "goal"})
    client.post("/api/corners", json={**corner(ROUTINES[1], "R", rng), "team": "Blues"})
    rows = client.get("/api/corners").json()
    assert len(rows) == 2 and rows[0]["outcome"] == "goal"
    assert "Based on 1 corner" in client.get("/report", params={"team": "Reds"}).text


def test_search_tiles_hold_every_player():
    rng = np.random.default_rng(0)
    for _ in range(50):
        p = rng.uniform([0, 0], [1240, 640], (14, 2))
        b = np.c_[p, p + [25, 60]]
        t = np.array(detect._cover(b, 1280, 720))
        assert all(((t[:, 0] <= q[0]) & (t[:, 1] <= q[1]) & (t[:, 2] >= q[2]) & (t[:, 3] >= q[3])).any() for q in b)


def test_a_broken_run_is_joined_up():
    tr = track.Tracker(patience=.5)
    for i in range(30):
        t = i / 10
        if not 1.0 < t < 1.9:
            tr.update(t, [(15 - 4 * t, 2.0)], ["A"], [.9])
    assert len(tr.done + tr.live) == 2 and len(tr.runs()) == 1
