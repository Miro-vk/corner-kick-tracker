import json
import time

import cv2
import numpy as np
import pytest

import app as web
from cornertracker import auto, autopitch, ball, clip, detect, pitch, pitchmodel, routines, teams, track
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
def test_real_footage(tmp_path, monkeypatch):
    """Real players, real detector, moving camera, positions marked by eye.

    Which frames are sampled moves the score between 4 and 7 of 7, so take the
    middle of three frame rates and not one lucky or unlucky draw.
    """
    root = web.ROOT / "samples"
    truth = json.loads((root / "university-attack.json").read_text())
    clip.prepare(root / "university-attack.mp4", tmp_path / "u")
    c, net, marks, scores = clip.Clip(tmp_path / "u"), detect.Detector(), pitch.fit(truth["markings"]), []
    for fps in (10, 12, 15):
        monkeypatch.setattr(web, "FPS", fps)
        out = web.run_track(c, net, marks, 0, 3.76, {})
        runs = [np.array(p["path"]) for p in out["players"]]
        good = 0
        for p in truth["players"].values():
            at = {float(t): np.array(q) for t, q in p["metres"].items()}
            r = min(runs, key=lambda r: np.linalg.norm(r[0, 1:] - at[0.0]) + 5 * r[0, 0])
            err = max(np.hypot(np.interp(t, r[:, 0], r[:, 1]) - q[0], np.interp(t, r[:, 0], r[:, 2]) - q[1])
                      for t, q in at.items())
            good += err < 1.5 and r[-1, 0] > 3.4
        scores.append(int(good))
    print("\nreal clip: %s of %d right at 10, 12 and 15 frames a second" % (scores, len(truth["players"])))
    assert np.median(scores) >= 5


@pytest.mark.skipif(not detect.WEIGHTS.exists(), reason="model not downloaded")
def test_following_on_after_the_first_touch_changes_nothing_before_it(tmp_path):
    root = web.ROOT / "samples"
    clip.prepare(root / "university-attack.mp4", tmp_path / "u")
    c, net = clip.Clip(tmp_path / "u"), detect.Detector()
    shot = auto.map_by_hand(c, auto.shots(c), pitch.fit(json.loads((root / "university-attack.json").read_text())["markings"]), 0)
    at = lambda t: shot.maps[min(c.at(t), len(shot.maps) - 1)]
    short, long = (web.run_track(c, net, at(0), 0, 1.5, {}, at, finish) for finish in (None, 3.0))
    strip = lambda out: [{k: v for k, v in p.items() if k != "after"} for p in out["players"]]
    assert strip(short) == strip(long) and len(strip(short)) >= 7
    assert not any(p["after"] for p in short["players"])
    on = [p for p in long["players"] if p["after"]]
    assert len(on) >= 5
    for p in on:
        assert p["after"][0][0] > 1.5 and p["after"][-1][0] <= 3.01
        assert p["after"][0][0] - p["path"][-1][0] > .5 or np.hypot(*np.subtract(p["after"][0][1:], p["path"][-1][1:])) < 2.5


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


# --- doing it without help --------------------------------------------------
@pytest.mark.parametrize("look,f", [((9.0, -4.0), 2300), ((8.0, 4.0), 2600), ((10.0, -14.0), 2100)])
def test_markings_are_found_without_clicks(look, f):
    P = synth.camera(look, f)
    img, boxes = synth.render(P, [(8, -3, "A"), (6, 2, "B"), (12, 5, "A"), (4, -6, "B")])
    r = autopitch.find(img, [b for b, _ in boxes])
    seen = np.array([q for q in GRID if (truth_px(P, q[None]) > 0).all() and (truth_px(P, q[None]) < (synth.W, synth.H)).all()])
    assert r is not None
    assert np.linalg.norm(r.pitch.to_pitch(truth_px(P, seen)) - seen, axis=1).max() < .4


def test_no_pitch_is_not_guessed():
    noise = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), np.uint8)
    r = autopitch.find(cv2.GaussianBlur(noise, (9, 9), 0))
    assert r is None or r.score < auto.SURE


class _Guess:
    """Stands in for the trained model: points of the box, moved a bit or a lot."""
    def __init__(self, P, noise, seed=0):
        self.xy = truth_px(P, pitchmodel.METRES + np.random.default_rng(seed).normal(0, noise, (11, 2)))
    def __call__(self, img):
        s = img.shape[1] / synth.W
        got = pitchmodel.camera(self.xy * s, img.shape[1], img.shape[0])
        return [got[0]] if got else []


@pytest.mark.parametrize("seed", range(4))
def test_a_rough_guess_is_slid_onto_the_lines(seed):
    P = synth.camera((9.0, -4.0), 2300)
    img, boxes = synth.render(P, [(8, -3, "A"), (6, 2, "B")])
    r = autopitch.find(img, [b for b, _ in boxes], None, _Guess(P, .7, seed)(img), search=False)
    seen = np.array([q for q in GRID if (truth_px(P, q[None]) > 0).all() and (truth_px(P, q[None]) < (synth.W, synth.H)).all()])
    assert r is not None and r.score > auto.SURE
    assert np.linalg.norm(r.pitch.to_pitch(truth_px(P, seen)) - seen, axis=1).max() < .4


def test_a_wrong_model_cannot_mislead_the_tracker():
    """Its guess is of another view, so the full search must take over and get it right."""
    P = synth.camera((9.0, -4.0), 2300)
    img, _ = synth.render(P, [])
    wrong = _Guess(synth.camera((10.0, -14.0), 2100), 0)
    shot = auto.map_shot([img] * 30, 0, [np.eye(3)] * 30, lambda im: [], finder=wrong)
    q = np.array([(5.5, 0.), (5.5, 9.16), (11., 0.)])
    assert shot.sure and np.linalg.norm(shot.maps[0].to_pitch(truth_px(P, q)) - q, axis=1).max() < .4


def test_a_model_that_sees_a_pitch_in_nothing_is_ignored():
    noise = cv2.GaussianBlur(np.random.default_rng(0).integers(0, 255, (720, 1280, 3), np.uint8), (9, 9), 0)
    try:
        assert not auto.map_shot([noise] * 30, 0, [np.eye(3)] * 30, lambda im: [], finder=_Guess(synth.camera(), 0)).sure
    except auto.NoPitch:
        pass


@pytest.mark.parametrize("look,f", [((9.0, -4.0), 2300), ((8.0, 4.0), 2600)])
def test_the_goal_says_roughly_where_the_camera_is(look, f):
    """The goal alone must put the camera near enough for the lines to finish the job."""
    from cornertracker import goal
    P = synth.camera(look, f)
    img, _ = synth.render(P, [])
    q = np.c_[goal.CORNERS, np.ones(4)] @ P.T
    px = (q[:, :2] / q[:, 2:]).round().astype(int)
    for a, b in ((0, 1), (2, 3), (1, 3)):
        cv2.line(img, tuple(map(int, px[a])), tuple(map(int, px[b])), (250, 250, 250), 5)
    s = autopitch.WORK / synth.W
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    got = goal.cameras(goal.Goal(px * s, 1.0), small.shape[1], small.shape[0])
    grid = np.array([(5.5, -9.16), (5.5, 9.16), (16.5, 0.), (11., 0.)])
    miss = [np.linalg.norm(autopitch._project(G[None], grid)[0] - truth_px(P, grid) * s, axis=1).max() for G in got]
    assert len(got) and min(miss) < 40


def test_a_kick_is_not_certain_if_the_camera_pans_off_the_ball():
    t = np.arange(0, 1, .04)
    still = pitch.PitchMap(np.array([[1., 0, 500], [0, 10, 400], [0, 0, 1]]), (500, 400))
    pan = [pitch.PitchMap(np.array([[1., 0, 500 + 2000 * max(0, q - .5)], [0, 10, 400], [0, 0, 1]]), (500, 400)) for q in t]
    assert not ball._slips_away(t, [still] * len(t), (.5, 10.), .5, 900, 800)
    assert ball._slips_away(t, pan, (.5, 10.), .5, 900, 800)


def _film(path, frames, fps=25):
    h, w = frames[0].shape[:2]
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        out.write(f)
    out.release()


def test_black_bars_go_but_a_dark_night_stays(tmp_path):
    img, _ = synth.render(synth.camera())
    wide = cv2.copyMakeBorder(img, 0, 0, 120, 120, cv2.BORDER_CONSTANT)
    cv2.rectangle(wide, (1440, 300), (1460, 320), (255, 255, 255), -1)      # a logo in the bar
    x0, y0, x1, y1 = clip.bars([wide] * 3)
    assert abs(x0 - 120) <= 4 and abs(x1 - 1400) <= 4 and (y0, y1) == (0, 720)
    assert clip.bars([img // 12]) == (0, 0, 1280, 720)


def test_frames_keep_their_times(tmp_path):
    img, _ = synth.render(synth.camera())
    _film(tmp_path / "a.mp4", [np.roll(img, i, 1) for i in range(30)])
    info = clip.prepare(tmp_path / "a.mp4", tmp_path / "a")
    c = clip.Clip(tmp_path / "a")
    assert len(c) == 30 and abs(info["seconds"] - 1.2) < .05
    assert c.at(.401) == 10 and c.at(99) == 29
    assert info["times"] == c.times                        # the page plays these same frames


def test_cuts_split_a_clip_into_shots():
    a = [s[3] for s in synth.scene(seconds=1, fps=12)]
    rng = np.random.default_rng(3)
    b = cv2.resize(rng.integers(0, 255, (90, 160, 3), np.uint8), (1280, 720), interpolation=cv2.INTER_NEAREST)
    first, moves = auto.longest(auto.shots(a + [np.roll(b, i, 1) for i in range(5)]))
    assert first == 0 and len(moves) == len(a)


@pytest.mark.parametrize("seed", range(5))
def test_the_ball_is_picked_out_of_the_specks(seed):
    """A flight with missed frames, hidden among fifty random specks a frame."""
    rng = np.random.default_rng(seed)
    times, cands, true = [i / 30 for i in range(60)], {}, {}
    for i in range(60):
        pts = [rng.uniform((0, 0), (1900, 600), (50, 2))]
        if 12 <= i < 48 and rng.random() > .15:
            t = (i - 12) / 30
            true[i] = np.array([300 + 900 * t, 400 - 500 * t + 330 * t * t]) + rng.normal(0, 1.5, 2)
            pts.append(true[i][None])
        cands[i] = np.vstack(pts)
    path = ball.find_flights(times, cands, 40, 11.0)[0]
    right = [i for i in path if i in true and np.linalg.norm(path[i] - true[i]) < 4]
    assert len(right) >= .85 * len(true) and len(right) >= .85 * len(path)
    assert ball._joins(path, times, 12 / 30, np.array([300, 400.])) < 6


def _person(kit, rng, front=None):
    """A player on grass, 40 x 100 px. front is a second kit covering the right half."""
    img = np.full((120, 80, 3), (60, 130, 70), np.uint8)
    def wear(k, x0, x1):
        shirt, stripe, shorts = k
        for x in range(x0, x1):
            img[20:62, x] = stripe if stripe and (x // 5) % 2 else shirt
        img[62:82, x0:x1] = shorts
    wear(kit, 22, 58)
    if front:
        wear(front, 42, 78)
    img = np.clip(img + rng.normal(0, 12, img.shape) + rng.normal(0, 12), 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (5, 5), 0)


KITS = {"stripes": ((150, 60, 30), (235, 235, 235), (150, 60, 30)), "pink": ((110, 50, 230), None, (110, 50, 230)),
        "hoops": ((25, 25, 25), (235, 235, 235), (25, 25, 25)), "maroon": ((45, 30, 130), None, (235, 235, 235))}
REFEREE = ((20, 20, 20), None, (20, 20, 20))


@pytest.mark.parametrize("one,two", [("stripes", "pink"), ("hoops", "maroon"), ("stripes", "maroon")])
def test_striped_kits_are_told_apart(one, two):
    rng = np.random.default_rng(1)
    who = [one] * 7 + [two] * 8 + ["referee"]
    runs = []
    for k in who:
        kit = KITS.get(k, REFEREE)
        r = [teams.look(_person(kit, rng), (20, 15, 60, 115)) for _ in range(5)]
        # every player is also crossed by an opponent for a while
        other = KITS[two if k == one else one]
        r += [teams.look(_person(kit, rng, other), (20, 15, 60, 115), [(40, 17, 80, 119)]) for _ in range(6)]
        runs.append(r)
    kits, names = teams.Kits.sort(runs)
    assert len(set(names[:7])) == 1 and len(set(names[7:15])) == 1 and names[0] != names[7]
    assert "other" not in names[:15]
    if one != "hoops":           # known weakness: half of black and white hoops is a referee's black
        assert names[15] == "other"
    assert kits.judge([teams.look(_person(KITS[two], rng), (20, 15, 60, 115))] * 3)[0] == names[7]


def test_a_hidden_player_does_not_hand_their_marker_to_an_opponent():
    """A striped attacker vanishes behind a pink defender just as the defender comes into view."""
    rng = np.random.default_rng(2)
    def sight(kit):
        return teams.look(_person(KITS[kit], rng), (20, 15, 60, 115))
    log = []
    for n in range(20):
        t = n / 10
        seen = [((4 + 3 * i, 12), "stripes") for i in range(4)] + [((4 + 3 * i, -12), "pink") for i in range(5)]
        seen.append(((5, .2 * n), "stripes" if n < 10 else "pink"))   # one path, two people
        xy, kits = zip(*seen)
        log.append((t, np.array(xy, float), ["other"] * len(xy), [.9] * len(xy), None, None, [sight(k) for k in kits]))
    rough = track.Tracker()
    for s in log:
        rough.update(*s)
    assert len(rough.runs()) == 10            # the first pass takes them for one player
    runs = track.again(rough, log).runs()
    near = sorted((k for k in runs if abs(k.z[0][1]) < 5), key=lambda k: k.t[0])
    assert len(runs) == 11 and [round(k.t[0], 1) for k in near] == [0, 1]
    assert {near[0].team, near[1].team} == {"A", "B"}

    # A and B must mean the same on both passes, even if the second would have named them the other way.
    kits = rough.kits
    other_way = track.Tracker(known=teams.Kits(kits.kits[::-1], kits.typical[::-1]))
    for s in log:
        other_way.update(*s)
    flipped = {k.id: k.team for k in other_way.runs()}
    assert all(flipped[k.id] == {"A": "B", "B": "A"}[k.team] for k in runs)


def test_a_player_only_faintly_seen_is_still_followed():
    """Half hidden in a crowd, a player may never score high enough to start a run on the first pass."""
    rng = np.random.default_rng(3)
    log = []
    for n in range(10):
        seen = [((4 + 3 * i, 12), "stripes", .9) for i in range(5)] + [((4 + 3 * i, -12), "pink", .9) for i in range(5)]
        seen.append(((5, 0), "pink", .4))
        xy, kits, scores = zip(*seen)
        looks = [teams.look(_person(KITS[k], rng), (20, 15, 60, 115)) for k in kits]
        log.append((n / 12, np.array(xy, float), ["other"] * len(xy), scores, None, None, looks))
    rough = track.Tracker()
    for s in log:
        rough.update(*s)
    assert len(rough.runs()) == 10
    runs = track.again(rough, log).runs()
    faint = [k for k in runs if abs(k.z[0][1]) < 5]
    assert len(runs) == 11 and len(faint) == 1
    assert faint[0].team == next(k.team for k in runs if k.z[0][1] < -5)


def test_a_second_box_on_a_player_does_not_take_them_over():
    """For one frame the detector draws a small box inside the player's own, with its feet a little further off."""
    tr = track.Tracker()
    for n in range(24):
        spot = [(10 - .25 * n, .1 * n)]
        if n == 10:
            spot.append((spot[0][0] + .8, spot[0][1]))
        elif n > 10:
            spot[0] = (spot[0][0] + .8, spot[0][1])   # then only one box, where the small one was
        tr.update(n / 12, spot, ["A"] * len(spot), [.8] * len(spot))
    runs = tr.runs()
    assert len(runs) == 1 and runs[0].t[0] == 0 and runs[0].t[-1] == 23 / 12


def test_the_attacking_team_guess_compares_players_at_the_kick():
    """An attacker first seen late has already run in, and must not pass for a defender."""
    def run(team, x, t):
        return {"team": team, "x": x, "path": [[t, x, 0], [2, 1, 0]]}
    players = [run("A", x, 0) for x in (9, 10, 11)] + [run("A", 1, 1.2)] * 5 + [run("B", x, 0) for x in (3, 4, 5)]
    assert auto.attacking(None, None, None, 0, None, None, players) == ("A", False)


@pytest.mark.parametrize("other, lead, certain", [("A", .3, True), ("A", .03, False), ("B", .3, False)])
def test_the_corner_taker_is_only_certain_when_both_sets_of_kits_agree(other, lead, certain):
    from types import SimpleNamespace as N
    img = np.full((720, 1280, 3), (40, 120, 40), np.uint8)
    flat = pitch.PitchMap(np.array([[10., 0, 600], [0, 10, 300], [0, 0, 1]]), (1280, 720))
    u, v = flat.to_image([(0, 30)])[0]
    class Film:
        at = staticmethod(lambda t: 0)
        __getitem__ = lambda self, i: img
    def finder(crop):        # someone standing in the middle, where the ball is
        h, w = crop.shape[:2]
        return [detect.Detection((w / 2 - 10, h / 2 - 50, w / 2 + 10, h / 2), .9)]
    kits = N(judge=lambda looks: ("A", .3), second=N(judge=lambda looks: (other, lead)))
    said = auto.attacking(Film(), N(first=0, maps=[flat]), np.array([0., 30.]), 1, finder, kits, [])
    assert said == (("A", True) if certain else (None, False))


def test_players_are_followed_when_the_camera_is_already_known(monkeypatch):
    """A fast zoom can defeat a second attempt at following the camera, so there must not be one."""
    from cornertracker import camera
    def boom(*a, **k):
        raise camera.CameraLost("blurred")
    monkeypatch.setattr(camera.CameraTracker, "__init__", boom)
    maps = [pitch.PitchMap(np.array([[1., 0, 100 + 5 * i], [0, 10, 400], [0, 0, 1]]), (500, 400)) for i in range(6)]
    img = np.zeros((720, 1280, 3), np.uint8)
    _, used = track.follow(((i / 10, img) for i in range(6)), maps[0], lambda *a, **k: [], known=maps)
    assert [m for _, m in used] == maps


def test_too_few_players_to_name_teams():
    rng = np.random.default_rng(0)
    runs = [[teams.look(_person(KITS["pink"], rng), (20, 15, 60, 115))]] * 3
    assert teams.Kits.sort(runs) == (None, ["other"] * 3)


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


def test_a_saved_corner_keeps_what_was_unsure(client):
    c = corner(ROUTINES[0], "L", np.random.default_rng(0))
    c = client.post("/api/corners", json={**c, "unsure": ["attacking", "contact"]}).json()
    assert client.get("/api/corners").json()[0]["unsure"] == ["attacking", "contact"]
    assert "1 of 1 still has things to check" in client.get("/report").text
    client.post("/api/corners", json={**c, "unsure": []})          # settled, then saved again
    assert client.get("/api/corners").json()[0]["unsure"] == []
    assert "to check" not in client.get("/report").text
    old = {k: v for k, v in c.items() if k != "unsure"}            # saved before this was kept
    web.save([old])
    assert client.get("/report").status_code == 200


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
    monkeypatch.setattr(web, "_detector", synth.FakeDetector([s[4] for s in sc[::24 // web.FPS]]))
    monkeypatch.setattr(web.auto, "find_ball", lambda *a: ball.Flight())
    v = client.post("/api/video", files={"file": ("c.mp4", path.read_bytes())}).json()
    assert abs(v["seconds"] - 49 / 24) < .1
    assert client.get(f"/api/video/{v['id']}/frame?t=0.5").headers["content-type"] == "image/jpeg"
    r = client.post("/api/auto", json=dict(vid=v["id"], clicks=synth.clicks(sc[0][1]), kick=0, contact=2))
    assert r.status_code == 200, r.text
    for _ in range(400):
        j = client.get("/api/job/" + r.json()["job"]).json()
        assert j["error"] is None
        if j["result"]:
            break
        time.sleep(.05)
    out = j["result"]
    assert out["finish"] == pytest.approx(2, abs=.06)      # the clip ends there
    assert 10 <= len(out["players"]) <= 14
    assert "side" in out["unsure"] and "markings" not in out["unsure"]   # no ball, so it must ask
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
