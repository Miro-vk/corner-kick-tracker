"""Local web app. Run: python app.py, then open http://127.0.0.1:8000"""
from __future__ import annotations

import json
import re
import threading
import uuid
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from cornertracker import auto, autopitch, clip, diagram, pitch, pitchmodel, routines
from cornertracker.camera import CameraLost
from cornertracker.detect import Detector
from cornertracker.teams import TeamModel, shirt_colour
from cornertracker.track import follow, stitch

ROOT = Path(__file__).parent
DATA = ROOT / "data"
STORE = DATA / "corners.json"
AFTER = 1.5  # seconds to keep following after the first touch, unless the shot ends or you say when.
             # On nine real corners play was over 0.6 to 1.7 s after it, and once 3.5 s.
FPS = 12  # frames per second followed from kick to first touch: fewer lose players who are only glimpsed in a crowd
AFTER_FPS = 6  # and after it, for the replay only
app = FastAPI(title="Corner kick tracker")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
_lock = threading.Lock()
_detector: Detector | None = None
_finder = None
_busy = threading.Lock()   # one clip at a time
_jobs: dict[str, dict] = {}

Clicks = dict[str, tuple[float, float]]


class Point(BaseModel):
    x: float
    y: float


class Player(Point):
    team: Literal["A", "B", "other"]
    label: str = ""
    taker: bool = False
    end: Point | None = None
    path: list[tuple[float, float, float]] = Field(default_factory=list)  # seconds, x, y, up to the first touch
    after: list[tuple[float, float, float]] = Field(default_factory=list)  # and from there until play ends
    source: Literal["found", "moved", "added"] = "added"


class Corner(BaseModel):
    id: str = ""
    team: str = ""
    seconds: float = 2.0  # from kick to first contact
    finish: float | None = None  # from kick to the end of play
    side: Literal["L", "R"]
    attacking: Literal["A", "B"]
    players: list[Player]
    delivery: Point | None = None
    swing: str = ""
    outcome: str = ""
    notes: str = ""
    match: str = ""
    # What the tracker was unsure of and nobody has settled, so a guess still shows as one later.
    unsure: list[Literal["markings", "kick", "contact", "side", "attacking", "delivery"]] = Field(default_factory=list)
    # What the detector said before you corrected it, for measuring it later.
    detected: list[dict] = Field(default_factory=list)


def bad(e) -> HTTPException:
    return HTTPException(400, str(e))


def detector() -> Detector:
    global _detector
    if _detector is None:
        try:
            _detector = Detector()
        except FileNotFoundError as e:
            raise HTTPException(503, str(e))
    return _detector


def finder():
    """The trained pitch model, if there is one in models/. The tracker works without it."""
    global _finder
    if _finder is None and pitchmodel.WEIGHTS.exists():
        _finder = pitchmodel.PointFinder()
    return _finder


def load() -> list[dict]:
    return json.loads(STORE.read_text()) if STORE.exists() else []


def save(rows):
    DATA.mkdir(exist_ok=True)
    tmp = STORE.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, indent=1))
    tmp.replace(STORE)


_auto: dict[str, dict] = {}   # what was worked out for the clip in use


def video(vid: str) -> clip.Clip:
    path = DATA / vid
    if not re.fullmatch(r"[0-9a-f]{32}", vid) or not path.with_suffix(".json").exists():
        raise HTTPException(404, "That video is no longer here. Load it again.")
    return clip.Clip(path)


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/marks")
def marks():
    return {"marks": pitch.MARKS, "lines": [l.tolist() for l in pitch.LINES]}


def fitted(m) -> dict:
    return {"H": m.H.tolist(), "G": (m.G / m.G[2, 2]).tolist(), "errors": {}}


class FitIn(BaseModel):
    clicks: Clicks


@app.post("/api/fit")
def fit(body: FitIn):
    try:
        m = pitch.fit(body.clicks)
    except ValueError as e:
        raise bad(e)
    return {"H": m.H.tolist(), "G": m.G.tolist(), "overlay": m.overlay(),
            "errors": pitch.check(body.clicks)}


@app.post("/api/video")
def add_video(file: UploadFile = File(...)):
    DATA.mkdir(exist_ok=True)
    vid = uuid.uuid4().hex
    path = DATA / f"{vid}.video"
    with path.open("wb") as f:
        while chunk := file.file.read(1 << 20):
            f.write(chunk)
    try:
        info = clip.prepare(path, DATA / vid)
    except ValueError as e:
        for p in DATA.glob(vid + ".*"):
            p.unlink()
        raise bad(e)
    path.unlink(missing_ok=True)
    return {"id": vid, **{k: info[k] for k in ("fps", "seconds", "cut", "width", "height", "times")}}


@app.get("/api/video/{vid}/frame")
def frame(vid: str, t: float = 0):
    c = video(vid)
    return Response(c.jpeg(c.at(t)), media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


@app.post("/api/detect")
def detect(clicks: str = Form(""), file: UploadFile | None = File(None),
           vid: str = Form(""), t: float = Form(0)):
    if file is not None:
        img = cv2.imdecode(np.frombuffer(file.file.read(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(400, "That file could not be read as an image.")
    else:
        c = video(vid)
        img = c[c.at(t)]
    sure = True
    if clicks:
        try:
            m = pitch.fit(json.loads(clicks))
        except ValueError as e:
            raise bad(e)
    else:
        hit = autopitch.find(img, [d.box for d in detector()(img)])
        if hit is None:
            raise HTTPException(422, "The pitch lines were not clear enough to read. Place the markings by hand.")
        m, sure = hit.pitch, hit.sure and hit.score > auto.SURE
    dets = detector()(img, m)
    cols = [shirt_colour(img, d.box) for d in dets]
    model = TeamModel.fit(cols)
    xy = m.to_pitch([d.foot for d in dets]) if dets else []
    return {"fit": fitted(m), "sure": sure, "players": [
        {"x": float(p[0]), "y": float(p[1]), "score": round(d.score, 3),
         "team": model.assign(c) if model else "other"}
        for d, c, p in zip(dets, cols, xy)]}


def start(fn) -> dict:
    """Run fn(job) in the background, one clip at a time."""
    if not _busy.acquire(blocking=False):
        raise HTTPException(409, "Another clip is still being worked on. Try again when it finishes.")
    jid = uuid.uuid4().hex
    _jobs.clear()
    job = _jobs[jid] = {"progress": 0.0, "doing": "", "result": None, "error": None}

    def work():
        try:
            job["result"] = fn(job)
        except (CameraLost, HTTPException, auto.NoPitch) as e:
            job["error"] = getattr(e, "detail", None) or str(e)
        except Exception as e:  # the page must hear about it, or it waits forever
            job["error"] = f"This stopped unexpectedly: {e}"
            raise
        finally:
            _busy.release()
    threading.Thread(target=work, daemon=True).start()
    return {"job": jid}


class AutoIn(BaseModel):
    vid: str
    kick: float | None = None      # set these to overrule what was found
    contact: float | None = None
    end: float | None = None       # when play was over
    clicks: Clicks = Field(default_factory=dict)   # markings placed by hand
    at: float = 0                                  # and the moment they were placed on


@app.post("/api/auto")
def automatic(body: AutoIn):
    """Work out everything from the clip alone. Poll /api/job."""
    if body.kick is not None and body.contact is not None and not .3 <= body.contact - body.kick <= 8:
        raise HTTPException(400, "First contact should be 0.3 to 8 seconds after the kick.")
    hand = None
    if body.clicks:
        try:
            hand = pitch.fit(body.clicks)
        except ValueError as e:
            raise bad(e)
    c, net = video(body.vid), detector()
    return start(lambda job: run_auto(c, net, body, hand, job))


def run_auto(c, net, body, hand, job) -> dict:
    kick, contact = body.kick, body.contact
    known = _auto.get(body.vid)
    if known is None:
        job["doing"] = "Following the camera"
        known = {"parts": auto.shots(c, lambda f: job.update(progress=.15 * f))}
        _auto.clear()
        _auto[body.vid] = known
    marks = (tuple(sorted(body.clicks.items())), body.at) if hand else None
    if "shot" not in known or (marks and marks != known["marks"]):
        job.update(doing="Reading the pitch lines", progress=.15)
        if hand:
            shot = auto.map_by_hand(c, known["parts"], hand, body.at)
        else:
            shot = auto.map_shot(c, *auto.longest(known["parts"]), net, lambda f: job.update(progress=.15 + .4 * f), finder=finder())
        job.update(doing="Looking for the ball", progress=.55)
        found = auto.find_ball(c, shot, net) if shot.sure else auto.ball.Flight()
        known.update(shot=shot, ball=found, marks=marks)
    shot, b = known["shot"], known["ball"]
    a, z = c.times[shot.first], c.times[shot.first + len(shot.maps) - 1]
    unsure = [] if shot.sure else ["markings"]
    if kick is not None:
        found = b.kick is not None and abs(kick - b.kick) < .35
    else:
        found, kick = b.kick is not None, b.kick
        if not found or not b.kick_sure:
            unsure.append("kick")
        kick = a if kick is None else kick
    kick = float(np.clip(kick, a, max(a, z - .5)))
    if contact is None:
        contact = b.contact if found else None
        if contact is None or not b.contact_sure:
            unsure.append("contact")
        contact = kick + 1.4 if contact is None else contact
    contact = float(np.clip(contact, kick + .3, max(z, kick + .3)))
    # Nothing here can tell a goal or a clearance, so follow on for as long as most corners last and let the page say when play ended.
    finish = float(np.clip(contact + AFTER if body.end is None else min(body.end, contact + 15), contact, max(z, contact)))
    job.update(doing="Following the players", progress=.7)
    at = lambda t: shot.maps[int(np.clip(c.at(t) - shot.first, 0, len(shot.maps) - 1))]
    part = {"update": lambda progress: job.update(progress=.7 + .3 * progress)}
    out = run_track(c, net, at(kick), kick, contact, type("J", (), part), at, finish) if shot.sure else {"players": [], "kits": None}
    side, drop = b.side, None
    who = auto.taker(out["players"], b.spot) if b.spot and found else None
    attacking, certain = auto.attacking(c, shot, b.spot if found else None, kick, net, out.pop("kits"), out["players"])
    if who is not None:
        out["players"][who]["taker"] = True
        if certain:
            out["players"][who]["team"] = attacking
    if side is None:
        unsure.append("side")
    if not certain:
        unsure.append("attacking")
    if b.end and found and abs(contact - b.contact) < .15:
        i = auto.touched(out["players"], at(contact), b.end)
        if i is not None:
            drop = out["players"][i]["end"]
    if drop is None:
        unsure.append("delivery")
    every = max(1, round(len(shot.maps) / 150))
    maps = [{"t": c.times[shot.first + i] - kick, "G": (m.G / m.G[2, 2]).tolist()}
            for i, m in enumerate(shot.maps) if i % every == 0 or i == len(shot.maps) - 1]
    return {**out, "maps": maps if shot.sure else [], "fit": fitted(at(kick)) if shot.sure else None, "kick": kick, "contact": contact, "finish": finish if shot.sure else contact, "side": side,
            "attacking": attacking, "delivery": drop, "unsure": unsure,
            "ball": [[t - kick, u, v] for t, u, v in b.seen] if b.seen and found else []}


class TrainingIn(BaseModel):
    vid: str


@app.post("/api/training")
def training(body: TrainingIn):
    """Save frames of this clip with the markings labelled, for training/."""
    known = _auto.get(body.vid)
    if not known or "shot" not in known or not known["shot"].sure:
        raise HTTPException(400, "Match the pitch lines first, so there is something to save.")
    from training.points import METRES, End, write_label
    c, shot = video(body.vid), known["shot"]
    out = DATA / "training"
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(exist_ok=True)
    n, saved = len(shot.maps), 0
    # Frames next to each other teach nothing new, so take a dozen spread out.
    for k in np.unique(np.linspace(0, n - 1, min(12, max(2, int(n / c.fps / .3)))).astype(int)):
        img = c[shot.first + k]
        h, w = img.shape[:2]
        xy = shot.maps[k].to_image(METRES)
        seen = np.isfinite(xy).all(1) & (xy > 0).all(1) & (xy < (w, h)).all(1)
        if seen.sum() < 4:
            continue
        name = f"{body.vid[:8]}_{k:04d}"
        cv2.imwrite(str(out / "images" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        write_label(out / "labels" / f"{name}.txt", [End(np.nan_to_num(xy), seen)], w, h)
        saved += 1
    return {"saved": saved, "clip": body.vid[:8]}


@app.get("/api/job/{jid}")
def job(jid: str):
    if jid not in _jobs:
        raise HTTPException(404, "That tracking run is no longer here. Start it again.")
    return _jobs[jid]


def run_track(c, net, m, kick, contact, job, at=None, finish=None) -> dict:
    """Follow the players from kick to contact. m is the map at the kick; at(t) gives it at any time, if known.

    Runs, teams and ends are settled from kick to contact alone. What the same players
    do until `finish` is added as `after`, and never changes them.
    """
    length = contact - kick
    first, last = c.at(kick), c.at(contact)
    want = np.arange(0, length, 1 / FPS)
    use = sorted({c.at(kick + t) for t in want} | {first, last})
    mark = len(use)
    if finish is not None and at:
        use += sorted({i for t in np.arange(contact, finish + 1e-6, 1 / AFTER_FPS) if (i := c.at(t)) > last} | ({c.at(finish)} - set(range(last + 1))))
    whole = c.times[use[-1]] - c.times[first] or length
    frames = ((c.times[i] - c.times[first], c[i]) for i in use)
    tr, maps = follow(frames, m, net, progress=lambda t: job.update(progress=min(t / whole, 1)),
                      known=[at(c.times[i]) for i in use] if at else None, mark=mark)
    early = tr.early or tr
    later = {i: k for k in stitch(tr.done + tr.live) for i in k.ids} if len(use) > mark else {}
    touch = c.times[last] - c.times[first]
    out = []
    for k in early.runs(min_seconds=min(.6, length * .5)):
        p = k.path()
        if p[:, 1].min() > 32:  # never came near the box
            continue
        out.append({"x": p[0, 1], "y": p[0, 2], "team": k.team,
                    "end": {"x": p[-1, 1], "y": p[-1, 2]}, "path": p.round(2).tolist(),
                    "after": [q for q in later[k.ids[-1]].path().round(2).tolist() if q[0] > touch + .005] if later else [],
                    "partial": bool(p[0, 0] > .3 or p[-1, 0] < length - .4)})
    return {"players": out, "kits": early.kits, "maps": [{"t": t, "G": (q.G / q.G[2, 2]).tolist()} for t, q in maps]}


@app.post("/api/diagram")
def draw(c: Corner):
    return Response(diagram.svg(c.model_dump()), media_type="image/svg+xml")


@app.get("/api/corners")
def corners():
    return load()


@app.post("/api/corners")
def add_corner(c: Corner):
    if not any(p.team == c.attacking for p in c.players):
        raise HTTPException(400, "Mark at least one attacker before saving.")
    row = {**c.model_dump(), "id": c.id or uuid.uuid4().hex}
    with _lock:
        rows = load()
        at = [i for i, x in enumerate(rows) if x["id"] == row["id"]]
        if at:
            rows[at[0]] = row
        else:
            rows.append(row)
        save(rows)
    return row


@app.delete("/api/corners/{cid}")
def drop(cid: str):
    with _lock:
        save([c for c in load() if c["id"] != cid])
    return {"ok": True}


@app.get("/api/routines")
def groups():
    rows = load()
    return {"groups": [[rows[i]["id"] for i in g] for g in routines.group(rows)],
            "tendencies": routines.tendencies(rows)}


@app.get("/report", response_class=HTMLResponse)
def report(team: str = "", note: str = "", source: str = ""):
    rows = [c for c in load() if not team or c.get("team", "") == team]
    if not rows:
        return HTMLResponse("<p>No corners saved for this team yet.</p>")
    return diagram.report(rows, team, note, source)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
