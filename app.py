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

from cornertracker import diagram, pitch, routines
from cornertracker.camera import CameraLost
from cornertracker.detect import Detector
from cornertracker.teams import TeamModel, shirt_colour
from cornertracker.track import follow

ROOT = Path(__file__).parent
DATA = ROOT / "data"
STORE = DATA / "corners.json"
FPS = 6  # frames per second used for tracking
app = FastAPI(title="Corner kick tracker")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
_lock = threading.Lock()
_detector: Detector | None = None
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
    path: list[tuple[float, float, float]] = Field(default_factory=list)  # seconds, x, y
    source: Literal["found", "moved", "added"] = "added"


class Corner(BaseModel):
    id: str = ""
    team: str = ""
    seconds: float = 2.0  # from kick to first contact
    side: Literal["L", "R"]
    attacking: Literal["A", "B"]
    players: list[Player]
    delivery: Point | None = None
    swing: str = ""
    outcome: str = ""
    notes: str = ""
    match: str = ""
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


def load() -> list[dict]:
    return json.loads(STORE.read_text()) if STORE.exists() else []


def save(rows):
    DATA.mkdir(exist_ok=True)
    tmp = STORE.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, indent=1))
    tmp.replace(STORE)


def video(vid: str) -> cv2.VideoCapture:
    path = DATA / f"{vid}.video"
    if not re.fullmatch(r"[0-9a-f]{32}", vid) or not path.exists():
        raise HTTPException(404, "That video is no longer here. Load it again.")
    return cv2.VideoCapture(str(path))


def grab(cap, t):
    cap.set(cv2.CAP_PROP_POS_MSEC, max(t, 0) * 1000)
    ok, img = cap.read()
    if not ok:
        raise HTTPException(400, "Could not read that moment of the video.")
    return img


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/marks")
def marks():
    return {"marks": pitch.MARKS, "lines": [l.tolist() for l in pitch.LINES]}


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
    cap = cv2.VideoCapture(str(path))
    fps, n = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    if not cap.isOpened() or fps <= 0 or n <= 0:
        path.unlink()
        raise HTTPException(400, "That file could not be read as a video.")
    return {"id": vid, "fps": fps, "seconds": n / fps}


@app.get("/api/video/{vid}/frame")
def frame(vid: str, t: float = 0):
    ok, buf = cv2.imencode(".jpg", grab(video(vid), t), [cv2.IMWRITE_JPEG_QUALITY, 92])
    return Response(buf.tobytes(), media_type="image/jpeg")


@app.post("/api/detect")
def detect(clicks: str = Form(...), file: UploadFile | None = File(None),
           vid: str = Form(""), t: float = Form(0)):
    if file is not None:
        img = cv2.imdecode(np.frombuffer(file.file.read(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(400, "That file could not be read as an image.")
    else:
        img = grab(video(vid), t)
    try:
        m = pitch.fit(json.loads(clicks))
    except ValueError as e:
        raise bad(e)
    dets = detector()(img, m)
    cols = [shirt_colour(img, d.box) for d in dets]
    model = TeamModel.fit(cols)
    xy = m.to_pitch([d.foot for d in dets]) if dets else []
    return {"players": [
        {"x": float(p[0]), "y": float(p[1]), "score": round(d.score, 3),
         "team": model.assign(c) if model else "other"}
        for d, c, p in zip(dets, cols, xy)]}


class TrackIn(BaseModel):
    vid: str
    clicks: Clicks
    kick: float
    contact: float


@app.post("/api/track")
def track(body: TrackIn):
    """Start following everyone from the kick to first contact. Poll /api/job."""
    if not 0.3 <= body.contact - body.kick <= 8:
        raise HTTPException(400, "First contact should be 0.3 to 8 seconds after the kick.")
    try:
        m = pitch.fit(body.clicks)
    except ValueError as e:
        raise bad(e)
    cap, net = video(body.vid), detector()
    if not _busy.acquire(blocking=False):
        raise HTTPException(409, "Another clip is still being tracked. Try again when it finishes.")
    jid = uuid.uuid4().hex
    _jobs.clear()
    job = _jobs[jid] = {"progress": 0.0, "result": None, "error": None}

    def work():
        try:
            job["result"] = run_track(cap, net, m, body.kick, body.contact, job)
        except (CameraLost, HTTPException) as e:
            job["error"] = getattr(e, "detail", None) or str(e)
        except Exception as e:  # the page must hear about it, or it waits forever
            job["error"] = f"Tracking stopped: {e}"
            raise
        finally:
            cap.release()
            _busy.release()
    threading.Thread(target=work, daemon=True).start()
    return {"job": jid}


@app.get("/api/job/{jid}")
def job(jid: str):
    if jid not in _jobs:
        raise HTTPException(404, "That tracking run is no longer here. Start it again.")
    return _jobs[jid]


def run_track(cap, net, m, kick, contact, job) -> dict:
    length = contact - kick

    def frames():
        # Read forward instead of seeking: seeking is slow and can be off by frames.
        fps = cap.get(cv2.CAP_PROP_FPS)
        img, i, due = grab(cap, kick), 0, 0.0
        while i / fps <= length + 1e-6:
            last = i / fps + 1 / fps > length  # always include first contact
            if i / fps >= due - 1e-6 or last:
                yield i / fps, img
                due += 1 / FPS
            if not cap.grab():
                return
            i += 1
            if i / fps >= due - 1e-6 or i / fps + 1 / fps > length:
                ok, img = cap.retrieve()
                if not ok:
                    return

    tr, maps = follow(frames(), m, net, progress=lambda t: job.update(progress=min(t / length, 1)))
    out = []
    for k in tr.runs(min_seconds=min(.6, length * .5)):
        p = k.path()
        if p[:, 1].min() > 32:  # never came near the box
            continue
        out.append({"x": p[0, 1], "y": p[0, 2], "team": k.team,
                    "end": {"x": p[-1, 1], "y": p[-1, 2]}, "path": p.round(2).tolist(),
                    "partial": bool(p[0, 0] > .3 or p[-1, 0] < length - .4)})
    return {"players": out, "maps": [{"t": t, "G": (q.G / q.G[2, 2]).tolist()} for t, q in maps]}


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
