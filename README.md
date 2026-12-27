# Corner kick tracker

Turns footage of a corner kick into a top-down diagram of who ran where, then groups a team's corners into routines and prints a one-page report.

It needs no sensors or GPS, only a screenshot or a short clip where the penalty box lines are visible. You stay in control: the software suggests, and you correct.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m cornertracker.detect    # downloads the detection model once, 36 MB
python app.py                     # then open http://127.0.0.1:8000
```

1. **Markings.** Pick a dot on the small pitch and click the same spot in the frame. Use five or more, spread out. The page shows how accurate the fit is.
2. **Players.** Press *Find players*, then fix mistakes. Expect to add a few in a crowded six-yard box.
3. **Runs.** Drag from each player to where they were at first contact. With a clip, *Track runs* does it for you.
4. **Delivery.** Click the grass under the ball at first contact, then save.

*Open report* groups the saved corners. Print it to PDF from the browser. It treats all saved corners as one team's, so clear them before starting another team.

## How it works

| Step | File | Method |
|---|---|---|
| Pixels to metres | `pitch.py` | Homography from clicked markings, checked by leaving each one out |
| Diagram and report | `diagram.py` | SVG and printable HTML |
| Players | `detect.py` | YOLOX on the full frame plus zoomed tiles, merged with NMS. Anyone whose feet are off the pitch is dropped |
| Teams | `teams.py` | K-means on grass-masked shirt colour, locked after the first frame |
| Camera | `camera.py` | Optical flow and a RANSAC homography against a key frame |
| Runs | `track.py` | ByteTrack-style two-pass matching, done in metres instead of pixels |
| Routines | `routines.py` | Right-side corners mirrored, runs paired with the Hungarian algorithm, then hierarchical clustering |

## Tested so far

`python -m pytest -s` runs everything against a simulated camera where true positions are known.

| Test | Result |
|---|---|
| Position error with 1.5 px of click noise | median 0.06 m, 95% within 0.15 m |
| Runs recovered through a pan and zoom, with 12% missed detections | 10 to 12 of 12 in each of 20 trials |
| Three invented routines, mixed sides, 0.7 m of noise | grouped correctly in 10 of 10 trials |

The simulation is kinder than real football: the crowd is still, there is no motion blur, and player detections are simulated, so those figures say nothing about how well players are found.

On one real broadcast frame, the median leave-one-out error was 0.39 m and the worst 1.01 m. The detector returned 13 people on the pitch, all sorted correctly, and missed several hidden behind others in the six-yard box. **Tracking has not yet been tested on real video.**

## Limits

- A ball in the air cannot be placed with a ground homography, so you mark where it was first touched.
- The camera must stay in one place and may only turn and zoom. A cut to another shot stops tracking.
- A player's position is taken from the bottom of their box, so hidden feet cause errors.
- Lens distortion is not corrected.
- Tracking runs on the CPU and takes roughly 30 to 40 seconds per second of video on two cores.

## Footage

Clips and saved corners stay in `data/`, which git ignores. Keep them out of the repo and only use footage you have permission to use. YOLOX is Apache 2.0.
