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

Try it first with `samples/university-attack.mp4`, a short piece of real match footage.

1. **Load** a clip or screenshot. For a clip, move to the kick and press *Kick is here*, then do the same for first contact.
2. **Markings.** Choose a dot on the board, then click the same spot in the footage. Use five or more, spread out. The page shows how accurate the fit is.
3. **Players.** For a screenshot, press *Find players* and fix mistakes. Expect to add a few in a crowded six-yard box.
4. **Runs.** For a clip, press *Track runs*. For a screenshot, drag from each player to where they ended up.
5. **Delivery.** Click where the ball was first touched.

Press play to watch the footage and the board together. Save a few corners from one team and open the report to see their patterns, then print it to PDF from the browser.

## How it works

| Step | File | Method |
|---|---|---|
| Pixels to metres | `pitch.py` | Homography from clicked markings, checked by leaving each one out |
| Diagram and report | `diagram.py` | SVG and printable HTML |
| Players | `detect.py` | YOLOX on the full frame plus zoomed tiles, merged with NMS. In clips, most frames only search around known players. Anyone whose feet are off the pitch is dropped |
| Teams | `teams.py` | K-means on grass-masked shirt colour, learned from the first four frames and then locked |
| Camera | `camera.py` | Optical flow and a RANSAC homography against a key frame |
| Runs | `track.py` | A Kalman filter per player, in metres, that knows depth is less certain than width. ByteTrack-style two-pass matching, then smoothing and joining broken runs |
| Routines | `routines.py` | Right-side corners mirrored, runs paired with the Hungarian algorithm, then hierarchical clustering |

## Tested so far

`python -m pytest -s` runs everything.

**Real footage.** The sample clip has real players, a tackle and a panning, zooming camera. Seven players' positions were marked by eye at three moments, and a run counts as right if it stays within 1.5 m at all three.

| | First version | Now |
|---|---|---|
| Runs right | 4 of 7 | 6 of 7 |
| Work per second of video, two CPU cores | 25.8 s | about 1.5 s with OpenVINO, 6 s without |

Across three camera moves and three frame rates it got 5 or 6 of 7 right each time. The usual miss is a defender running in front of a team-mate who is sitting on the grass after a tackle.

This is one 3.8 second passage of open play, filmed by a virtual camera inside a panorama. **It has not been tested on a real corner clip**, where the box is more crowded, so expect to correct more.

**One broadcast screenshot of a corner.** Median leave-one-out error 0.39 m, worst 1.01 m. It found 13 people on the pitch, all sorted correctly, and missed several hidden in the six-yard box.

**Simulated corners.** 12 of 12 runs right in each of 20 trials with 12% missed detections, and three invented routines grouped correctly in 10 of 10 trials. The simulation is kinder than real football.

## Limits

- A ball in the air cannot be placed with a ground homography, so you mark where it was first touched.
- The camera must stay in one place and may only turn and zoom. A cut to another shot stops tracking.
- A player's position is taken from the bottom of their box, so hidden feet cause errors.
- Lens distortion is not corrected.
- Clips can be up to 8 seconds from kick to first contact.
- Players more than about 32 m from goal are left out of the board.

## Footage

Your clips and saved corners stay in `data/`, which git ignores. Keep them out of the repo and only use footage you have permission to use. YOLOX is Apache 2.0.
