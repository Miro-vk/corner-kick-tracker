# Corner kick tracker

Drop in a clip of a corner kick. About a minute later you get a top-down replay of every run, the moment of the kick and the first touch, which team was attacking, and which attackers were in space when the ball arrived. Save a few corners from one team and it groups them into routines and prints a one-page report.

There is nothing to click unless it is unsure of something, and then it says what. It needs no sensors or GPS.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m cornertracker.detect    # downloads the detection model once, 36 MB
python app.py                     # then open http://127.0.0.1:8000
```

**Load a clip** and wait. Then press play to watch the footage and the board together. The *Result* tab charts how far each attacker in the box was from the nearest defender at the first touch, with a line at 2.5 m. A line chart under it shows the same distance from the kick to the first touch, so you can see when someone got free. Hover to read a moment, click to go to it. If a defender who was lost from view could have been inside 2.5 m, the line breaks off and the attacker is not counted as free. On the board, everyone past that line gets a circle drawn to scale with no defender inside it. Any number that rests on something the tracker was unsure of is tagged *to check*, and keeps the tag when the corner is saved until you change it or confirm it.

Clips work best when they are one continuous shot from the main camera, start a second or two before the kick, and show the penalty box lines. Phone screen recordings are fine: black bars, title cards, cuts and other footage around the corner are dealt with. Only the first 20 seconds are used.

If something is wrong, the other tabs are for fixing it:

- **Markings.** If the pitch lines could not be read, place five or more by hand and press *Work out the rest*.
- **Players.** Change a team, add or remove someone, name them.
- **Runs.** Drag from a player to where they ended up.
- **Delivery.** Click where the ball was first touched.
- **Kick is here / First touch is here** under the footage move those moments and follow the players again.
- **Play is over here** sets where the replay stops. The tracker cannot tell a goal or a clearance, so until you press it, it follows the players for 1.5 seconds after the first touch, or until the camera shot ends, and calls that point *Tracking ends*. That is a typical length, not a reading of the play. Going by eye on nine real corners, play was over 0.6 to 1.7 seconds after the touch on eight of them. The ninth was a scramble that lasted about 3.5 seconds, so it stops too early there. Move to a later moment and press the button to follow for longer.

The menu beside them plays either the corner or the whole clip. *Hide players* takes the dots off the footage.

A screenshot works too, but gives positions and no runs.

## How it works

| Step | File | Method |
|---|---|---|
| Any upload to clean frames | `clip.py` | Crops black bars, keeps every frame with its true time. The page plays these same frames, so the dots always match the picture |
| Finding the pitch | `autopitch.py` | Neighbouring frames are laid over each other so players fade and faint lines stand out. White lines are matched to the real markings in every way that fits, and impossible cameras are thrown out. Several frames must agree |
| A faster first guess (optional) | `pitchmodel.py` | A trained YOLO pose model finds 11 points of the box. Its guess is slid onto the painted lines and must score as well as any other |
| Finding the goal | `goal.py` | Small grounds are filmed from low down with little paint showing. The goal frame is always 7.32 × 2.44 m, so it limits where the camera can be, and the painted lines settle the rest |
| Finding the ball | `ball.py` | Learns how the ball looks on its spot, then looks for one small speck moving fast along a smooth curve that starts there |
| Putting it together | `auto.py` | Splits the clip into shots, picks the attacking team from the taker's shirt, and records what it is unsure of |
| Pixels to metres | `pitch.py` | Homography from the markings. Hand-placed ones are checked by leaving each one out |
| Diagram and report | `diagram.py` | SVG and printable HTML |
| Players | `detect.py` | YOLOX on the full frame plus zoomed tiles, merged with NMS. In clips, most frames only search around known players. Anyone whose feet are off the pitch is dropped |
| Teams | `teams.py` | Settled from each player's whole run: the full mix of colours in shirt and shorts, not the average, so stripes work. Frames where someone stands in the way count less |
| Camera | `camera.py` | Optical flow and a RANSAC homography against a key frame |
| Runs | `track.py` | A Kalman filter per player, in metres, that knows depth is less certain than width. ByteTrack-style two-pass matching, then smoothing and joining broken runs. Each clip is followed twice: once to learn the kits, then again using them, so players who cross keep their own markers |
| Routines | `routines.py` | Right-side corners mirrored, runs paired with the Hungarian algorithm, then hierarchical clustering |

## Tested so far

**Nine real corners, with no input at all.** Four Premier League broadcast clips and five from small grounds, from both sides, day and night. They are not in this repo. Kick times were checked by eye on frames.

| Clip | Pitch lines | Side | Attacking team | Kick, found (by eye) | First touch |
|---|---|---|---|---|---|
| Man Utd v Leicester | right | right | right | 1.69 s (1.70) | right |
| Newcastle v Arsenal | right | right | right | 2.71 s (2.72) | right |
| Hull v Liverpool, night | right | right | right | 1.53 s (1.63) | about 0.1 s early |
| Burnley v Arsenal | right | right | right | 0.79 s (0.80) | right |
| Darlington v Scarborough | right | right | right | 4.49 s (about 4.5) | asks |
| Worcester City v Leiston, night | right | right | right | 7.42 s (about 7.45), asks | asks |
| South Shields v Darlington, night | right | right | **wrong, but asks** | 0.93 s (about 0.95) | 2.69 s, not checked |
| Southport v Merthyr, night | right | right | **wrong, but asks** | asks: the camera pans off the ball first | asks |
| Southport v Bedford, sunshine | **not found, asks** | asks | asks | asks | asks |

When the last four small-ground clips were first tried, the tracker read none of them. Using the goal frame fixed three, and the older Southport night clip. The method has now been tuned on all nine, so expect it to do worse on new ones.

**A fair test.** Three clips the tracker had never seen were then run once, with the code frozen at `ec4dc73`. **None of the three worked unaided.** It gave no wrong answer as certain: it asked on two and stopped with an error on one.

| Clip | First run | After fixing the bugs it showed |
|---|---|---|
| Carlisle v Tamworth, night | stopped with an error in a fast zoom | pitch, side, kick, first touch and attacking team right; asks about the kick and the team. Several blue players in the goalmouth are put on the white team |
| Grimsby v Oldham, night | pitch right, no kick or side | side and attacking team right; kick 5.22 s (about 5.4), asks |
| Hitchin v Bury, Veo camera, short corner | pitch not found, asks | the same |

Those three have now been used for fixes too, so they no longer count as unseen.

**A second fair test, 2 January 2027.** Nine new Arsenal corners were run once, with the code frozen at `8de9868` and without the optional trained model. The side, kick and first touch were written down from the footage before looking at any result. **The pitch, side, kick and attacking team were right on all nine**, and four of the nine had nothing left to ask.

| Clip | Side | Attacking | Kick (by eye) | First touch (by eye) |
|---|---|---|---|---|
| Arsenal v Bayern | right | right | 1.30 s (1.36) | 3.00 s (2.92), asks |
| Arsenal v Wolves | right | right | 2.28 s (2.31) | **4.46 s (4.25), did not ask** |
| Arsenal v Aston Villa | right | right, asks | 2.42 s (2.42) | 4.49 s (4.50) |
| Portsmouth v Arsenal | right | right, asks | 3.26 s (3.33) | asks; cannot be told by eye either |
| Chelsea v Arsenal, White's goal | right | right | 0.94 s (0.95) | 2.34 s (2.90), asks |
| Inter v Arsenal | right | right | 0.12 s (0.14) | 2.77 s (2.73) |
| Arsenal v Man Utd | right | right, asks | 0.94 s (1.01) | 2.91 s (2.90) |
| Arsenal v Chelsea, Saliba's goal | right | right | 0.46 s (0.55) | 2.89 s (2.75), did not ask |
| Arsenal v Chelsea, Timber's goal | right | right | 3.97 s (4.03) | 5.62 s (5.52) |

- **These are easier clips than the first fair test.** They are all sharp top-level TV pictures of one team, from the same highlights video, and every one is a goal. Arsenal corners were also among the clips used for tuning. This says nothing new about small grounds.
- **Teams are still wrong in crowds.** By eye, about 9 of the 120 or so players who could be told apart at the first touch had the wrong team. They are on Bayern, Wolves, Villa and Man Utd. Most are two players who crossed in the goalmouth and swapped markers. The tracker does not ask about these, and they change who counts as free.
- **Some players in the goalmouth are missed**, most of all on Bayern.
- **Grouping into routines did not work.** Of the nine, Villa and Man Utd were put together and the other seven were each left alone, although three went to the far post. Nine corners may be too few, but until now this had only been tried on simulated corners.

**Fixing the swapped markers.** When two players cross and one is hidden, their marker could move to the other. The tracker was following players with a rough idea of the shirts taken from the first four frames. The full kit comparison, which is much better, was only used at the end. It now learns the kits first and follows the same sightings again, and never gives a sighting that is plainly one team to a player of the other.

To measure it, 599 sightings from five moments in each of the nine clips were labelled by eye, starting from the machine's own guess and leaving out boxes that hold two players.

| | Before | After |
|---|---|---|
| Wrong team, all five moments (of 599) | 36 | 19 |
| Player not followed, all five moments | 29 | 31 |
| Wrong team, at the first touch (of 123) | 11 | 4 |
| Player not followed, at the first touch | 9 | 10 |

**This was built on these nine clips, so they are no longer unseen**, and new clips may gain less. Five of the 19 left are one Wolves player whose pale green shirt is taken for grass. Two players on the same team can still swap, and this count cannot see that. Players glimpsed for only 0.4 s are now kept, and a few of those short runs mix two people.

The same count was then made on four older clips the fix was not built on (Fulham, Burnley, Newcastle and Hull), 214 sightings in all. Wrong team went from 7 to 4 and not followed from 11 to 9. Burnley gained most (4 to 1) and Newcastle got one worse (2 to 3). These clips had been used for earlier tuning, and their short runs were looked at during this fix, so this is a fairer check but not a fair test.

Seven of the older clips have team labels here. Five score the same as before, and Worcester and South Shields each score one worse (5 wrong of 113, was 3). Frame by frame, neither is a new mistake. The labels follow the old tracker's runs: in Worcester that run had mixed two players, and in South Shields the label is now compared with the player next to the right one.

The side, kick, first touch, attacking team and questions asked came out the same as before on all 19 clips it was run on. Where the ball landed moved by up to about a metre on some, because it is taken from the player who reached it.

**Fixing the missed players.** The table above only counts players the detector saw. So every player visible in the goalmouth at the first touch was marked by eye, in the nine Arsenal clips and the four older ones, 179 in all. The real number missed was 31.

Four changes brought that down:

- Players are followed at 12 frames a second instead of about 7. Someone hidden in a crowd is often only in view for a moment.
- Once the kits are known, a fainter sighting is enough to start following someone.
- Frames close together tend to repeat the same mistake, such as a half-hidden body, so each one now counts for less.
- Established players get first pick of the sightings. Before, a second box on one player could start a new run and take the player over.

| | Before | After |
|---|---|---|
| Not followed at the first touch (of 179) | 31 | 18 |
| Attackers among them (of 72) | 13 | 7 |
| Wrong team at the first touch | 10 | 9 |
| Extra markers in the goalmouth, mostly doubles | 27 | 36 |
| Wrong team, all five moments (of 813) | 19 | 15 |
| Not followed, all five moments | 54 | 61 |

**It is not better everywhere.** There are more doubled markers, and slightly more players are lost at the earlier moments. Nearly all the gain at the first touch is on the nine Arsenal clips, which the settings were picked on (23 to 12). The four older clips only went from 8 to 6, and they were looked at too, so new clips may gain little. Attackers called free who were really marked went from 3 to 5. Players completely hidden behind others are still missed, three of them on Portsmouth, which is the worst. "Not followed" is higher here than in the table above because a sighting can now only count for one player.

Changing the detector itself (smaller tiles, keeping more overlapping boxes) was tried and mostly added false markers.

*Work in progress: the check of every clip through the whole app, and the full test run, are not finished for this version.*

Known weak spots are paint too faint to see, players packed in front of the goal, short corners, and takers hidden behind a defender, as in the South Shields clip.

**Teams.** Every tracked player in the eight clips the tracker can read was labelled by eye, 143 in all. Seven were left out because the run mixes two players or cannot be told. Of the other 136:

| | Wrong team, average shirt colour | Wrong team, whole kit over the whole run |
|---|---|---|
| Small grounds (62) | 14 | 3 |
| Premier League (74) | 2 | 1 |

Three of the last four are goalkeepers counted as outfield players. The settings were chosen on these same clips, though a wide range of them gives nearly the same result. An all-black referee can be taken for a player in black and white hoops. Players the tracker never picks up are not counted here. After a later change to how players are followed, a recheck matched 128 of the 136 and found 5 on the wrong team.

The runs in those clips have **not** been checked against true positions, only by watching them back. Expect swaps and missing players in a crowded six-yard box.

**One clip with known positions.** `samples/university-attack.mp4` is 3.8 seconds of open play with seven players marked by eye at three moments. Six of the 7 runs stay within 1.5 m at eight of the nine frame rates tried from 5 to 15 a second, and 5 at the other, which is the 12 the app uses. The seventh player is too far from the box for the app to follow. It is not a corner, so the automatic steps do not apply to it.

**Simulated corners.** `python -m pytest -s` runs 20 trials with 12% missed detections, plus tests of each step. The simulation is kinder than real football.

A clip takes 30 to 135 seconds after loading on two CPU cores with OpenVINO, and loading takes another 10 to 30.

## Training a model for the pitch lines

The line finder struggles with worn paint and low cameras. [`training/train_pitch_points.ipynb`](training/train_pitch_points.ipynb) trains a YOLO pose model to find the markings instead, and scores both in metres on the same unseen matches. It runs in Google Colab on a free GPU and needs a free Roboflow account.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Miro-vk/corner-kick-tracker/blob/main/training/train_pitch_points.ipynb)

To add your own footage, load a clip, get the yellow lines right, and press *Save frames for training* on the Markings tab. Up to twelve labelled frames go to `data/training/`, which git ignores.

No trained model is included. To use yours, put `pitch-points.onnx` in `models/` and restart. The tracker works without it.

What the first one did, trained on 185 public images:

| | Result |
|---|---|
| 41 unseen goal ends, same kind of wide shots as the training images | all within 1 m, typically 0.26 m |
| The first five clips, model alone at full size | nothing found on Man Utd, up to 17 m out on Newcastle while 98% confident |
| The four Premier League clips, frames shrunk to look like the training images | mostly 1 to 3 m out |
| The same, then slid onto the painted lines | within about 0.5 m on 28 of 32 frames; the other 4 were rejected or outvoted |

So the tracker shows the model each frame at several sizes and never trusts it alone. The goal frame now does most of this job without a model: with the model removed, the eight clips it can read give the same sides, teams and flags, and kick and first touch times within 0.1 s. Newcastle takes 100 seconds instead of about 40.

The public images are [football-field-detection](https://universe.roboflow.com/roboflow-jvuqo/football-field-detection-f07vi) by Roboflow, CC BY 4.0. Ultralytics YOLO, and by its makers' terms any model trained with it, is AGPL-3.0.

## Limits

- What happens after the first touch is only for watching back. It is not used for teams, space or routines, and it has not been checked against real clips.
- A ball in the air cannot be placed on the ground from one camera, so the delivery is put at the feet of whoever it reached.
- Positions can be half a metre out or more, so a gap of less than 2.5 m is not called free.
- A defender the tracker never saw makes an attacker look freer than they were. The space chart has not been checked against true positions.
- If the taker or the ball is out of the picture, it asks for the side and the kick.
- The camera must stay in one place and may only turn and zoom. Only the longest shot in a clip is used.
- A player's position is taken from the bottom of their box, so hidden feet cause errors.
- Lens distortion is not corrected.
- Players more than about 32 m from goal are left out of the board.

## Footage

Your clips and saved corners stay in `data/`, which git ignores. Keep them out of the repo and only use footage you have permission to use. YOLOX is Apache 2.0.
