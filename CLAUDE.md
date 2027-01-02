# Corner kick tracker: notes for Claude Code

Turns a clip of a corner kick into a top-down board of player runs. It finds the kick, the first touch and which attackers got free (2.5 m or more to the nearest defender). FastAPI app, plain JavaScript front end, no build step.

The README has the method for each file and every measured result. Read it first.

## The person

Miro is a second-year computer engineering student. This is a portfolio piece, and possibly something to show sports tech startups or small clubs. He will be asked to explain it in interviews, so say in plain words what a change does and why. He prefers short, plain writing that does not sound AI-generated.

## Rules

- **Never commit footage, model weights or anything in `data/`.** The repo is public and the clips belong to clubs and broadcasters. `.gitignore` covers this, but check `git status` before each commit. `samples/university-attack.mp4` is the one allowed video.
- **It should work with no input.** When it is not sure it must ask (the `unsure` list in the result), never present a guess as certain. A wrong answer shown as certain is the worst kind of bug here.
- **Report results honestly in the README**, including failures. Say which clips a method was tuned on.
- Run `python -m pytest -q` before pushing (about 5 minutes, 87 tests). Do not judge it by the last line of a pipe: use `set -o pipefail`.
- Check a change on real clips as well. The simulated corners are kinder than real football.
- No force pushes.

## Running it

```bash
source .venv/bin/activate
python app.py              # http://127.0.0.1:8000
python -m pytest -q
```

`models/yolox_s.onnx` is required (`python -m cornertracker.detect` downloads it). `models/pitch-points.onnx` is optional and is Miro's own trained model. Neither is in git.

The real clips, their hand labels and `check_clips.py` are kept outside the repo, in a folder called `corner-kick-checks`. Ask Miro where it is. From this folder:

```bash
python <checks>/check_clips.py <clips>                  # every clip
python <checks>/check_clips.py <clips> --only Grimsby   # one
```

## How a clip goes through

`app.py: run_auto` is the main path.

1. `clip.prepare` crops black bars and keeps true frame times.
2. `auto.shots` follows the camera and splits at cuts. Only the longest shot is used.
3. `auto.map_shot` maps several frames with `autopitch.find` and keeps the answer they agree on. Guesses come from the goal frame (`goal.py`), the trained model (`pitchmodel.py`) if present, and the painted lines. All are scored against the paint. The slow line search only runs if the first two do not settle it.
4. `ball.find` gets the side, kick, flight and first touch.
5. `run_track` follows players from kick to first touch, reusing the camera movement from step 2. It then follows the same players for up to 1.5 more seconds (`after`, longer if the user says so), for the replay only. That part must never change the runs, teams or ends from kick to first touch, because those are what `check_clips.py` measures.
   It follows them twice (`track.again`): the first pass learns both kits, the second uses them so crossing players do not swap markers.
6. `teams.Kits` sorts teams from each player's whole run. `auto.attacking` decides who is taking the corner from the taker's kit.

Pitch coordinates are metres: x is the distance from the goal line into the pitch, y runs along the goal line, and negative y is the attackers' left. Side "L" is the attackers' left. Team "A" is the brighter shirt.

## Where it stands

12 real clips: 10 get a pitch, 2 do not (Southport v Bedford, where the paint is too faint, and Hitchin v Bury). In the first fair test, on 3 clips it had never seen, 0 of 3 worked unaided. Two of those work since the bugs were fixed. All 12 have now been used for tuning, so none can be used as a fair test again.

Second fair test (2 January 2027, code at `8de9868`): 9 new Arsenal corners, all clear TV pictures. Pitch, side, kick (within 0.1 s) and attacking team right on all 9. First touch 0.2 s late on Wolves without asking. About 9 of 120 players on the wrong team, mostly swaps in the goalmouth. The nine were then used to fix the swaps, so they are no longer unseen. Sightings on the wrong team went from 36 to 19 of 599, and from 11 to 4 of 123 at the first touch.

`labels.json` follows the old tracker's runs, and at least one of them mixes two players (Worcester), so one more "wrong" there can be the label. Look at the frames before believing it.

Last full check with `check_clips.py` (31 December 2026): 5 of 128 matched players on the wrong team, side right on all 10 readable clips, kick within 0.12 s on 8 of the 9 where it could be checked (Grimsby was 0.2 s early, and asked).

## Known problems

- Crowded goalmouths: players are missed (18 of 179 at the first touch over 13 clips, by eye), doubled or given the wrong team. On Carlisle several blue players in the goalmouth are put on the white team, and the referee is taken for a player.
- Goalkeepers are sometimes counted as outfield players.
- When the taker cannot be seen, the attacking team is a guess from who stands nearer goal. It is wrong on South Shields and Southport v Merthyr, and asks on both.
- An all-black referee can pass for a player in black and white hoops.
- Veo footage (Hitchin): wide, low, soft picture with almost no visible paint. Small clubs often use these cameras, so this matters.
- The end of play (a goal, a clearance) is not detected. It follows for 1.5 seconds after the first touch (`AFTER`, picked by eye from nine of the real clips), or to the end of the shot, until someone presses *Play is over here*. Too short for a scramble (Grimsby, about 3.5 s).
- Space is measured to the defenders the tracker saw. `nearest` in `static/app.js` allows for one who was lost from view (4 m/s since last seen), but not for one who was never found.
- Short corners are not handled at all.
- Kicks can be missed or about 0.2 s early (Grimsby).
- Speed: about 30 to 135 seconds a clip on two CPU cores.
- Grouping corners into routines (`routines.py`) does not work on real corners yet: of nine from Arsenal it paired two and left seven alone.

## Next steps, in order

1. Read Veo footage. Miro is to collect two or three more normal corners filmed this way.
2. Doubled markers in the goalmouth (36 over 13 clips at the first touch), and pale green shirts taken for grass (Wolves).
3. Make the routines page useful on the nine Arsenal corners, then try it on another team.
4. Run a fair test on small-ground clips: freeze the code, run new clips once, and write down the result before fixing anything.

## Tried already

- **The trained model on its own.** It scored 100% on images like its training set, then found nothing on one real clip and was about 16 m out on another while 98% confident. It is only used as a hint.
- **Playing the clip with a `<video>`.** In Miro's browser the picture stood still while its clock ran on, so the dots moved without the players. The page now plays the stored frames and uses the time of the one on screen.
- **Finding the end of play from the ball.** Running the ball detector around the goal after the first touch: on Newcastle it never found the match ball, elsewhere it found spare balls beside the pitch, or the ball in the net more than a second late.
- **Finding more players by changing the detector.** Smaller tiles, or keeping boxes that overlap more, mostly added false and doubled markers.
- **Following at 12 frames a second with nothing else changed.** It found more players on the Arsenal clips but lost more on the bundled one: the tracker took near-identical frames as fresh evidence. `SHARED` in `track.py` corrects for that, and established players now choose sightings first (`NEW`).
- **Refusing a new run for a box mostly inside another.** It stops doubles but hides real players in a crowd.
- **Reading the corner taker with the second pass's kits.** They are learned from cleaner runs, so they fit a small, blurred taker worse: Bayern and Villa got the wrong attacking team. `runs` keeps the first pass's kits for this.
- **Average shirt colour for teams.** Stripes average to a grey nobody wears.
- **Learning the teams from the first few frames.** Too few players are clear of each other. That quick version is still used inside the tracker, to keep crossing players apart.
- **Following the camera a second time while tracking players.** It fails in fast zooms, and the movement is already known.

## Licences

YOLOX is Apache 2.0. Ultralytics YOLO, and by its makers' terms any model trained with it, is AGPL-3.0, which matters if this is ever sold as a closed product. RF-DETR (Apache 2.0) is an alternative to train instead. The public training images are CC BY 4.0.
