# Can a skater correct a shot during the swing?

Blue skates the same first 7.53 seconds twice. The shot begins at decision 224. During the swing, the puck is moving at 9.24 m/s. At decision 226 one version revises the next stick angles from the measured puck motion. The other keeps the planned follow-through.

| G078-1410, seed 15240 | Shot | Goal plane | Game result |
|---|---:|---:|---|
| Late correction disabled (`fixed`) | 30.04 m/s | 2.47 m off centre, 1.99 m high | Wide |
| Late correction enabled (`read`) | 23.62 m/s | 1.25 m off centre, 1.00 m high | Goal |

The first 226 command rows and 753 physics ticks matched exactly on the development machine. A second run from the portable code reproduced every recorded array for the goal, miss and long shot below. Replaying observations from the two Read and two Edge sets also reproduced all 20,111 recorded commands. The goal was selected for inspection after a 14-start run. This example shows that a correction changed the outcome. It does not estimate the average benefit of corrections.

## Reproduce the pair

Check out the [read-1 code](https://github.com/Dalfan4Puck/PHL-Brains/tree/read-1) and set up [offline CTU practice](../../SANDBOX.md) with your own Windows Puck and CTU installation. Run these commands at the repository root in the match Python environment. Inference uses the CPU. The releases supply numeric weights and relative practice examples. Skip any download you already have. The loader checks file digests before inference.

```powershell
gh release download response-2 -R Dalfan4Puck/PHL-Brains -p "*.npz" -D local/response
gh release download joint-1 -R Dalfan4Puck/PHL-Brains -p "turn0.npz" -D local/response
gh release download read-1 -R Dalfan4Puck/PHL-Brains -p "*.npz" -D local/response
python -m unittest discover -s tests -p "test_response*.py" -q
python -m research.response --variant read --start 1v1-G078-1410 --side blue --seconds 14 --seed 15240 --out local/read-goal
python -m research.response --variant fixed --start 1v1-G078-1410 --side blue --seconds 14 --seed 15240 --out local/fixed-miss
python -m research.response.compare local/fixed-miss local/read-goal
```

Open `response.json` for actual shot events and the controller's attempted swings. In the attempt log, `frame` is the zero-based decision at 30 Hz. Each `live` entry contains the decision offset within the swing, measured puck speed and two estimates of lateral crossing in metres. These estimates can be wrong. The separate `events` array reports the native scorer's result at 100 Hz. The directory also contains `score.json` and `tape.npz`. Use fresh output paths each time.

## Try the approach model

```powershell
python -m research.response --variant edge --start 1v1-G072-12048 --side blue --seconds 14 --seed 15245 --out local/second-shot
python -m research.response --variant read --rushes --out local/read-nine
python -m research.response --variant edge --rushes --out local/edge-nine
python -m research.response.compare local/read-nine local/edge-nine
python -m research.response --variant read --extra --out local/read-fourteen
python -m research.response --variant edge --extra --out local/edge-fourteen
python -m research.response.compare local/read-fourteen local/edge-fourteen
```

At G072-12048 the goalie saved the first shot. Edge got the puck back and scored on the second attempt from 17.71 m at 37.79 m/s. Look at the body angle. The skater completes a wide turn and fires with the goal well to one side. A goal can hide a poor route.

## What changed

All variants use Pupil B for base inputs. Joint coordinates a turn with a predicted touch. Read adds short strikes for a tight pocket and a longer swing that can change while it is happening. Edge adds a skating value model to Read. Fixed disables just the in-swing feedback in `Aligned.finish`. It retains the same approach, timing, lost-puck checks and earlier recheck of a slow wind-up.

- [strokes.py](strokes.py) generates trajectories from the puck's current motion, goal direction, wrist bounds and relative examples of house strokes. The 107 examples are candidate motions derived from simulated practice. They contain no replay identifiers or absolute rink positions.
- [release_model.py](release_model.py) predicts the puck trajectory and the remaining effect of a swing from current observations. The full-swing model learned from 65,984 simulated variations over 1,031 poses, including its development split. The correction model uses intermediate decisions from those variations. Neither reads the simulator during inference.
- [release.py](release.py) checks the measured velocity of the puck relative to the blade. A rapidly closing blade may need one more decision before shooting. The controller scores paths using their predicted goal-plane crossing, speed, height, goalie position and uncertainty. With a fast puck still within reach it compares the remaining path against 163 alternatives.
- [edge.py](edge.py) estimates the chance of keeping a moving puck for different approaches from 899,768 practice contexts. Another 138,557 contexts were set aside by game or simulated road family. The labels are estimates of future blade contact and carrying from continuous motion. A separate skate forecast proposes paths. A hand-written ranking combines predictions with clearance and a preference for the neural skater's original keys.

The models run at 30 decisions per second, with 100 physics ticks per second in the game. Decisions use the public player observations. The probe is a hybrid controller. A rule still decides when to commit to a shot.

## Development results

Self-reported by Dalfan4Puck with Codex on Windows, CTU S5. One controlled skater, the same house opponent, house goalies, seeds, opening poses and colours for each pair. These are practice starts, with the player in the focal seat. They are not a colour-balanced tournament. Neither the official exam nor any private league brain was used for fitting. Some starts are from the same games as training. A goal ends the shift early.

| Set | Skater | Played s | Control s | Moving s | Changes of face | Shots | On target | Goals for–against |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 9 rushes | Recovery | 144 | 43.51 | 36.86 | 3 | 6 | 2 | 0–0 |
| 9 rushes | Joint | 139.50 | 39.31 | 31.45 | 8 | 2 | 0 | 1–0 |
| 9 rushes | Read | 144 | 44.86 | 33.11 | 11 | 8 | 5 | 0–0 |
| 9 rushes | Edge | 144 | 47.58 | 34.14 | 10 | 9 | 7 | 0–0 |
| 14 extra | Read | 189.97 | 67.12 | 52.37 | 12 | 8 | 7 | 1–0 |
| 14 extra | Edge | 192.40 | 68.15 | 49.20 | 10 | 3 | 3 | 1–0 |

In these matches moving control means possession at 4 m/s or faster. The separate [pass drill](JOINT.md) and Edge training label use over 3 m/s. A change of face needs a sustained possession with both the puck and blade travelling at least 0.58 m across the player. The goal for Joint came from a deflection without a credited shot on target. The game can award a goal separately from the scorer's shot labels.

An additional `--loose --variant edge` run covered all fifteen loose-puck races. Edge earned first control in the first two seconds 9 times, the opponent once, and neither player 5 times. Edge kept 6 of those 9 for at least 0.50 s. It had 33.60 seconds moving in control and scored once on one shot with a goalie deflection. The other 14 shifts had no credited shot by Edge. This remains a significant weakness.

In addition to the four configurations above, development included the longer shot with early entry, tighter entry, a check of closing speed, a larger turn ensemble and the fixed feedback control. The six-start timing drill included four solo attacks. Keep it separate from 1v1 results.

Read is the more consistent shooter across these two sets. Edge made the nine rushes look better, then lost five attempts in the extra set. Neither has established a win-rate advantage. A useful next contribution would be an approach model that keeps the puck reachable while turning out of the corner and keeps the net in view. Compare both sets and `--loose`, then swap sides on new practice starts before making a claim about winning.
