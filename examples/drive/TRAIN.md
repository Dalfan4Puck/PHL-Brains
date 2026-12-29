# Train Drive or change the shot choice

> The practice table uses an early estimate taken 30 ms after peak contact. The stick can still turn the puck wide. Use the [goal-trigger check](../../research/flight/README.md) for full-flight results. Match events are unchanged.

**The hockey question** is whether a skater can put more quick, hard shots on net without giving the puck away to get there. The first test takes a few seconds with Python and NumPy. It starts when the player is ready to shoot.

## Change one decision

```sh
python -m pip install numpy
python -m examples.drive.trial
```

Edit `select` in [trial.py](trial.py). Each row has 22 swings from the same moving position. Return a score per swing. The evaluation looks up the CTU result of the selected swing. It uses 487 positions from G085–089 in [the moving shot set](../release/README.md).

| 487 opportunities | On target | Placed | Hard | Hard and placed | Quick and hard |
|---|---:|---:|---:|---:|---:|
| Expected from a uniform draw | 78.4 | 29.0 | 38.7 | 15.2 | 24.0 |
| Drive score | 202 | 68 | 146 | 49 | 123 |
| At least one option succeeds | 320 | 243 | 224 | 165 | 183 |

The last line describes each column separately. One swing may satisfy only some of the criteria. Hard means at least 32 m/s on target. Quick means a measured impulse in ticks 1–18. Placed means high or toward a side. These tests use an empty net and projected flight. Keep all positions and report gains and losses by game. Do not use array order, game, future information or outcomes to choose.

A better score in this table is a reason to try a change. During play [choose.py](choose.py) proposes 1,280 motions and screens 16 finalists. Transfer the scoring change there to test the full shooter. The fixed 22 choices do not test changes to the approach, swing candidates, goalie response or what happens next. A new motion needs new physics.

## Get the training examples

```sh
python -m examples.drive.train draw local/drive-training --fetch
python -m examples.drive.train strike local/drive-training --fetch
```

These commands verify the [downloaded files](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-drive-v1) against pinned hashes and check the shipped networks with NumPy. An existing file with different bytes stops the download. The diagnostic numbers use training examples. For comparisons use other games. Both tables use G059–084 and G090–104 only.

**Draw** uses 244,532 overlapping examples from human carries in 41 PHL replays. The recorded motions let us estimate the wrist. They do not record the mouse directly. The samples favor successful carries. See [the earlier wrist exercise](../craft/TRAIN.md) for the shared inputs.

| Array | Meaning |
|---|---|
| `x` | 67 current features per sample, from [hands.inputs](../craft/hands.py) |
| `intent` | Five bins for the puck's lateral endpoint, each split by the side of the blade, giving ten strokes |
| `roll` | Decrease, hold or increase the hand-relative roll |
| `y` | 18 motion and control targets, then three sets of six setup targets |
| `game` | Training group for the split |

Setup targets at about 133, 267 and 400 ms describe puck angle and reach relative to the shoulder, the angle between puck and blade, and three fractions for control and blade position to either side. They teach [the wrist](load.py) to move the puck into a shooting position. Only training sees the future. Inside and None choose their own current skating requests in a game.

**Strike** contains 6,770 groups of 16 choices. Use `train.raw(folder, "strike")` for the original measured data and `train.grouped(d)` to build 388 inputs and 32 targets per choice. The table includes 98,785 distinct command sequences counted within groups. The same pose may occur in multiple groups. The 108,320 entries include repeats.

| Array | Meaning |
|---|---|
| `obs` | Current [160 sensors](../../REFERENCE.md) |
| `arms` | 16 alternative sequences, each with 13 requests for roll, pitch and yaw |
| `spin` | Estimated body rotation from the previous heading |
| `results` | Contact, shot, on target, placed, corner, speed, magnitude of velocity change, impulse tick, projected lateral position, height and peak blade speed |
| `source` | Initial moving swings (0), two wrist variations (1 and 2), later release positions (3) |
| `game` | Training group for the split |

A few nearly parallel trajectories extrapolate far outside the net. Use the target flags and the clipped targets in [train.py](train.py). The selector learns relative differences within a pose along with the outcomes themselves. It combines that forecast with the earlier [Pulse](../pulse/README.md) model.

## Refit with CUDA

Use a CUDA build of PyTorch. The reference used Python 3.13.14, NumPy 2.3.5, PyTorch 2.11.0+cu130 and one RTX 4070 SUPER. Outputs go to new files. Choose unused names on a second run.

```sh
python -m examples.drive.train strike local/drive-training --fit local/refit/strike.npz
python -m examples.drive.train draw local/drive-training --fit local/refit/draw.npz
python -m examples.drive.trial --strike local/refit/strike.npz
```

Strike fits six members for 3,560 steps each. Draw fits five for 5,450 steps each. On the reference machine both training runs reproduced all 110 published arrays exactly. The script prints the largest difference per member. Hardware and math libraries can change floating point results. The trial accepts the same architecture with new numeric weights.

## Try the complete player

The [local CTU sandbox](../../SANDBOX.md) uses your own Puck and CTU installs. This command runs the 317 moving approaches, recomputing the puck and blade motion after each decision. Compare against [the published results](README.md). The skates follow recorded inputs in this drill. Run identical players twice before interpreting a small difference. Identical weights produced 152 to 154 targets in repeated native runs. In a traced pair, the first difference from the recording appeared in a puck sensor at play 113, decision 10. The wrist requests first differed nine decisions later. The 7,930 requests on the recorded observations still matched. See [the repeat study](../../research/one_repeat/README.md).

```sh
python -m examples.drive.trial --draw local/refit/draw.npz --strike local/refit/strike.npz --play local/refit/approaches
```

For live decisions in your own experiments, replace weights in memory on a fresh skater.

```python
from pathlib import Path
from examples.drive import ROOT, trial
from examples.drive.player import Drive
from phl_brains.ctu import cli

bot = Drive(cli.entry(ROOT / "inside.brain.json"))
trial.replace(bot, draw=Path("local/refit/draw.npz"), strike=Path("local/refit/strike.npz"))
```

Follow with paired 1v1 games against Gather. Report possession, shots, shift counts, misses and unnatural motions alongside goals. Avoid fitting to the published development answers. Link your code and the comparison in [the coordination thread](https://github.com/Dalfan4Puck/PHL-Brains/issues/1).
