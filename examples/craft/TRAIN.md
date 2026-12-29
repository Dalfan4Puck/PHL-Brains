# Fit the wrists on your GPU

The weights and [turns](../../research/turns/README.md) already work with NumPy. To change the learning objective, download one [training table](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-wrists-v1) at a time. No Puck installation, account or private server is needed. Run from the repository root.

## First check the published fit

```sh
python -m examples.craft.train reach local/wrists --fetch
python -m examples.craft.train contact local/wrists --fetch
```

The optional download checks length and SHA-256 before saving a new file. The loader verifies the hash, field names, dimensions, numeric types and finite values again. If you downloaded the two files yourself, put them under `local/wrists` and omit `--fetch`.

| Model | File | Updates on G059–084 | Checks on G085–089 | What to expect |
|---|---|---:|---:|---|
| Reach | [human.npz](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/ctu-wrists-v1/human.npz) · 49 MB | 148,833 decisions | 31,045 | Mean absolute error 1.048° pitch, 1.310° yaw for the most probable intent |
| Touch correction | [contact.npz](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/ctu-wrists-v1/contact.npz) · 279 MB | 590,127 decisions | 113,500 | Contact Brier score 0.03068. Predicting the check-set frequency for every example gives 0.23618 |

All games here belong to the [public replay training split](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/replays-2026-12-v1). The check rows cover different games from the fit rows. Windows overlap within a game. These figures measure imitation of an estimated request and calibration of a next-interval contact prediction. **A lower error does not guarantee more goals.** Keep the G085–089 rows out of gradient updates and do not use the official match test for tuning.

## Refit

Use Python with NumPy and a CUDA-enabled PyTorch installation. The reference machine used Python 3.13.14, NumPy 2.3.5, PyTorch 2.11.0+cu130 and an RTX 4070 SUPER. The training command limits its PyTorch allocator to a quarter of device memory. Both outputs reproduced the checked-in files byte for byte here. Expect some variation with other hardware or numerical libraries.

```sh
python -m examples.craft.train reach local/wrists --fit local/wrists/my-reach.npz
python -m examples.craft.train contact local/wrists --fit local/wrists/my-contact.npz
```

Use fresh filenames. [train.py](train.py) reports the largest difference from each released member and evaluates the newly trained ensemble. The reference run uses 4,230 steps for each of four Reach models and 5,230 steps for each of five contact models. Inputs to the player are computed from the current reading and its own recent state. Outcomes belong only to training and evaluation.

## What is in the rows

**Human carry.** Rows come from 15-sample windows at 30 Hz on successful carries. The puck needed to stay close for at least 60% of the window, including at least half of the last four samples. We excluded falls, speeds averaging below 1.7 m/s and uncertain inferred wrist poses. The replays contain physical movement. Pitch and yaw targets are estimates from an inverse model. The replays do not record the mouse.

- `x` contains the 67 features returned by [hands.inputs](hands.py). `angle` is the signed net angle in radians. `roll` is the next change in hand-relative roll, indexed from decrease (0) to increase (2).
- `intent` combines five lateral destinations and two blade sides. The destinations use the mean lateral puck position over the last four samples with boundaries at −1.05, −0.32, 0.32 and 0.94 m. Blade side is an estimate from the blade and puck angles. The actor predicts the intent before seeing the motion.
- The first six values of `y` describe pitch and yaw offsets from current geometry at one, three and six decisions, scaled by (5.5, 7.5), (9, 13) and (13, 19) degrees. Then come roll changes at three and seven decisions and roll at four, lateral puck motion at five, nine and twelve, position at thirteen, blade motion at six and ten, puck span, a capped activity count and blade span. Values are clipped to ±3.3.

**CTU contact.** Each row is one decision from simulated carries with several choices of skating path. The model sees the proposed movement before the result. [contact.inputs](contact.py) builds 105 values from the current observation, previous heading, last arm and proposed keys and arm. `decision` indexes the decision in that carry. Extra weight goes to early decisions.

- `y[0:8]` records any touch, backhand touch, forehand touch, any control, close at interval end, tight control, a large change of puck velocity and the share of physics ticks controlled. Tight means gap under 0.44 m, slip under 5.5 m/s and puck below 0.22 m. A large change means over 4 m/s horizontally.
- `y[8:]` covers gap, slip divided by four, blade displacement scaled by (4, 4, 12), puck displacement scaled by (5, 5, 14), two changes of puck velocity in the original frame and their norm scaled by 0.44, vertical puck speed divided by two, lateral and forward puck-to-blade displacement doubled, and final blade height times six. Regression labels are clipped to ±3.6.

## Try a different fit in the rink

Use this with your own files. Keep the shipped models unchanged so others can reproduce the comparison. Pass `make` to [practice.play](practice.py) on a licensed installation with CTU.

```python
import numpy as np
from pathlib import Path
from examples.pulse import members
from examples.craft.wrist import Wrist
from examples.craft import pairs, practice

def read(name):
    with np.load(Path("local/wrists") / name, allow_pickle=False) as f:
        return members(dict(f))

def make(name):
    hands = Wrist(name)
    if name == "touch":
        hands.writer.actor.nets = read("my-reach.npz")
        hands.writer.nets = read("my-contact.npz")
    return hands

d = pairs.data()
out = practice.play(d, Path("local/new-turns"), offset=0, count=4, make=make)
pairs.report(out)
```

Change one model at a time. If you change both, include runs with each change on its own. Compare the two net sides, contact, sharp reversals and what happens to the puck after the turn. Publish the code, commands, seed and one play you lost along with the one you gained.
