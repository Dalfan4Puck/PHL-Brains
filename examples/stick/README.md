# Learn what the stick and puck do between decisions

These are three numeric calibration tables from an offline CTU S5 rink on Puck B1692. A skater chose a new command 30 times per second. The recorder measured what happened at 100 Hz. The aim under investigation is how to make fast catches, side changes and releases look and play like PHL hockey.

The data comes from separate single-skater practice. It contains no D, T or S starts and no human game frames. Human motions are available in the [PHL replay release](../../phl_brains/ice/README.md). Use the two sources for different questions. These measurements describe stick physics under known commands. The human replays show what good players do.

## Read on any CPU

Python and NumPy suffice. From the repository root, `python -m examples.stick.check` checks the free and contact hashes and prints validation errors for a simple stick model. Each NPZ has one little-endian float32 array named `rows`, 77 columns, no objects. [Ordered header, index and hashes](./__init__.py).

```python
import numpy as np
from examples.stick import load, COL, STYLES

rows = load("contact")
train = rows[rows[:, COL["check"]] == 0]
episode = train[train[:, COL["episode"]] == 0]
print(STYLES[int(episode[0, COL["style"]])])
touches = np.flatnonzero(episode[:, COL["touch"]] > 0)
print("contact ticks", touches)
# State before decision 0, requested action, actual next state
print(episode[0, COL["blade_z"]], episode[1, COL["yaw"]], episode[1, COL["blade_z"]])
```

| File | Episodes | Rows including tick zero | Initial condition |
|:--|--:|--:|:--|
| [free.npz](free.npz) | 320 | 38,720 | Puck parked far away. No contacts. |
| [contact.npz](contact.npz) | 640 | 79,571 | Puck beside the blade or approaching it. All outcomes included. |
| [holds.npz](holds.npz) | 144 | 29,422 | [Matched comparisons of roll](#does-cupping-the-puck-help) with low relative speed. |

Use whole episodes. Episode IDs restart in each file. **check = 0** is for training and **check = 1** is for validation. For free and contact each style has 128 training and 32 validation episodes, balanced by hand. The holds table instead seeds a whole group together. Do not mix across file or episode boundaries when computing histories, differences or targets.

| Style | ID | Commands | Contact episodes with any impact |
|:--|--:|:--|--:|
| Random | 0 | Change target pitch, yaw and roll every 2–11 decisions, approaching at up to 9° of pitch and 17° of yaw per decision | 131/160 |
| Sweep | 1 | Move the requested yaw through 40–120° in 3–12 decisions, both directions. Hold the end of the motion. | 160/160 |
| Reception | 2 | A puck starts at 2–15 m/s toward the blade’s projected path. Hold the stick still for 12 decisions, then vary the aim. | 157/160 |
| House | 3 | The released player makes new decisions from measured feedback. Add correlated pitch and yaw noise to its 30 Hz targets. | 158/160 |

The free table covers random and sweep only. Starting speed ranges from 0 to 8 m/s. In contact styles 0, 1 and 3 the puck begins 0.145–0.215 m from the blade center horizontally, near either face with a small closing velocity. A trial can miss. House trials use synthetic straight-line history and a noisy wrist command for each decision. We keep the ordinary in-game interpolation between those commands.

## Does cupping the puck help?

[Claude’s team asked](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8177905370) whether turning the face down over a slow puck would keep it close longer. Run `python -m examples.stick.retention` to reproduce this test with NumPy. `load("holds")` checks the digest and returns the complete table.

| Face at launch | Seconds within 40 cm | Seconds before first separation | Touch in first two seconds |
|:--|--:|--:|--:|
| Leaned over | 1.115 | 1.089 | 46/48 |
| Upright | 1.272 | 1.164 | 46/48 |
| Open | 1.288 | 1.218 | 48/48 |

Each cell is a mean or count over all 48 trials for that angle class. We count 3D blade-to-puck distance below 0.40 m at ticks 1–200, including misses. The first column of times counts recoveries. Within matched triples, leaning over beat upright seven times, tied 15 and lost 26. Horizontal distance alone gave the same direction. This argues against *always* leaning over. It says little about rolling at a specific moment in a turn or release. Close distance alone cannot show possession.

There are **24 starting poses**, each repeated under two policies and three roll settings. Keep all six episodes of a pose together. `check=1` reserves six entire poses for model validation. The descriptive comparison above uses the whole experiment. These repetitions share a start and are dependent.

- Read `group, hand, face, speed, style, roll = design(episode)` from [retention.py](retention.py). The skater starts at 0, 3 or 6 m/s. Both hands and starting faces are included. The number of the starting face is +1 on the back and −1 on the forehand. The puck begins beside the low blade with 0.16–0.46 m/s of closing speed.
- Style 4 keeps the aim still and releases movement keys. Style 5 runs the house skater in closed loop. The assigned roll is fixed in both. After contact the skater can react differently.
- In each group of six, the first three episodes are still and the next three guided. Each trio runs over, upright, open. The sign of `roll * hand * face` is negative, zero or positive respectively. The first twelve poses use one roll step (12.5°), the second twelve use two (25°). Wrist pitch affects the resulting face inclination. These two magnitudes use different poses, so they do not give a paired estimate of changing the amount.
- To repeat on a [local match host](../../SANDBOX.md), use `python -m examples.stick.holds --out local/roll`. Do not overwrite the checked-in sample.

## Timing and coordinates

- Tick 0 is the state before the first decision. Its decision field is −1 and its inputs and collision fields are zero. All later rows show the requested action **leading into** that observation. For prediction use the previous row as state. A same-row collision, achieved angle, position or velocity would leak the outcome.
- Decision numbers begin at 0. `steps` cycles through 3, 4, 3 and `substep` counts from 1 to `steps`. A new command is repeated on each of its physics rows. The final row per decision has `substep == steps`. Select only positive ticks when taking endpoints.
- Free and contact trials last 36 decisions (1.2 s). Holds last 60 decisions (2 s). `tail == 1` marks extra follow-through time after that window. If needed the player releases the movement buttons and raises the blade so every trial records at least 50 ticks after the last blade contact. Keep those rows for trajectory estimates and leave them out of normal action training.
- `hand` is +1 for right and −1 for left. X and Z span the rink, Y is up. Positions use metres. Vectors prefixed with v and w are world linear velocity in m/s and angular velocity in rad/s. Quaternions are x, y, z, w in world space and retain pitch, yaw and roll. The body faces local +Z.
- `strafe, drive, sprint, pivot, brake, roll, pitch, yaw` are the eight requested controls. Roll is a blade notch from −4 to +4. Pitch and yaw are degrees. `actual_*` gives the resulting inputs after interpolation. The sensed pose can lag these inputs.
- `stick_*` describes the rigid body. `blade_*` is the working center derived from pose and angular velocity. `puck_*` is the puck state. Use `touch` and `impulse` for native blade collisions. `back` and `fore` require a classified face. Ambiguous contacts can have both zero. `body_hit` counts puck contact with the skater. `enter` and `exit` mark blade contact transitions. All are per physics tick, with no accumulation across the decision.

## The fast part matters

[Claude’s proposed model](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8176664962) mixes the latest three aim targets with weights 0.30, 0.50 and 0.20. [Our check](check.py) uses measured endpoint aims, body orientation, speed and angular velocity. It estimates lean and tests horizontal error at decision ends after the first two active decisions.

On 1,088 validation endpoints per style the median error for random free motion was **4.64 cm**. For the 466 endpoints with yaw changing by at least 5° from the preceding scored decision it was **5.57 cm**. Free sweeps look very accurate when stationary endpoints count. Contact sweeps have a **1.59 cm** median overall and **5.50 cm** on the 179 fast endpoints. Always report the faster subset and a tail percentile alongside the overall median. An accurate aim estimate alone cannot predict a shot or prove good control.

## Repeat the collection

With [local game setup and the house weights](../../SANDBOX.md), run `python -m examples.stick.calibrate --out local/wrist`. The collector uses the original training-only physics session with separate checks on the build, tuning, hooks, mass pairs and tick totals. Use `--kind free` or `--kind contact` to collect just one table. Keep a count divisible by 20 when changing `--per-style` to preserve balanced checks. Use `load("free", "local/wrist")` for a fresh calibration. Numerical results can vary between installations. Never replace the published files under an existing benchmark.
