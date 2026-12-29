# Shoot quickly and put weight on the puck

A skater has just brought the puck within reach. Can you choose a short, controlled swing that sends it hard to an open part of the net? The hardest part in games is getting into that position under pressure.

Run this drill from the repo root. Python and NumPy are enough. The data and model are in the clone. You can work offline without Puck, a server, or an account.

```sh
python -m examples.release
python -m unittest tests.test_release
```

## First experiment

The [scorer](./__init__.py) sees the present skater, stick, puck, goal and a set of possible wrist commands. It ranks all 24 options before the evaluator reads the result. Each starts with exactly the same puck and skater. The recorded outcomes come from **27,648 CTU S5 shots attempted across 1,152 synthetic setups**. Both hands, both shooting faces and several approach speeds are represented. No goalie or defender is present.

| Selection on 105 development setups | On frame | Placed | Fast on frame | Fast and placed | Median on-frame speed | Median contact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard swing in each family | 8 | 2 | 0 | 0 | 23.21 m/s | 180 ms |
| Neural selection among 24 | 49 | 16 | 15 | 11 | 28.53 m/s | 200 ms |
| Hindsight with the answer visible | 70 | 52 | 22 | 18 | 28.64 m/s | 190 ms |

Hindsight is a ceiling for this particular menu of motions. The default uses the central curve in each family. The house bot is a separate opponent. All columns count the same 105 setups, including failures. Medians cover on-frame shots. No row measures goals or winning a match.

Try changing the score in a local script. Here is a way to favor earlier contact while leaving the weights alone.

```python
import numpy as np
from examples.release import load, predict, score, value, weights

data = load()
check = data["split"][:, 1] == 1
obs, arms = data["obs"][check], data["arms"][check]
z = predict(obs, arms, weights()).mean(0)
expected_ms = 10 * (4 * z[..., 10] + 18)
quicker = value(z) - 0.006 * np.maximum(0, expected_ms - 150)
choices = quicker.argmax(axis=1)
print(score(data["outcomes"][check], choices))
```

Recompute all columns. An earlier hit can lose pace, leave the stick behind the puck or miss the far post. A higher score on these development starts needs confirmation on different starts and in games. In particular, a defender can take the puck during a long windup.

## Train a scorer

[The fitting script](train.py) uses PyTorch. It trains on 1,047 starts and keeps all proposals from each of the other 105 together for evaluation. Each of six small networks predicts ten probabilities and five continuous quantities. The labels include a fast shot **on frame**, so an uncontrolled slap toward the boards earns no credit for that prediction.

```sh
python -m examples.release.train local/one.npz --device cpu
python -m examples.release.train local/six.npz --device cuda --members 6
```

Use a fresh output filename. The second command matches the bundled training recipe. We retrained it on an RTX 4070 SUPER with PyTorch 2.11 and got identical weights on that machine. Other devices and math libraries may differ. For a quick CPU smoke test use `--steps 20`. To try your own numeric output in the example above, use `with np.load("local/one.npz", allow_pickle=False) as f: nets = dict(f)` and pass `nets` in place of `weights()`.

## Try a new swing in the actual physics host

With your own [Windows Puck and CTU sandbox](../../SANDBOX.md) staged for **B1692 S5**, run this from the same checkout.

```sh
python -m examples.release.practice --count 105 --new
```

The [local runner](practice.py) restores each synthetic pose, repeats the learned selection from the 24 stored options and tests two new selections. [Motion generation](motion.py) proposes 384 narrow and 384 wider arcs per setup. Both new selections use the same 768 candidates. The network ranks them before any of the new paths run. Only the two winners are simulated. Power favors pace and placement. Quick also favors earlier contact and fewer sharp reversals. Edit the proposals or ranker to try a different approach.

| B1692 S5 practice on the same 105 setups | On frame | Placed | Fast on frame | Fast and placed | Median on-frame speed | Median contact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Repeat the recorded selection | 49 | 16 | 15 | 11 | 28.53 m/s | 200 ms |
| Power | 75 | 20 | 40 | 14 | 32.51 m/s | 210 ms |
| Quick | 74 | 25 | 39 | 16 | 32.73 m/s | 150 ms |

The repeat matched all 105 on-frame labels here. The maximum speed difference was 0.218 m/s. When we regenerated the starting poses from scratch for an earlier spot check of 144 motions, one speed changed by 9.96 m/s despite agreement on the frame labels. Small changes in first contact matter. Save exact poses and report the spread across both shooting faces.

These are **isolated development drills**. A practice host uses fixed skating during the shot. In a match, the skater must decide when to collect, pass or shoot, then turn and recover under pressure. The scorer is research code outside the v1 entry format. Test a player with [matched opponents and sides](../../BENCHMARK.md) before claiming a game improvement. [Measure carry and shot motion](../../progress/MOTION.md) alongside control and scoring. The current gap is getting the same release from a moving pickup with a defender nearby.

## Data and timing

All files are numeric. The loaders check their digests, shapes, types and finite values. The synthetic training data contains no recordings, player identities or game assets.

| Array in `shots.npz` | Shape | Meaning |
| --- | --- | --- |
| `split` | 1152 × 2 | Family and development flag. Family 0 has 512 starts and family 1 has 640. Start index modulo 11 equal to 3 within each family marks development. |
| `obs` | 1152 × 160 | [Public sensors](../../REFERENCE.md) before the swing. The last eight fields give held movement and previous roll, pitch and yaw. |
| `arms` | 1152 × 24 × 13 × 3 | Proposed roll notch, pitch and yaw in degrees at 30 decisions per second. Arm 0 is the central curve, then 23 independent perturbations. No outcome-selected refinements are present. |
| `outcomes` | 1152 × 24 × 13 | One measurement vector per completed or missed swing. Training labels and scoring only. |
| `pose` | 1152 × 69 | Evaluator reset only. Frame 12, one skater 48, puck spin 7 and previous aim 2. |

Each proposal has 13 requests. The physics clock takes 3, 4, 3 ticks per three decisions at 100 Hz. The command is held across the ticks of its decision. Roll changes by at most one notch per decision, pitch by 14° and yaw by 27°. The skater drives forward. Some starts include sprint. The initial range from puck to goal is 9.5–27.8 m and initial speed is sampled from 3.2–8.25 m/s.

The 13 outcome columns follow the first 13 entries of [the strike table](../strikes.py). They are contact, qualifying shot, on frame, placed, high corner, speed, velocity change, strongest contact tick, projected x and y at the net, peak blade speed, peak chord speed and impulse. An impulse over 0.003 counts as contact. The shot test uses velocity up to 30 ms after the largest contact, before crossing the goal line. A qualifying shot gains at least 5 m/s in velocity vector change, travels at least 14 m/s and has at least 7 m/s toward the goal line with a valid projection. Ignore projection fields on misses without a valid shot. The no-contact tick is −1. A fast shot travels at least 32 m/s. [The projected scoring box](../../phl_brains/ctu/tracking.py) counts either wide third or the upper third as placed. A high corner requires both. Contact time starts at the decision to shoot.

The model outputs in order are probabilities of contact, shot, on frame, placed, fast on frame, fast shot, a shot to the mirrored negative side, a shot above 0.2 m, a shot at least 1.6 m high, and a shot within 3 m of center. The final five estimates encode contact tick, speed, mirrored angular error, height and peak blade speed. See [the exact target scales](train.py). Motion features use the first nine intended requests and the measured velocity at the start. Future positions, labels, resets, IDs and split flags stay out of the model.

[Share an experiment](../../CHAT.md) with the code revision, held-out count and all shot columns. Include what broke. A useful miss saves the next contributor a training run.
