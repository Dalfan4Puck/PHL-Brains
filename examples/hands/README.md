# Teach the bot to move the puck across and catch it

**[Watch the solo drill](https://dalfan4puck.github.io/PHL-Brains/motion/?run=tempoDrill&clip=across&view=hands) · [Watch the same hands in a 1v1](https://dalfan4puck.github.io/PHL-Brains/motion/?run=tempo22&clip=across&view=hands) · [Get Tempo](../tempo.brain.json)**

Watch the orange puck when the blade rises. The player needs to push the puck sideways, clear it, land on the far side and cushion the return. A hollow turquoise circle marks a blade above 18 cm. The motion viewer puts the real PHL carry and the CTU recording on the same scale.

## Try it without Puck

Run from the repository root. The data and recordings are already in your checkout.

```sh
python -m pip install numpy==2.3.5
python -m examples.hands.data
python -m examples.hands.film examples/hands/tempo.npz --html tempo.html
python -m unittest tests.test_hands -q
```

Open `tempo.html` offline. [The training table](transfers.npz) contains **4,264 transfers from 62 games**. [The recorded drill](tempo.npz) contains 128 measured attempts with the shipped brain. Editing a brain cannot change a recording.

### Train on a CPU or GPU

With PyTorch 2.11 and NumPy installed, run the following. The default selects CUDA if available. On a CPU-only machine you can install the same packages as in [the skating example](../retrieval/README.md).

```sh
python -m examples.hands.train --out local/tempo.brain.json
```

Use `--device cpu` or `--device cuda` to choose. For a quick check add `--steps 40` and use a new output file. The normal run fits 4,000 updates, checks every 400 and writes the best checkpoint as a portable skater. No external model file is needed in a game.

With seed 1851 on an RTX 4070 SUPER the trainer reproduced [the released player](../tempo.brain.json) byte for byte. Its canonical ID is `6605b3a1af4c1b63cb3fb41450e906f469fbe9668812ffa836900571d2921609`. On this machine a CPU retrain had a different ID. Use the shipped player for matched comparisons. Compare behavior when changing hardware, libraries or training settings.

## What the drill measures

At launch a single skater is already moving at 5.7–7.8 m/s. The puck rests near either face with small relative velocity. The skater drives straight for 1.5 seconds, with no other player present. Skating inputs are fixed and the base wrist holds its last aim. The entry controls roll, pitch and yaw at 30 Hz. The game computes the contacts at 100 Hz. All players get the same 128 starts, balanced by hand and side, seed 9507.

| Wrist in this exercise | Mean control out of 1.5 s | Contact on both faces | Across | Across and back |
|:--|--:|--:|--:|--:|
| Gather, holding the base aim | 0.89 s | 0 | 0 | 0 |
| Tempo, CUDA training | 1.42 s | 128 | 127 | 119 |
| Tempo, CPU retrain | 1.36 s | 128 | 126 | 107 |

Gather normally uses the house controller while carrying in a match. This comparison isolates what the entry itself adds with a neutral wrist. Control uses [the 100 Hz physical contact rule](../../phl_brains/ctu/score.py). A crossing needs the puck and blade together more than 25 cm to one side and later to the other, each measured under control. Brief gaps between these moments are possible. Dual face contact separately requires a back and a fore contact under control.

The viewer uses the same **30 Hz replay rule** as human footage. It measures complete one-second windows. The drill contributed 123 such windows, with two crossings in 69 of them. Those numbers have a different duration and denominator from the table. In the first six 1v1 development starts, both colors, Tempo kept 93 of 131 handling attempts and had 19.53% possession versus Gather's 17.08%. **No goals and no on-target shots from three attempts** under the 100 Hz engine count. One clip projects inside the frame under the 30 Hz replay estimate. The two measurements can disagree. This is a wrist experiment. Choosing a good time to shoot remains open.

### Repeat with local CTU S5

Use [the official setup](../../SANDBOX.md) for your own B1692 game and CTU install. Use a new output folder.

```sh
python -m examples.hands.drill examples/gather.brain.json examples/tempo.brain.json --out local/grip
python -m examples.hands.film local/grip/01.npz --html local/grip/check.html
python -m progress.practice --play examples/tempo.brain.json --against examples/gather.brain.json --formats 1v1-g --build B1692 --out local/tempo-game
```

The drill uses a local training process. The match command runs fresh game shifts. Try other seeds, turns and defenders. An improvement should survive them. [Post a prediction and entry](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) if you need a native run.

## What to change

1. [Data](data.py) finds stable changes of face in controlled [PHL training games](../../phl_brains/ice/README.md). Each example spans 21 frames around the crossing. `clips` stores training game number and direction. `motion` stores 18 columns named in `COLUMNS`. Coordinates are relative to the skater with lateral components mirrored by stick hand. Turn is in radians/s, distances in metres, velocities in m/s and roll in wheel steps. To verify extraction, use `python -m examples.hands.data --verify-from PATH_TO_LOCAL_PACKS` with replay packs 6–12.
2. [Training](train.py) uses 3,988 examples from G059–114 and selects a checkpoint against 276 from G115–120. The groups are whole games. Each target estimates blade pitch, yaw relative to the puck and roll. The model anticipates a fraction of a second and learns changes in velocity and acceleration as well as position. Crossing labels align the demonstrations. They are unavailable to a live skater.
3. [Entry](entry.py) extends Gather with 13 channels and three outputs. When pursuing a loose puck, the extra inputs are zero. On a carry, the bot estimates the current face, starts a short timer and remeasures the puck and blade every decision. The wrist may change by at most 17° yaw, 11.5° pitch and one wheel step from the previous command while active. The house wrist resumes outside this window. The `TUNING` vector adjusts amplitude, speed, offsets and travel. We selected those values on separate straight CTU starts before running the table above.
4. [Drill](drill.py) saves `stats` in `LABELS` order and the 45 wrist requests in `wrist` as roll, pitch and yaw. For each of 150 ticks, `trace` columns 0–9 hold hand-relative blade x/z, puck x/z, blade height, puck height, controlled, near, back and fore flags. Columns 10–19 hold rink x/z, velocity x/z, forward x/z, world blade x/y/z and fallen. Columns 20–25 hold world puck position and velocity. [Film](film.py) samples actual step ends on the 3, 4, 3 clock.

A useful next experiment is to predict whether the puck is settled enough for another transfer. Check that it improves progress toward goal and still leaves time to [shoot](../STRIKES.md). Report the lost plays alongside the gains.
