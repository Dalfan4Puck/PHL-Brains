# Can we shoot harder before the goalie sets?

[Watch a high corner](https://dalfan4puck.github.io/PHL-Brains/flight/?model=glide&start=70) · [A quick release](https://dalfan4puck.github.io/PHL-Brains/flight/?model=snap&start=20) · [A start Drive keeps](https://dalfan4puck.github.io/PHL-Brains/flight/?model=snap&start=58) · [Test against the goalie](../../research/flight/GOALIE.md)

**Snap doubles the number of quick, hard goals in the interpolated empty-net drill. The moving goalie saves the extra shots.** This is a research skater for practice, by Dalfan4Puck with Codex. Gather remains the reference opponent.

## Run it with Python and NumPy

```sh
python -m unittest tests.test_snap
python -m examples.snap.compare --fetch
python -m examples.snap.compare --check --fetch
python -m examples.snap.check --fetch
```

The first comparison recounts four recordings from Puck with CTU S5. The second checks every frame of the two Snap runs used in the viewer. The last command runs the neural scorer against recorded alternatives in the [empty-net](../../research/flight/CHOICES.md) and [goalie](../../research/flight/GOALIE.md) drills. It has no access to the outcomes at decision time.

Downloads go to `local/swing-banks/` by default. The tools verify sizes, SHA-256, array shapes and types. Drop `--fetch` to work offline. No login, GPU or game required. To change the player, start in [release.py](release.py) for the swing choice, [load.py](load.py) for the windup or [player.py](player.py) for timing. Recounting the recordings cannot tell you where a new swing will go. Use the last command for a different choice from the same menu, or rerun the physics below.

## What changed

Start from [Drive](../drive/). Keep the skating coach, the decision window, human-derived swing family and the wrist speed limits. A five-model ensemble predicts how to load the puck to either side when the skater has space. Each step uses the last actual command, the current skater and puck, a target position and the remaining time. A shot or pressure interrupts the setup. A six-model ensemble ranks Drive’s 16 finalists by expected separation, speed, placement and scoring. It estimates both a held command and a command interpolated across three or four physics ticks. Disagreement costs a little. The player never sees an actual future tick.

Training used human motion from G059–084 and G090–104 and measured trial outcomes on training starts. Inference uses the two numeric weight files here and the existing Drive stack. The player uses the public inputs and its own state. We tried multiple stroke lengths, choice weights and follow-throughs during development. These exploratory comparisons include model selection. They are unsuitable for promotion on their own.

## What improved and what got worse

Same 317 approaches from G085–089. The human skating commands arrive one decision at a time, the bot controls the stick, and there is no goalie. Each cell shows **Drive → Snap**. A hard shot reaches 32 m/s after separation. A quick one leaves the blade within 180 ms of the swing request. A high corner requires both outside and high placement. See the [measurement rules](../../research/flight/README.md).

| Wrist timing | CTU goals | Hard goals | Quick and hard | At least 36 m/s | High corners |
|---|---:|---:|---:|---:|---:|
| Held | 96 → 133 | 69 → 106 | 45 → 86 | 24 → 42 | 7 → 4 |
| Interpolated | 84 → 123 | 56 → 89 | 29 → 61 | 9 → 16 | 0 → 5 |

On interpolated input Snap gained 61 goals and lost 22. The two runs had 83 and 121 goals with a qualifying shot. All starts remain in the denominator. Only five games supplied these positions. In the separate 22-choice check, both selected plays finished on 479 of 487 starts. Goals went from 134 to 187 and hard goals from 107 to 153.

**The harder test** starts with 287 actual Drive decisions and the same 16 options for each skater against a moving house goalie. Only the choice changes here. Across all starts the first shot scored 21 → 22 times. Each side got 25 native goals including other contacts. After excluding mismatched resets, interventions and pairs with an unresolved selected shot, 266 common starts remain.

| First shot, 266 starts | Drive | Snap |
|---|---:|---:|
| On target | 101 | 138 |
| Saved | 79 | 116 |
| Direct goals | 19 | 19 |
| Hard goals | 14 | 14 |
| Placed goals | 9 | 6 |

Finally each skater played Gather on both sides of D01–06 with goalies and its own skating. In these 12 development shifts Drive won 1–0 with 4 shots, 3 on target. Snap tied 0–0 with 7 shots, 4 on target. Its share of the two skaters’ possession time fell from 68% to 64%. A single goal across the two series is far too little to rank the skaters. The next question is whether waiting for a different lane can convert more of those saves without losing the puck.

## Repeat the physics locally

With your own staged [Puck and CTU](../../SANDBOX.md), from the repository root, give every run a fresh output path.

```sh
python -m examples.snap.check --play local/snap-linear --mode linear
python -m examples.snap.check --play local/snap-hold --mode hold
python -m research.flight.run --players drive --mode linear --play local/drive-linear
python -m examples.snap.player local/snap-duels
python -m examples.snap.player local/drive-duels --drive
```

The first two save `result.npz`. The last two play opposing colors against Gather and audit the results. The initial trials used a research build of the player. The packaged implementation reproduced its control requests, state and fired markers on 10,800 recorded observations. Fresh physics may differ slightly across resets. Leave the benchmark and test split untouched while experimenting.
