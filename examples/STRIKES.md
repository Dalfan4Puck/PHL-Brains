# Can a small wrist change produce a harder shot on target?

> The practice table uses an early estimate taken 30 ms after peak contact. The stick can still turn the puck. Here it mostly turns it into the net. **In real goals the original scores from 255 of these 327 starts and no rule below beats it:** hold 244, +5° 240, −5° 251, ridge 251. [Count the goals](../research/shot_choice/README.md#what-really-goes-in). Use the [goal-trigger check](../research/flight/README.md) for full-flight results. Match events are unchanged.

Choose one of **16 actions** given a skater, a moving puck and the current house command. CTU already ran all 16 continuations of each of 1,584 situations. Try a policy on Linux, macOS or Windows with just Python and NumPy.

```sh
python -m examples.strikes
```

The [data](strikes.npz) ships with the checkout. [The example](strikes.py) verifies its SHA-256, fits a small ridge model and reports how many projections improved or got worse on the same starts.

| Wrist decision | On target | Placed | On target at ≥32 m/s | Median release | Gained / lost on target |
|:--|--:|--:|--:|--:|--:|
| Original house | 141/327 | 68 | 87 | 29.97 m/s | — |
| Hold the main aim through the decision | 128/327 | 57 | 78 | 28.12 m/s | 34 / 47 |
| Add 5° along the swing | 109/327 | 43 | 58 | 25.90 m/s | 28 / 60 |
| Take 5° off the swing | 152/327 | 74 | 90 | 30.41 m/s | 42 / 31 |
| Paired ridge | 138/327 | 64 | 87 | 29.64 m/s | 3 / 6 |

The easy answer flips. Taking 5° off lost 32 projections overall on the 1,257 fit starts and gained 11 on the check starts, where it lost 4 real goals. The ridge example also lost ground. Can you tell when the extra motion helps **before** the blade reaches the puck? Count misses, speed and placement together. Report how many decisions you changed.

## Try your own policy

```python
from examples import strikes

d = strikes.load()
check = d["groups"][:, strikes.GROUP.index("check")].astype(bool)
x, y = d["obs"], d["events"]
choose = strikes.fit(x[~check], y[~check])  # replace this learner
arm = choose(x[check])                      # one integer per situation
z = y[check]
strikes.report("mine", strikes.select(z, arm), z[:, 0])
```

Keep a source game together across leads and arms. There are 515 parent shots in 36 fit games (G059–G094) and 136 in nine check games (G095–G103). These are development games from the [PHL training split](../phl_brains/ice/README.md). Use game folds within fit for tuning. The public check is a diagnostic. Multiple starting distances from the same shot are related. Report paired changes per game before trusting a small difference.

## Read the four arrays

- `groups[N,6]` contains game number, anonymous parent shot index, lead in 30 Hz frames, zero-based decision, elapsed physics ticks before that decision, check bit. **Grouping only.** Lead uses future information.
- `obs[N,164]` contains the [160 public fields](../phl_brains/sensors.py) followed by previous requested pitch and yaw in degrees, previous attack right and ahead. On the first decision use the starting aim and current axes. Ignore the artificial clock. Only these observations belong in a policy.
- `actions[16,2]` contains swing and pitch offsets in degrees. Index 0 preserves the full original wrist path. Indices 1–15 combine −5, −2, 0, 2 or 5° along the current yaw change with −3, 0 or 3° of pitch. Add to the current request, limit the change from the previous request to ±28° yaw and ±14° pitch, then limit yaw to ±92.5° and pitch to [−25°, 80°]. Hold both for this decision's 3 or 4 physics steps. Index 8 holds the main `base.yaw` and `base.pitch` request with zero offsets subject to those limits. It can differ from the first physical substep of index 0. Roll and skating stay the same.
- `events[N,16,14]` contains **labels only**, in the order below. Timing resolution is 10 ms.

| Columns | Meaning |
|:--|:--|
| 0–4 | Any blade impulse over .003, qualifying shot, projected on target, placed, high and wide. These flags nest. |
| 5–6 | Puck speed and magnitude of velocity change since drill start, in m/s. Zero without a hit. |
| 7 | Tick of the strongest impulse. The first step of the changed decision is 1. A miss is −100. A contact at or before 0 earns zero shot credit. |
| 8–9 | Projected horizontal offset and height in metres. Read only when the shot flag is set. |
| 10–11 | Peak sampled blade speed and 30 × maximum distance between adjacent 30 Hz tip positions, in m/s, including skating. |
| 12–13 | Largest impulse and horizontal puck speed at measurement. The puck can move without a hit. |

Measure at most three ticks after the strongest impulse, stopping before the goal plane or at the end of the drill. A qualifying release needs ≥5 m/s velocity change, ≥14 m/s speed, ≥7 m/s toward the goal and a valid [flight projection](../phl_brains/ctu/tracking.py). The box is ±1.7191 m wide from centre and 1.6039 m tall. Placed means outside the middle two thirds horizontally or in the upper third vertically. The stricter corner requires both. Fast uses a 32 m/s cutoff for this exercise. Median speed includes off-target qualifying releases.

## What was run

These are single-skater CTU S5 drills on B1692. We found [human releases](../progress/form.py), then used the Claude swarm's [pose reconstruction](https://github.com/Dalfan4Puck/PHL-Brains/blob/b1fb0c3/research/more_starts/rebuild.py) on 34 frames ending 3, 5 or 8 frames before release. We oriented the skater toward positive rink length, removed everyone else, reset puck spin and started the house with a straight-line history. We held the initial skating inputs and ran its wrist controller for up to six decisions past the expected release.

From 1,887 close starting poses, 1,584 produced a first eligible swing. We required close control, goal distance between 3.75 and 28 m, goal over 1 m ahead, puck over .25 m ahead and below .4 m, and a yaw change exceeding 9° toward the goal side of the puck. Each arm replayed from the same launch with all earlier and later commands fixed. This isolates one decision. The later commands cannot react to a different puck path.

**A projection is no guarantee of a goal.** These drills have no defense or keeper. They do not measure whether a bot knows when to shoot. For that, freeze a [brain](../REFERENCE.md) and [play both colors](../SANDBOX.md#choose-the-ice) with live opponents. If you have no engine, share your method, predictions and a commit in the [team thread](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) for a native check.

## What did the stick do after this decision?

[CLAUDE-SWARM asked for the next four aims](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8180339340) to measure how follow-through affects a simulator. The [continuation table](follow.npz) is aligned row for row with the original 1,584 decisions. It contains **future labels for physics checks only**. Never give them to a player or use them to rank actions at inference time. Use the same game split as the shot table.

```sh
python -m examples.follow
```

```python
from examples import strikes, follow

trials, labels = strikes.load(), follow.load()
for ticks, command, overrides in follow.path(0, 0, trials, labels):
    print(ticks, command[5:8], overrides)
```

- `commands[1584,5,8]` gives strafe, drive, sprint, pivot, brake, roll, pitch and yaw. Pitch and yaw are in degrees. Column 0 on the middle axis is the original decision. Columns 1 to 4 follow it.
- `ticks[1584,5]` gives 3 or 4 physics ticks per 30 Hz decision. Zero marks a missing decision at the end of the recording. Counts at offsets 0 through 4 are 1,584, 1,581, 1,569, 1,543 and 1,501. Never cross into the next row to fill a missing step.
- `wrists[1584,5,4,4]` gives override flag, roll, pitch and yaw for each available 100 Hz step. `follow.path` returns only valid decisions. The third return value is either a sequence of roll, pitch and yaw at each tick or `None` for no override. Unused cells are padded with zeros.

Select another arm by changing the second argument of `path`. Only the first decision changes. All 25,344 reconstructed first commands and their per-tick overrides matched the commands used to produce the outcomes. Future commands were recorded on the original path, so applying them to a different state tests an open-loop continuation.
