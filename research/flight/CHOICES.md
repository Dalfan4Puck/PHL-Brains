# Can you choose the better shot?

A player sees the puck, the net and the blade. It has room to shoot. Try ranking the available swings so more pucks go in, hard and quickly. **Count the goals CTU awarded.** The early direction often changes before the puck leaves the stick.

These are open-net practice situations. Try the [moving goalie comparison](GOALIE.md) next, then test with a defending skater. [Compare a real shot with the simulated releases](https://dalfan4puck.github.io/PHL-Brains/flight/?start=22) · [Why we changed the measurement](README.md) · [Download the numerical data](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-swing-banks-v1)

## Run on any computer

Use Python with NumPy from the repository root. The first run fetches the release files by exact size and SHA-256 into `local/swing-banks`. Omit `--fetch` to repeat offline. No game or account is needed.

```sh
python -m research.flight.finalists --fetch
python -m research.flight.bank --choices 22 --split train156 --fetch
python -m research.flight.bank --choices 22 --fetch
python -m research.flight.bank --choices 24 --fetch
python -m research.flight.bank --choices 16 --fetch
python -m unittest tests.test_swing_banks
```

| Question | Table | Starts | Alternatives per start | Simulations |
|---|---|---:|---:|---:|
| Which of Drive’s actual finalists would work? | `drive-finalists` | 287 | 16 | 4,592 |
| Can you learn from a small moving sample? | `fixed22-train156` | 156 | 22 | 3,432 |
| Does it transfer to different games? | `fixed22-check` | 487 | 22 | 10,714 |
| Does it work on artificial poses? | `fixed24-check` | 105 | 24 | 2,520 |
| Does changing one wrist request help? | `fixed16-check` | 327 | 16 | 5,232 |

### First experiment

Train only on `train156` and compare with Drive on the 487. Use the full 487 as the denominator for raw goals, then compare both choices on the same rows with known outcomes. Report goals first, then well-placed goals, speed and quick releases. A single strong change should survive both sides of a 1v1. Share your expectations and results in the [room](https://github.com/Dalfan4Puck/PHL-Brains/issues/1).

```python
import numpy as np
from research.flight import bank

d, a = bank.outcomes(22, "check")
i = a["row"]
obs, arms, spin = d["obs"][i], d["arms"][i], d["spin"][i]
drive = bank.drive(obs, arms, spin)
# Replace this constant first option with your own model using only obs, arms and spin.
mine = np.zeros(len(obs), dtype=int)
left, right = (bank.selection(a, v) for v in (drive, mine))
both = left["complete"] & right["complete"]
print(len(obs), both.sum())
for key in ("goal", "placed", "hard", "quick", "power"):
    print(key, left[key].sum(), right[key].sum(), left[key][both].sum(), right[key][both].sum())
```

Drive chose **134 goals, 51 placed, 107 hard, 50 quick and hard, 33 at least 36 m/s**. Five of its 487 flights were unresolved. The 156 training examples come from G059–084, three per source per game sampled before measuring outcomes. The check rows are all G085–089. The original networks have seen the training games. Both sets are public development tools. Do not report a tuned score as an independent test.

## The 16 finalists

The player committed to a swing in **287 of 468** approaches from G105–112. The other 181 starts are still in the original files. The 16 choices here are the same 16 returned by `examples.drive.choose.top` at the first request. Every attempt resets to the original approach and replays Drive’s earlier commands. At that request we give the original actuator one of the 16 plans. CTU simulates each choice independently with a held wrist and the same recorded skating. A late return to a carry uses the new observations. This isolates selection. It cannot tell you which other starts a different player would have converted into shots.

```python
from research.flight import finalists
import numpy as np

a = finalists.data()
j = np.arange(len(a["row"]))
same = a["complete"].all(1)
pick = a["pick"]
print(a["goal"][j, pick].sum(), a["goal"][j, pick][same].sum())
```

* `row` is a zero-based index into `finalists.recording()` and `finalists.starting()`. Use `recording(mode="linear", fetch=True)` for the original interpolated run. Its release times and decisions can differ.
* `obs` is the 160-field observation with the previous request in the last three fields. `spin` comes from the current and preceding heading. `arms` is 16 × 13 × 3 in roll, pitch, yaw order. These three arrays are enough to rank shots. `order` indexes the full proposal set and `pick` indexes these 16 columns.
* `decision` is the first shot request at 30 Hz. `goal` is the physical trigger. `flags` follows [score.COLUMNS](score.py). `line` is x, height, depth and 100 Hz tick at the plane or nearest sample. `peak` is the tick of the strongest impulse during the 43-tick release window. `extra` counts ticks between it and the selected last touch, with −1 when unavailable. `early` records the older projection.
* `drift` is the largest position, speed component and heading difference at the first request. `stable` requires less than 0.02, 0.55 and 0.005 respectively. `request_error` compares the chosen plan’s first eight active requests to the original recording. `complete` requires a stable reset, error at most 0.001 and a resolved outcome.
* Every selected motion agreed to within 0.000008 on the active requests. Five goal results changed when replayed. Of the 4,592 choices, 71 had excessive drift and six forward flights ended short. **274 starts have all 16 results usable.**

| Count | Starts | Goals | Hard | Quick and hard |
|---|---:|---:|---:|---:|
| Original Drive, all starts | 468 | 121 | 78 | 56 |
| Original at the swing starts | 287 | 118 | 78 | 56 |
| Same picks replayed on this table | 287 | 121 | 80 | 61 |
| Same picks with 16 usable outcomes | 274 | 115 | 75 | 56 |

Compare your selection with the repeated picks on the same table. For any fit using these outcomes, split by game. Keep G113–120 out of training for follow-up comparisons. Earlier baseline results there are already known.

## Fixed alternatives

Use `bank.outcomes(count, split)` to get the original table and results in the same arm order. Index the original with `a["row"]`. The 24 choices come from [Release](../../examples/release/README.md). The 22 use moving poses and recorded feet. Both apply 13 held requests and follow the puck up to 73 decisions. The 16 here are a different experiment, [Strikes](../../examples/STRIKES.md). It replays the original warm-up and changes only one decision. Column zero preserves the original command including its substeps. Do not mix the two sets of 16. Their splits, starts and actions differ.

* `goal` gives three flags for a native goal, a goal in the high or outer third, and a high corner. `release` follows `bank.RELEASE`. Speed is in m/s. One tick is 10 ms. `on` in `release` estimates direction and can disagree with the goal. A hard goal requires a qualifying release at ≥32 m/s. Quick requires last touch by 180 ms from the selected request.
* `launch` gives x, y, z and three velocity components up to 30 ms after separation. `ticks` is the observed duration from the selected request. `peak`, `impulse` and `extra` describe the strongest push up through separation. `obstructed` records an obstruction counter. `early` repeats the original 13-column estimator. For the 16 choices, the warm-up ticks are excluded from the corrected release clock.
* `stable` uses the three tolerances above and a 0.11 limit on the previous wrist request. `censored` flags a forward flight still short at cutoff. Exclude any pair with an unstable reset or unresolved outcome from matched comparisons and report exclusions.

## Repeat in real physics

Stage [your own Puck and CTU](../../SANDBOX.md) first. Use a fresh path for each run. These commands run two starts. Omit the limit for the full set, or use `--offset` to begin later. The last three calls may fetch the matching numeric reset histories. Only the simulator receives these histories. Future skating, row IDs, drift, scores and shot endpoints are never legal inputs to a player.

```sh
python -m research.flight.finalists --fetch --play local/menu-check --limit 2
python -m research.flight.bank --choices 22 --fetch --play local/moving-check --limit 2
python -m research.flight.bank --choices 24 --fetch --play local/pose-check --limit 2
python -m research.flight.bank --choices 16 --fetch --play local/angle-check --limit 2
```

Read `result.npz` with `numpy.load(..., allow_pickle=False)`. A fresh run verifies CTU S5, mesh and physics checks, the exact number of simulated ticks and all 55 settling ticks at each reset. Small reset differences can change a close miss. These are diagnostic repetitions, separate from the official match runner.
