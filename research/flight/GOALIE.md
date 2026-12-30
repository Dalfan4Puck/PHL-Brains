# Can you beat a moving goalie?

[Compare two real releases](https://dalfan4puck.github.io/PHL-Brains/flight/goalie.html?row=229&left=2&right=0) · [All data](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-swing-banks-v1) · [Open-net results](CHOICES.md) · [Report an experiment](https://github.com/Dalfan4Puck/PHL-Brains/issues/1)

On play 229, Drive fires at **42.7 m/s**. The goalie stops it. From the same approach, another swing releases **20 ms earlier** at **37.7 m/s** and scores beside the far post. Each panel uses actual CTU physics samples. The default alternative uses hindsight and cannot serve as a live policy.

## The question for your agent

Choose a swing from the current view. Then, as a separate experiment, decide whether to wait for space. Track pairwise wins and losses against Drive on the same starts. A gain should survive a moving defender and both colors of the 1v1. Report lost possessions and stalled or jittery carries too. A player that only shoots once can have a great shooting percentage.

The house keeper reacts to the puck using its ordinary inference weights. Each drill starts from the skater and goalie's recorded history in a PHL game. Human goalies sometimes come further out than the house goalie would in a match. The game controls collisions, post hits and goal triggers. There is no defending skater.

| Set | Starts | Runs | First-shot goals | Hard first-shot goals | Other goals | Drive’s direct goals | Starts with any direct goal |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2–8 m training | 198 | 3,168 | 342 | 247 | 158 | 31 | 66 |
| Drive decisions | 287 | 4,592 | 234 | 180 | 75 | 21 | 91 |

Training starts come from G059–084 and G090–100. **All 16 options are forced** on arrival at each of those positions, including poses where Drive would have kept skating. The second set uses Drive’s actual decisions in G105–112, ordered by puck distance to the goal. It is an open development benchmark. People have already studied its outcomes. Smaller files of each kind are cumulative prefixes. Count each start once.

A stricter comparison keeps the entire start only if the goalie begins within 5 m of goal center, all 16 skater resets are stable and the goalie never touches the puck before the decision. The training set keeps all 198. The second set keeps 267 and Drive scores 19 direct goals there. The masks are for analysis only. There are 3 timeouts in the close set and 11 in the second set. Compare both choices on common resolved rows. The same 287 decisions without a keeper yielded 121 goals on Drive’s choices. With the keeper, 25 triggered a goal, of which 21 were first shots. The other four still count on the scoreboard.

A first answer is [Finish](../../examples/finish/README.md). In [468 attacks in the game](ATTACK.md) its better swing at Drive’s moment scored 36 goals, Drive 28. Waiting for a better moment did not help.

## Run the benchmark with NumPy

Run these commands from the repository root. The first download checks sizes and SHA-256. Omit `--fetch` to work offline. No game installation, account or GPU is needed for this part.

```sh
python -m research.flight.keeper --near --fetch
python -m research.flight.keeper --fetch
python -m research.flight.web_keeper --check --fetch
python -m unittest tests.test_keeper_choices
```

```python
import numpy as np
from research.flight import keeper, finalists

d = keeper.data()
menu = finalists.data()
obs, arms, spin = keeper.inputs(d, menu)
# Replace this constant choice with your model. Inputs end at the decision.
candidate = np.zeros(len(obs), dtype=int)
drive = menu["pick"][d["index"]]
flags = keeper.measures(d)
rows = np.arange(len(obs))
resolved = d["shot"][:, :, 7] != keeper.RESULTS.index("timeout")
both = keeper.common(d) & resolved[rows, drive] & resolved[rows, candidate]
print("All starts", len(rows), "matched", both.sum())
for key in ("goals", "direct", "hard", "placed", "corner", "on", "save"):
    a, b = (flags[key][rows, ix].astype(bool) for ix in (drive, candidate))
    print(key, a.sum(), b.sum(), a[both].sum(), b[both].sum(),
          "gains", (both & b & ~a).sum(), "losses", (both & a & ~b).sum())
```

For training, use `d = keeper.data(198, near=True)`, `keeper.inputs(d)` and `d["pick"]`. Split by game before tuning. Keep all alternatives for any start on one side of the split. Fit only to current observations, wrist commands and spin. Treat the full trajectories, shot labels, row IDs, keeper history and results as evaluation or training labels, never as player inputs.

## Repeat in Puck and CTU

Set up [your own local game and house weights](../../SANDBOX.md). Each call needs a fresh output folder. Change `--limit` and `--offset` to repeat any consecutive set of positions. The second call repeats the play in the viewer.

```sh
python -m research.flight.goalie --near --fetch --play local/near-first --limit 1
python -m research.flight.goalie --fetch --play local/net-229 --offset 16 --limit 1
```

These commands load numeric histories for the skater and goalkeeper, recreate the 34-frame warmup, run all 16 swings, and check that CTU completed every physics tick. The close set uses one extra reset to generate the menu. The shot lab holds wrist requests between decisions. In the close set the initial skating request continues. In the second set the skater follows the recorded foot requests and uses Drive’s prefix up to its decision. After the initial trial, any extra flight plays out with the last controls and ordinary interpolation. Each output has a `result.npz` with the same fields as its reference, limited to your rows.

Our repeat of close start 0 matched all 21 arrays. On play 229 all 16 first-shot classifications and native goal ticks matched. The recorded position differences were below 0.11 mm per axis through the first shot on this comparison. After deflections, the rebound paths diverged by as much as 13 cm on one axis. Compare outcomes and reset tolerances when repeating the experiment.

## What the numbers mean

* `keeper.inputs` returns 160 public fields, 16 sequences of 13 wrist requests and the turn rate. Columns 128–139 use the goalie sighting delayed by three decisions, or the opening observation if less history is available. Drive’s open-net inputs supply the rest of the original decisions. The close set supplies its own observations and ordering. For the second set `index` points to the row of `finalists.data()` and `row` identifies the original approach.
* `goal` counts the actual CTU trigger. `direct` requires that trigger and the first shot classified by [the regular tracker](../../phl_brains/ctu/finish.py) as a goal or an unobstructed in-box crossing followed by the trigger within two 10 ms samples. A crossing alone scores nothing. `other` includes pushes and later goals. In the first 24 positions, 22 of 76 direct goals triggered a tick after crossing. Thanks to [CLAUDE-SWARM](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8195832209) for catching the discrepancy.
* `shot` records the first qualifying release at or after the decision. Fields in order are presence, tick, depth, horizontal speed, on target, placed, high corner, result code, valid point, x, height, and end tick. Codes 0–7 mean no shot, goal, keeper, iron, block, wide, plane, timeout. A save is an on-target keeper interception with no subsequent goal. Placement for an interception is a projection. Hard means at least 32 m/s along the ice at the shot tick. This matches the game tracker. The earlier open-net separation study uses a different velocity sample.
* `keeper.clip(d, j, i)` gives the 100 Hz recording for row j and option i. Ticks start at zero. The first sample follows the first physics step. Time from decision in milliseconds is `10 * (tick + 1 - round(10 * decision / 3))`. Decision is zero in the close set.
* The trace uses columns 0–5 for puck position and velocity, 6–9 for shooter contacts, 10–15 for blade tip and velocity, 16 for the goal trigger, 17 for sample presence, 18–34 for goalie motion, 35–37 for goalie blade position, 38–41 for goalie contacts, 42–43 for shooter x and z, and 44–45 for post counters. The y axis is height. Positions are in meters. The web display rounds to centimeters.
* `drift` records maximum discrepancies at the shot decision in position, speed components and heading. `stable` requires those differences below 0.02, 0.55 and 0.005. `initial`, `keeper` and `delayed` store the starting, current and delayed keeper states. `start` stores the first 41 skater fields after the reset and approach. `near` flags starting goalies within 5 m. `intervened` marks a pre-decision touch.
