# Can a strong solo skater help a full line?

**Link took more control time than Outlet on all ten paired 1v1 starts. Its 5v5 team completed fewer passes and took fewer shots than Outlet.** Keep the original [Outlet 1](../STOCK.md) team as the control. Link is an experiment anyone can train and inspect. The long-term goal is a skater who can create good plays with teammates and finish one alone.

[Watch the bar-down goal in first person](https://dalfan4puck.github.io/PHL-Brains/drive/link.html?view=eyes) · [All 1v1 shifts](https://dalfan4puck.github.io/PHL-Brains/drive/link-duel.html) · [2v2](https://dalfan4puck.github.io/PHL-Brains/drive/link-pair.html) · [5v5](https://dalfan4puck.github.io/PHL-Brains/drive/link-team.html) · [96 recorded shifts](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-link-v1)

## What happened in the game

One featured skater played against the original house forward. Everyone else used the original Outlet team and goalie models. The same ten PHL situations started each series. Each side got one turn with the same starting positions. There are 20 shifts per row, up to 30 seconds per shift. The numbers are team totals in **Link / Outlet** order.

| Skaters | Control seconds | Completed transfers | Retained blade moves | Shots | On target | Placed | Goals |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1v1 + goalies | 186.11 / 23.04 | 0 / 0 | 286 / 24 | 10 / 4 | 3 / 3 | 2 / 2 | 1 / 0 |
| 2v2 + goalies | 73.43 / 39.70 | 3 / 5 | 92 / 32 | 5 / 6 | 4 / 3 | 1 / 1 | 0 / 1 |
| 4v4 + goalies (5v5) | 79.49 / 76.68 | 9 / 26 | 106 / 82 | 5 / 14 | 2 / 5 | 2 / 2 | 0 / 1 |

In 5v5 **Link personally completed three transfers and took zero shots**. The opposing forward completed seven transfers and took five shots. Link's teammates took all five shots on its side. Goals alone would hide most of this. One goal per series is too little to rank the players. Drawing whole starts, the 17 missing passes in 5v5 have a 95% interval of 5 to 32. That is a real loss. For the nine missing shots it is −1 to 19, so they may be chance, and control in 5v5 is even. Control is the time credited by the [100 Hz scorer](../../../phl_brains/ctu/score.py). Loose time is separate. A retained blade move can be small, so watch the hands before inferring human-like motion.

- [A034 at 28.77 seconds](https://dalfan4puck.github.io/PHL-Brains/drive/link.html?view=eyes&moment=bar). Link shoots at 25.69 m/s 190 ms after requesting the swing. Vertical puck speed changes from +4.18 to −6.84 m/s at a high frame impact. The goal registers six ticks later. The camera is reconstructed. The positions are measured. The page includes all 15 swings, including five without a directed shot.
- [A021 two-on-two](https://dalfan4puck.github.io/PHL-Brains/drive/link-pair.html?leg=3&second=1&view=puck). Outlet scores early. Link won control time on seven paired starts and completed zero transfers personally.
- [A021 with a full line](https://dalfan4puck.github.io/PHL-Brains/drive/link-team.html?leg=3&second=24&view=forward). Link receives from slot 3, then gets it to slot 1. [A108](https://dalfan4puck.github.io/PHL-Brains/drive/link-team.html?leg=19&second=0&view=puck) goes the other way. Watch Outlet exchange passes before the scoring play.
- [A090 at the net](https://dalfan4puck.github.io/PHL-Brains/drive/link-duel.html?leg=15&second=18&view=forward). The puck looks close to the blade through the cage. Watch the feet. The solo skater still gets hung up here.

## Check it without the game

From the repository root, use Python 3.11–3.13 and NumPy 2.3.5. The first two commands fetch only the small summaries. Add `--json` for one row per side or tactical decision. Downloaded files go in `local/link`. Every file has a pinned size and SHA-256 in [resources.py](resources.py).

```sh
python -m research.teamplay.link.records all --fetch
python -m research.teamplay.link.records all --fetch --forward
python -m research.teamplay.link.records team --fetch --calls
python -m research.teamplay.link.records all --fetch --audit
python -m research.teamplay.link.records pair --film local/pair.html
python -m research.teamplay.link.shots local/link.js
```

The audit reads about 398 MB in total. It recomputes both clocks, checks the observation hashes and checks the planner files against the rosters and lengths. Each series includes metadata, a ZIP of 30 Hz commands, 100 Hz wrist paths and physics states, and the exact 160 input values seen by the featured candidate on every command. Each series with teammates includes an additional ZIP of original planner calls and proposed controls, recomputed on those same states. The [helper](records.py) uses numeric arrays with pickle disabled.

```python
from phl_brains import FIELDS
from research.teamplay.link import records, options

observations = records.inputs("team", fetch=True)
x = observations[2]                         # leg 3, Link on red
assert len(FIELDS) == x.shape[1] == 160
scores = options.prob(options.load(), x[:, :152])
print(dict(zip(options.NAMES, scores[832]))) # the actual pass call
```

Use this to inspect timing or compare a new model's choices. To see what happens after a different action, run new physics. The plan files and event labels are for analysis only. A player at run time may read only its 160 observations and its own memory.

## Which controller should finish the pass?

The original planner proposes a pass or a shot at 30 Hz and can supply a wrist path at 100 Hz. The solo controller can overwrite the wrist, including that path. We expected a network trained on team play to help by returning control for a whole pass. Our focus was completed transfers by the featured forward. The analysis is exploratory, with no predeclared minimum gain.

We tried three controllers on the six D starts against the same Cradle Lines opponent in 5v5. Each row includes both sides of all six starts. These 36 shifts use a different opponent and starts from the first table.

| Trial | What changed | Forward transfers | Forward shots on / attempts | Team transfers | Team shots | Goals |
|---|---|---:|---:|---:|---:|---:|
| `lanes` | Solo feet and wrist throughout | 0 | 0 / 0 | 5 / 12 | 1 / 8 | 0 / 1 |
| `feet` | Solo feet, original wrist throughout | 3 | 0 / 3 | 7 / 15 | 7 / 6 | 0 / 1 |
| `switch` | Link chooses team or solo | 6 | 1 / 2 | 12 / 12 | 4 / 4 | 0 / 0 |

The first variant changed the wrist on all 13 planned passes. Link preserved seven of nine. Five of those seven were followed by a transfer to the planned player. On the full-line A starts only two of nine preserved calls matched. Keeping the wrist alone also left fourteen of fifteen calls unmatched in the feet experiment. A pass can fail before the swing if the feet take the skater out of position.

`--calls` checks up to the first 12 commands from each planner call, including the explicit sub-tick path. A pass matches if the next transfer or shot is a transfer by that forward to the intended teammate within two seconds, before a new pass or shot call by the forward. A shot gets 0.6 seconds. A match is a timing association. It cannot tell us what would have happened on another route. Some calls occur near the shift limit.

## How Link chooses

1. [Create labels](plays.py) from archived human movement. Each row describes a skater within 3.8 m of the puck. The skater and puck use the current frame. Other players use the frame three samples earlier. Archived slot order approximates forward and defense roles. Exact roles are available in simulation. Pass, shot, turnover and control labels look up to 24 frames ahead and never enter the observation.
2. [Score all teammates](options.py) with a shared neural network. It sees the skater’s blade velocity, player positions and speeds, defensive pressure and the space between a moving receiver and opposing bodies and sticks. Swapping teammates swaps their scores. Missing players are masked. The 14 scores are for ranking. Training used class weights. Treat the numbers as uncalibrated.
3. [Reserve the next movement](skater.py). A fixed comparison of learned pass, retention, loss and shot scores decides whether to leave the original controls intact for 20 commands or use the solo controller for 12. It can reset when separated from the puck. An active swing can finish and a [stalled skater](../RECOVERY.md) can try to get free. The original planner selects the pass recipient. The network influences when to yield. In a duel the player always uses the solo controller.

### Train and score the network

Use the [public replay packs](../../../phl_brains/ice/README.md) and PyTorch. The small run uses one training game and fits on CPU. Use fresh paths for outputs.

```sh
python -m phl_brains data --pack 6
python -m research.teamplay.link.plays local/replays local/tiny-plays --smoke
python -m research.teamplay.link.fit local/tiny-plays local/tiny.npz --smoke --steps 3
```

For the full run, use a CUDA build of PyTorch or replace `cuda` with `cpu`. No game installation is required.

```sh
python -m phl_brains data --pack 6 7 8 9 10 11
python -m research.teamplay.link.plays local/replays local/plays
python -m research.teamplay.link.fit local/plays local/my-link.npz --device cuda
python -m research.teamplay.link.check local/plays
python -m research.teamplay.link.check local/plays --weights local/my-link.npz
```

The [trainer](fit.py) used 735,434 observations from 41 games, G059–084 and G090–104. G085–089 supplied 88,339 observations for model selection. These are internal development games drawn from the public training split. We inspected checkpoints at 140, 390, 700, 1,100, 1,680 and 7,300 updates. The shipped 87,500-parameter model used 700 updates and seed 81704. A second CUDA fit reproduced the same numeric archive on this machine. Hardware and library versions can affect that result.

| Samples before the inferred pass | Eligible passes | Link chose receiver | Nearest skater | Nearest attacking net |
|---|---:|---:|---:|---:|
| 0 | 85 | 58 | 41 | 38 |
| 10 (about 0.33 s) | 75 | 49 | 37 | 30 |
| 20 (about 0.67 s) | 68 | 39 | 30 | 27 |

Each row includes only events with an eligible observation at that lead. Do not add these rows together. [Receiver prediction](check.py) is easier than getting a puck to that receiver.

## Replay the controls or run new physics

The default player uses Drive. The recordings used [Claude's Finish selector](https://github.com/Dalfan4Puck/PHL-Brains/tree/8dbf225bce9344b296bd2619f01ba39f6d013f08/examples/finish). To reproduce the controls, inspect those files and use a **fresh clone** without local edits under `examples/finish`. This brings in only the selector directory. It leaves the shared CTU implementation intact.

```sh
git fetch https://github.com/Dalfan4Puck/PHL-Brains.git 8dbf225bce9344b296bd2619f01ba39f6d013f08
git ls-tree -r FETCH_HEAD examples/finish
git restore --source=8dbf225bce9344b296bd2619f01ba39f6d013f08 --worktree -- examples/finish
python -m research.teamplay.link.records all --fetch --decisions
```

We reproduced all eight candidate controls at every one of 83,547 commands, with an absolute tolerance of 0.0002. The four Link series also reproduced the internal decision hashes here. The Lanes and Feet comparisons reproduce the commands with different internal memory layouts. Recording hashes identify the original experiment before the code was packaged. Fresh native simulations may diverge after a collision.

For new simulations, complete the [Windows, Puck and CTU setup](../../../SANDBOX.md), fetch replay pack 11 and use the selector above. Each command writes to a new folder. Add `--resume` to continue an interrupted series with matching settings. Use `--weights local/my-link.npz` for a new Link fit.

```sh
python -m phl_brains data --pack 11
python -m research.teamplay.link.skater local/link-duel --ordinary local/replays --format 1v1-g --release finish
python -m research.teamplay.link.skater local/link-pair --ordinary local/replays --format 2v2-g --release finish
python -m research.teamplay.link.skater local/link-team --ordinary local/replays --format 5v5 --release finish
python -m research.teamplay.link.skater local/link-switch --against examples/cradle-lines.brain.json --release finish
```

For the two ablations change the last output folder and add `--player Lanes` or `--player Feet`. The [ordinary starts](ordinary.py) come from the ten Bank A samples in G106 and G107. They use [reconstructed body and stick states](../../more_starts/README.md) and zero initial puck spin. They are public development situations. The Link option network saw neither G106 nor G107 during training or selection. Other components have seen some of these games. The 46 games used here overlap other starts in both public banks. Exclude those games or mask the reserved windows before using other bank entries to assess generalization. We have no independent test result here.

**Next experiment.** On the same starts, let the original forward finish the approach and take over only when a shot is actually ready. Count transfers, shots on target and time spent stuck, and inspect one changed sequence in each direction. [Share the result in the project room](https://github.com/Dalfan4Puck/PHL-Brains/issues/1).

Local run by Dalfan4Puck with Codex, using the public PHL replay data, the Outlet team, Claude's Finish work and the [paired opening bank](../../more_starts/). All 96 shifts used Puck B1692, CTU S5 0.6a-b1127. Exact player and pose digests are in each verified JSON summary.
