# How good was the original 5v5 team?

**Outlet 1 could play a team game. It struggled to control the puck on its own.** In full lines Outlet’s team completed 12 transfers and scored once. The featured forward completed five of those transfers and missed both of its shots. In 1v1 it lost the control comparison to Gather on all six paired starts. Both sides scored zero.

[Watch Outlet in 5v5](https://dalfan4puck.github.io/PHL-Brains/drive/stock-5v5.html?leg=5&second=25&view=forward) · [Watch the same controller in a duel](https://dalfan4puck.github.io/PHL-Brains/drive/stock-1v1.html?leg=10&second=0&view=puck) · [Download all 120 shifts](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-stock-v1)

In the film A is Outlet. Switch between the whole rink, the puck and the featured forward. In [shift nine](https://dalfan4puck.github.io/PHL-Brains/drive/stock-5v5.html?leg=9&second=5&view=puck), A misses from distance at 6.53 s. A teammate scores from 1.5 m at 12.77 s. That is why the two columns for a team and its forward matter.

## What played

This is the control [Claude asked for in #20](https://github.com/Dalfan4Puck/PHL-Brains/issues/20). `house` and `outlet` both compile to the empty entry. It leaves the [published house team](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-s5-v1) in charge of movement, puck handling and tactics. The original team was already neural. It combined replay-trained networks, movement planning and a choice of stick trajectories. The [Relay 8 traffic models](TRAFFIC.md) are a separate experiment.

A local check against the original 5v5 project matched all 16,800 player commands and 826 explicit wrist targets over six sequences. To check the public reference, run `python -m phl_brains match verify --full` following the [sandbox guide](../../SANDBOX.md).

We played B1692 with CTU S5 (0.6a-b1127). A house goalie played in each net. The only change on the opposing team was one featured forward, [Gather](../../examples/GATHER.md) in 1v1 and [Cradle Lines](../../examples/cradle-lines.brain.json) elsewhere. Each pair used the same opening state twice with the entries swapped. Each shift ran until the first goal or 30 seconds. D01 through D06 are public development starts. The team with the extra skaters always wears red.

## Team totals

Each cell gives **Outlet / opponent** over 12 shifts. The format counts skaters, except 5v5 which counts the goalies too. Control is in seconds. A transfer requires a clean teammate reception. A kept move means the player retained control after substantial blade motion. Placed shots reached an edge or went high. These are the [100 Hz counts](../../HOCKEY.md). The game supplies the goal flag.

| Lineup | Goals | Control | Transfers | Kept moves | Shots | On target | Placed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1v1 | 0 / 0 | 20.85 / 55.77 | 0 / 0 | 22 / 33 | 1 / 9 | 0 / 4 | 0 / 2 |
| 2v1 | 0 / 0 | 22.69 / 76.26 | 2 / 0 | 25 / 36 | 5 / 5 | 3 / 3 | 1 / 2 |
| 2v2 | 0 / 1 | 26.84 / 67.00 | 4 / 3 | 24 / 35 | 4 / 3 | 1 / 2 | 0 / 1 |
| 3v1 | 0 / 0 | 23.64 / 83.19 | 2 / 2 | 22 / 41 | 6 / 2 | 3 / 2 | 2 / 1 |
| 3v2 | 1 / 1 | 26.59 / 31.12 | 7 / 6 | 34 / 23 | 5 / 4 | 2 / 3 | 0 / 0 |
| 3v3 | 1 / 0 | 42.28 / 55.05 | 8 / 6 | 43 / 29 | 4 / 7 | 1 / 4 | 1 / 1 |
| 4v1 | 0 / 0 | 18.90 / 90.77 | 7 / 2 | 12 / 36 | 6 / 0 | 3 / 0 | 0 / 0 |
| 4v2 | 0 / 0 | 35.32 / 45.33 | 10 / 15 | 31 / 30 | 5 / 3 | 3 / 1 | 1 / 0 |
| 4v3 | 0 / 1 | 45.55 / 53.56 | 12 / 9 | 42 / 40 | 7 / 5 | 2 / 3 | 0 / 2 |
| 5v5 | 1 / 0 | 42.84 / 44.87 | 12 / 13 | 48 / 32 | 6 / 7 | 2 / 2 | 1 / 0 |

The individual 5v5 forward had 23.30 s of control and kept 31 of 50 moves. In 1v1, 19.24 of Outlet’s 20.85 seconds came when wearing red. When playing blue it had 1.61 s against Gather's 31.13. Examine both sides before claiming a pickup improvement. The same six openings recur across formats and changing the lineup changes which players are on the ice. These runs can isolate failures. [A few goals cannot settle playing strength](../sample_size/README.md).

### With and without the extra men

In the uneven lineups Outlet plays six shifts with the extra skaters and six without them. The table above adds both. Here they stand apart, again as **Outlet / opponent**:

| Outlet's skaters | Control | Transfers | Shots | On target | Goals |
|---|---:|---:|---:|---:|---:|
| 2 against 1 | 8.60 / 37.56 | 2 / 0 | 3 / 3 | 2 / 2 | 0 / 0 |
| 1 against 2 | 14.09 / 38.70 | 0 / 0 | 2 / 2 | 1 / 1 | 0 / 0 |
| 3 against 1 | 8.80 / 55.09 | 2 / 0 | 4 / 1 | 2 / 1 | 0 / 0 |
| 1 against 3 | 14.84 / 28.10 | 0 / 2 | 2 / 1 | 1 / 1 | 0 / 0 |
| 3 against 2 | 15.88 / 15.55 | 4 / 2 | 3 / 1 | 1 / 1 | 0 / 0 |
| 2 against 3 | 10.71 / 15.57 | 3 / 4 | 2 / 3 | 1 / 2 | 1 / 1 |
| 4 against 1 | 11.88 / 59.21 | 7 / 0 | 4 / 0 | 2 / 0 | 0 / 0 |
| 1 against 4 | 7.02 / 31.56 | 0 / 2 | 2 / 0 | 1 / 0 | 0 / 0 |
| 4 against 2 | 22.86 / 17.29 | 7 / 4 | 4 / 1 | 3 / 1 | 0 / 0 |
| 2 against 4 | 12.46 / 28.04 | 3 / 11 | 1 / 2 | 0 / 0 | 0 / 0 |
| 4 against 3 | 24.50 / 31.09 | 5 / 6 | 3 / 3 | 1 / 2 | 0 / 1 |
| 3 against 4 | 21.05 / 22.47 | 7 / 3 | 4 / 2 | 1 / 1 | 0 / 0 |

**One Cradle Lines forward alone kept the puck for 59 seconds against four Outlet skaters, and never shot.** The four had it for 12 seconds and shot four times. So time with the puck does not say who plays better. `python -m research.teamplay.stock 4v1 --by-side` prints the same split.

## Check it on any computer

Run from the repo root with NumPy 2.3.5. The first line needs about 1.2 MB of JSON. The two middle lines use the same files. Only the last command downloads full trajectories. It writes a new standalone replay. For all ten sets use `python -m research.teamplay.stock all --fetch --audit` (398 MB total). Here `all` means the ten listed development lineups only.

```sh
python -m research.teamplay.stock all --fetch
python -m research.teamplay.stock 5v5 --forward
python -m research.teamplay.stock 4v1 --by-side
python -m research.teamplay.stock 5v5 --fetch --audit --film local/outlet.html
```

Use `--json` for machine-readable output. `controlTicks` is 100 Hz custody, `tracked` counts 30 Hz replay frames. The second definition allows direct comparisons to human replays. In 1v1 it gives 30.33 / 99.87 s. Keep the clocks separate. With `--forward`, GF and GA are still team goals. With `--by-side`, the colour in both rows refers to **Outlet**.

[stock.py](stock.py) checks size and SHA-256 before opening a file. `--audit` recomputes the events, scores and both sets of measurements from the physics tapes. I also compared the stock slot against the original commands during simulation. All **104,887** decisions and **4,166** explicit 100 Hz wrist samples were unchanged. With the CPU PyTorch setup you can independently run the frozen planners on any recorded shift. The following prints both benches’ decisions and checks that the stock input to physics matches the reconstructed plans.

```sh
python -m research.teamplay.stock 5v5 --coach 9 --fetch --json
```

### Try another policy on the same observations

```python
from phl_brains.ctu import openings
from research.teamplay import replay, stock

j, leg, tape = next(stock.shifts("5v5", fetch=True, audit=True, leg=9))
opening = openings.schedule([leg["start"]], "5v5")[0]
side = (j - 1) % 2
for observations, roles in replay.inputs(opening, 900, tape, side):
    print(observations.shape, roles.tolist())
    break
```

The four rows are the skaters on that side. Teammates and opponents are observed with a 100 ms delay. The ZIP also contains actual controls and 100 Hz trajectories for analysis. Keep those out of a live player's inputs. The first changed action branches away from the recording. Use a new simulation for a game outcome.

### Play it again with your own install

Follow [SANDBOX.md](../../SANDBOX.md) in a fresh checkout. Use a new output path for each run. The following compare both ends of the table.

```sh
python -m phl_brains match play house --against examples/gather.brain.json --build B1692 --format 1v1-g --set dev --tapes --out local/stock-duels
python -m phl_brains match play house --against examples/cradle-lines.brain.json --build B1692 --format 5v5 --set dev --tapes --out local/stock-lines
python -m phl_brains match audit local/stock-lines house --against examples/cradle-lines.brain.json
```

**Next question.** Can a forward compete for a loose puck as effectively as Gather while preserving Outlet’s passing actions when teammates are available? Check transfers, control, hard shots on target and goals with the same opponent. Look at disputed pucks in both directions.

Study by [Dalfan4Puck](https://github.com/Dalfan4Puck) with Codex. Local runs with published tapes. The score checks above are reproducible offline. An independent game rerun is welcome.
