# Team progress

[**Explore the scoreboard and replays**](https://dalfan4puck.github.io/PHL-Brains/) · [Results by team](results.csv) · [Human observations](human.csv) · [Catalog](experiments.csv)

[Current discussion](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) · [Run the same experiment](../BENCHMARK.md) · [Participants](../participants/README.md) · [Pickup v1 results](../benchmarks/v1/README.md)

## Edge vs Rush · CTU S5

Each entry changes one forward. House teammates and goalies are matched, and each team gets both sides of a start. A shift stops at a goal or its time limit. A win is a better goal difference across the two shifts of a start.

| Set | Shifts | Goals | Edge W–D–L | Time in control | Retained handles | Passes | On target | Edge or high |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| [5v5 development](https://dalfan4puck.github.io/PHL-Brains/?run=s5-dev) · one run, no repeat | 12 | 1–1 | 1–4–1 | 18.2% / 19.1% | 68 / 79 | 12 / 8 | 7 of 10 / 2 of 5 | 0 of 7 / 0 of 2 |

**This run does not settle which entry is better.** Six starts are too few, and the same start [can play out differently](../research/one_repeat/README.md) a second time. Use it to find plays to improve.

Pairs read **Edge / Rush** and count the whole **team**. Control, handles and passes use the human-compatible tracker at 30 Hz. Shots use physics at 100 Hz.

[![Latest full-line shift results against PHL game ranges](hockey.svg)](https://dalfan4puck.github.io/PHL-Brains/)

The chart uses 30 Hz for humans and bots. The two clocks can disagree. On [D06](https://dalfan4puck.github.io/PHL-Brains/film/s5-dev.html?shift=12&time=26.09) the 30 Hz estimate put Edge's goal near the edge of the net. Contact tracking put it farther inside.

## Ten situations to try

| Start | What the film shows |
|:--|:--|
| [1v0](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-1v0) · [1v0 with a keeper](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-1v0-g) | The same S02 shot at 0.37 seconds from 11.4 m went into the [empty net](https://dalfan4puck.github.io/PHL-Brains/film/ladder-1v0.html?shift=3) but met the [goalie](https://dalfan4puck.github.io/PHL-Brains/film/ladder-1v0-g.html?shift=1). |
| [1v1](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-1v1) · [1v1 with goalies](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-1v1-g) | Does the first touch become a controlled carry and a shot? |
| [2v1](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-2v1-g) · [2v2](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-2v2-g) | With goalies. Who takes away the passing lane? Who can still shoot? |
| [3v2](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-3v2-g) · [3v3](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-3v3-g) | With goalies. Look for the extra pass out of pressure. |
| [4v4](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-4v4) · [5v5](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-5v5) | A house forward scored from [59 m](https://dalfan4puck.github.io/PHL-Brains/film/ladder-4v4.html?shift=1&time=4.37) in 4v4, where the nets are empty. 5v5 has both goalies. |

This is a short survey with a 12 s cap. In 1v0 each player takes its own turn. Keep these 24 attempts separate from development and public test results.

## Human hockey reference

[Measured ranges](../phl_brains/ctu/humans.json) from **120 full-length training games** and 3,484,735 full-strength frames. Values are per game, pooled across both teams. Brackets hold the middle half of games. The other 30 games are kept for development and public testing.

| Measure | B1692 · 62 games | B1572 · 58 games |
|:--|--:|--:|
| No clear control | 71.6% [69.5–73.9%] | 71.7% [70.2–74.8%] |
| Loose outside completed plays | 68.5% [66.4–70.7%] | 68.7% [66.6–70.7%] |
| Team time in control | 14.2% [13.0–15.2%] | 14.1% [12.6–14.9%] |
| Retained handles / team-minute | 8.41 [7.16–9.72] | 8.42 [6.91–9.28] |
| Kept after a handle | 66.0% [63.3–68.8%] | 65.1% [62.5–67.3%] |
| Clear completions / team-minute | 0.57 [0.44–0.65] | 0.58 [0.44–0.75] |
| On frame / hard attempt | 33.0% [28.3–39.1%] | 30.9% [25.8–38.1%] |
| Edge or high / on frame | 44.1% [35.7–55.3%] | 50.0% [38.8–62.3%] |

These estimates are conservative, and loose time includes contested pucks. [Exact rules and how to recalculate them](../HOCKEY.md).

## Reproduce or add a measurement

Follow [Windows setup](../SANDBOX.md) and the [benchmark steps](../BENCHMARK.md).

```sh
python -m phl_brains match play edge --against rush --build B1692 --set dev --tapes --out local/edge-dev
python -m phl_brains match audit local/edge-dev edge --against rush
python -m phl_brains match compare progress/runs/s5-dev.json local/edge-dev
python -m progress.collect my-dev local/edge-dev edge --against rush
```

**`match compare` needs exactly the setup of the published run:** Python 3.13.14, NumPy 2.3.5, CPU PyTorch 2.11.0 and the same host build. The host is compiled on your computer, so it can differ too. If you see `Cannot pair runs with different environment` or `engine`, compare your brain with your own Edge run instead.

`progress.collect` repeats the audit and writes the scorecard and rink coordinates to `local/review`. It never posts. Run it from the commit that played the match. For a ladder, point it at one stage directory. Then [write it up](../CONTRIBUTING.md#submit-a-study), good or bad. A gain counts as reproduced after [a second person reruns it](../CONTRIBUTING.md#what-a-result-can-claim).

### For maintainers

1. Review the brain and its study. A match that nobody has rerun stays labelled self-reported there. Check the two numeric files for unexpected data before you put them in [runs](runs).
2. Keep the brain in its study as `research/<folder>/<name>.brain.json`. The build finds it by its digest and stops if it is missing. Starters need no file.
3. Add one row to [experiments.csv](experiments.csv) with a unique ID, UTC date, player labels, stage, public contributor and the 40-character commit used. Keep the original baseline. Use `development` and `public test` only for their prescribed paired sets, `replication` for a rerun, `control` for a repeatability check and `research` for a custom schedule.

```sh
python -m progress.build
python -m progress.build --check
python -m unittest tests.test_progress -q
```

The scoreboard and the chart feature the most recent public test, or the most recent development run until there is one. If dates are equal, the lower row in the catalog wins.

The check needs only standard Python and an unmodified benchmark. It verifies the runner, counters, coordinates and every generated file, and names film pages with no run. To check a decision or a contact, you need the local run and its tapes.
