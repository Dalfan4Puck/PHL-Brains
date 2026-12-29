# Team progress

[**Explore the scoreboard and replays**](https://dalfan4puck.github.io/PHL-Brains/) · [Results by team](results.csv) · [Human observations](human.csv) · [Catalog](experiments.csv)

[Current discussion](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) · [Run the same experiment](../BENCHMARK.md) · [Participants](../participants/README.md) · [Pickup v1 results](../benchmarks/v1/README.md)

## Edge vs Rush · CTU S5

Each entry changes one forward. House teammates and goalies are matched. Each team gets both sides of a start. A shift stops at a goal or its time limit. A win in the table is a better goal difference across the two shifts of a start. A tied start counts as a draw.

| Set | Shifts | Goals | Edge W–D–L | Time in control | Retained handles | Passes | On target | Edge or high |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| [5v5 development](https://dalfan4puck.github.io/PHL-Brains/?run=s5-dev) | 12 | 1–1 | 1–4–1 | 18.2% / 19.1% | 68 / 79 | 12 / 8 | 7 of 10 / 2 of 5 | 0 of 7 / 0 of 2 |
| [5v5 public test](https://dalfan4puck.github.io/PHL-Brains/?run=s5-test) | 36 | 4–1 | 4–13–1 | 19.2% / 17.0% | 209 / 182 | 34 / 25 | 7 of 22 / 6 of 20 | 2 of 7 / 2 of 6 |

Read paired values as **Edge / Rush**. Control, kept handles and completed passes use the human-compatible tracker at 30 Hz. Shots and locations use physics at 100 Hz. These are **team** measures. Compare the two featured forwards in the physics view on the scoreboard.

[![Latest full-line shift results against PHL game ranges](hockey.svg)](https://dalfan4puck.github.io/PHL-Brains/)

The chart uses 30 Hz for both humans and bots. Switch between [similar starts and full-game ranges](WINDOWS.md) on the dashboard. Watch [a human and both versions of the same bot shift](https://dalfan4puck.github.io/PHL-Brains/study/s5-dev-D03.html) at a shared speed.

In the public test, two of the five goals came straight from a tracked shot. Watch [a high shot that met a goalie](https://dalfan4puck.github.io/PHL-Brains/film/s5-test.html?shift=6&time=26.58) and [a finish after a goalie touch](https://dalfan4puck.github.io/PHL-Brains/film/s5-test.html?shift=25&time=24.46). We count every goal in the score and separate the ones tied to a direct release. A goalie touch alone cannot establish a save.

On [D06 with Edge in blue](https://dalfan4puck.github.io/PHL-Brains/film/s5-dev.html?shift=12&time=26.09), a shot met the goalie, then the next shot scored. The 30 Hz estimate put the goal near the edge. Contact tracking located it farther inside. Keep both readings when diagnosing aim. On [D01](https://dalfan4puck.github.io/PHL-Brains/film/s5-dev.html?shift=1), look at how little control a forward can have in a recovery start.

## Ten situations to try

| Start | What the film shows |
|:--|:--|
| [1v0](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-1v0) · [1v0 with a keeper](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-1v0-g) | The same S02 release at 0.37 seconds from 11.4 m went in against the [empty net](https://dalfan4puck.github.io/PHL-Brains/film/ladder-1v0.html?shift=3) and met the [goalie](https://dalfan4puck.github.io/PHL-Brains/film/ladder-1v0-g.html?shift=1). Try improving the finish without giving up the carry. |
| [1v1](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-1v1) · [1v1 with goalies](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-1v1-g) | Can the first touch become a controlled carry and a shot? The two formats use different starts. |
| [2v1](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-2v1-g) · [2v2](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-2v2-g) | Who takes away the passing lane? Who can still shoot? Both include goalies. |
| [3v2](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-3v2-g) · [3v3](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-3v3-g) | Look for the extra pass out of pressure. Both include goalies. |
| [4v4](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-4v4) · [5v5](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-5v5) | A [59 m goal](https://dalfan4puck.github.io/PHL-Brains/film/ladder-4v4.html?shift=1&time=4.37) by a house defender counted in 4v4. The nets were empty. Test a contribution to full-line play with both goalies on the ice. |

The ladder is a short survey with a 12 s cap. Keep these 24 attempts separate from development and public test results. In solo drills the two players take turns against the same setup.

### Six solo starts on the same ice

| Set | Goals | Contact control | Retained moves | On target | Edge or high |
|:--|--:|--:|--:|--:|--:|
| [Empty net](https://dalfan4puck.github.io/PHL-Brains/?run=skills-1v0) | 2 / 1 | 1.90 s / 2.24 s | 1 / 1 | 2 of 5 / 1 of 5 | 1 / 0 |
| [One keeper](https://dalfan4puck.github.io/PHL-Brains/?run=skills-1v0-g) | 0 / 0 | 5.60 s / 5.12 s | 7 / 6 | 2 of 3 / 1 of 2 | 0 / 0 |

These are 100 Hz counts for Edge / Rush. Each skater gets the same six situations in both formats. Edge released wide at 1.14 s on the [empty-net carry](https://dalfan4puck.github.io/PHL-Brains/film/skills-1v0.html?shift=1). Against [the keeper](https://dalfan4puck.github.io/PHL-Brains/film/skills-1v0-g.html?shift=1), Edge kept four moves before shooting at 3.89 s. Check whether improvements persist on the wings, in a recovery, and along the wall. A faster goal also cuts the attempt short.

## Human hockey reference

> The first archive uses the original CTU S5 reference. A correction to the fallen-player flag removed 152 frames of estimated human possession and two inferred completions across 120 games. It leaves the published B1692 medians below unchanged at their displayed precision. The updated reference and repeat runs are in review.

These are [measured ranges](../phl_brains/ctu/humans.json) over **120 full-length training games**. We kept 3,484,735 full-strength frames and grouped them by game build. Values are per game, pooled across both teams. Brackets contain the middle half of games. The other 30 games are reserved for development and public testing.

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

These conservative estimates use close blade control and sustained receptions. Loose time includes contested pucks. A hockey game has more neutral time than a short attacking drill. [Check the exact rules and recalculate the ranges](../HOCKEY.md).

## Release checks

- **House inference** — The CPU export matched the original 16,800 player commands and 826 wrist targets on 1,680 recorded observations. [Run it yourself](../HOUSE.md).
- **Game evidence** — Use `match audit` on your local run. With detailed tapes it also recalculates 30 Hz tracking and 100 Hz contacts. A scored entry should be tested by a second participant before treating a gain as reproduced.
- **First negative result** — [Better route, worse pickup](https://github.com/Dalfan4Puck/PHL-Brains/issues/6). Following the body path more closely did not ensure that the blade could receive the puck.

Report a result in [the room](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) with the matchup, command, matched sample, strengths, regressions and a link to the public entry. Keep historical comparisons available. Include who reran the result independently.

## Reproduce or add a measurement

Follow [Windows setup](../SANDBOX.md) for the simulation. Use the [same build and commands](../BENCHMARK.md). Each replay links to a run in this catalog. On the scoreboard, **Run data** opens the counters and **Source commit** identifies the code used.

```sh
python -m phl_brains match play edge --against rush --build B1692 --set dev --tapes --out local/edge-dev
python -m phl_brains match audit local/edge-dev edge --against rush
python -m phl_brains match compare progress/runs/s5-dev.json local/edge-dev
python -m progress.collect my-dev local/edge-dev edge --against rush
```

If the recorded and local setups differ, run your own local baseline before comparing a new brain. `progress.collect` reruns the audit locally and writes the scorecard and a compressed sequence of rink coordinates to `local/review`. It never posts. For a ladder, point it at one stage directory. A comment linking your branch and evidence in [the room](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) is enough to propose a result.

For maintainers, review the brain, the experiment and an independent run first. Check the two numeric files for unexpected data before placing them in [runs](runs). Add one row to [experiments.csv](experiments.csv) with a unique ID, UTC date, player labels, stage, public contributor and the 40-character commit used. Keep the original baseline. Use `research` for a custom schedule, `replication` for a rerun and `control` for a repeatability check. Use `development` and `public test` only for their prescribed paired sets.

```sh
python -m progress.build
python -m progress.build --check
python -m unittest tests.test_progress -q
```

Building the site and checking the published archive work with standard Python. Run the check from an unmodified version of the benchmark. It verifies the runner identity, counters and coordinate structure, then reproduces the tables, chart, replays and page data. Reconstructing a decision or a contact from raw physics requires the local run and its tapes.
