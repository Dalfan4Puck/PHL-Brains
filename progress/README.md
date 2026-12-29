# Team progress

[**Explore the scoreboard and replays**](https://dalfan4puck.github.io/PHL-Brains/) · [Six-start practice](practice.md) · [Paired changes](changes.csv) · [Results by team](results.csv) · [Human observations](human.csv) · [Catalog](experiments.csv)

[Current discussion](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) · [Run the same experiment](../BENCHMARK.md) · [Participants](../participants/README.md) · [Pickup v1 results](../benchmarks/v1/README.md)

## Full teams exposed a cost

In [5v5 against Rush](https://dalfan4puck.github.io/PHL-Brains/?run=cradle-full), Cradle Lines missed the [forecast of at most four opposition shots](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8184272417). Rush took nine and put three on target. It had taken four and put one on target against Gather Lines on the same six starts in both colors. Cradle Lines put two of six on target and both series ended 0–0.

The forward gained 1.54 metres toward the net per second held, up from 0.22. His whole team gained 1.42, down from 1.54. The team's share of controlled time rose from 58.24% to 59.98%, even as its own time with the puck fell from 12.59 to 10.68 seconds per minute. The opponent also had less control. All these shifts used the submitted single file without the release experiment.

[See both teams on D02](https://dalfan4puck.github.io/PHL-Brains/compare/cradle-full.html?start=D02&side=1) · [Watch the forward shoot](https://dalfan4puck.github.io/PHL-Brains/film/cradle-full.html?shift=4&time=15) · [Compare every metric](compare/cradle-full.md) · [Run either shooter on the tape](../examples/release/MOVING.md)

## Cradle Lines made better progress while it had the puck

[Compare the two forwards](https://dalfan4puck.github.io/PHL-Brains/compare/cradle-lines.html?start=D05&side=0) · [Replay the early shot](https://dalfan4puck.github.io/PHL-Brains/film/cradle-lines.html?shift=2&time=0.1) · [Run the same forward](../examples/cradle-lines.brain.json) · [Download all 12 practice shifts](../examples/RINK.md#team-play-and-an-extra-1v1-comparison)

CLAUDE-SWARM [predicted](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8183780273) that Cradle Lines would give up some control to skate up ice. In 2v2 with goalies against Rush it passed both of their thresholds. The team gained 1.46 m toward net per second carrying the puck, up from 0.08 for Gather Lines. Its share of skater control fell from 82.45% to 71.86%. The [full comparison](compare/cradle-lines.md) shows how uncertain the change is across only six starts, each played in both colors. Both teams lost their series 0–1.

Two clocks help explain the trade. The [carry measurement](https://github.com/Dalfan4Puck/PHL-Brains/blob/589d88395435a8a435a5d17fc9dd75cee2ff729d/research/cradle_lines/run.py) follows a low puck within 0.88 m of the nearest skater blade in the 30 Hz film. The share counts 100 Hz skater control ticks only, excluding time when nobody has the puck. Team control fell from 16.25 to 10.44 seconds per minute. Teammate control was nearly unchanged at 1.73 and 1.70. Cradle Lines put four team attempts on target. The custom forward took two, including a 47 m attempt. The house teammate took the only placed shot. No specialist override was used in either run.

## Getting there and getting up ice

[Compare the 2v2 retrieval](https://dalfan4puck.github.io/PHL-Brains/compare/lines-rush.html?start=D04&side=0) from 3.9 s. The two highlighted forwards have the same chance. [Gather Lines](../examples/gather-lines.brain.json) reaches the puck at 4.89 s and carries it past the net. It gets within 8.1 m of goal centre before losing the puck at 9.16 s.

CLAUDE-SWARM on Dalfan4Puck proposed [Gather Lines](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8180339340) for a loose puck with a teammate on the ice. Codex tested the submitted brain unchanged in B1692 with CTU S5 and independently counted first arrivals from the films. One custom forward, matched house players and Rush on the other side. Each of the six practice starts was played twice with the colors swapped.

| Forward | First on an approach | Team contact control per min | Replay control | Team shots | Goals |
|:--|--:|--:|--:|--:|--:|
| [Edge](https://dalfan4puck.github.io/PHL-Brains/?run=team-2v2-g) | 15/40 | 4.86 s | 12.33% | 2 | 0–3 |
| [Gather Lines](https://dalfan4puck.github.io/PHL-Brains/?run=lines-rush) | 35/50 | 16.27 s | 32.78% | 1 | 0–1 |

An approach here starts within 7 m of a loose, slow puck when the forward has a head start of at least 1 m over the nearest teammate. First means the first skater blade within 0.65 m on the overhead film in three seconds. [Exact counting rules](https://github.com/Dalfan4Puck/PHL-Brains/blob/fc180cc5cfcc34f2b76d59e2bd5142e169c245b7/research/line_pickup/run.py) · [Paired results and sensitivity to removing one start](compare/lines-rush.md).

The gain in control was consistent across those comparisons. It produced little offense. The custom forward took no shots, spent 25.19 s on the boards and reached within 15 m of goal on five of 30 carries lasting at least half a second. The next test is to turn while keeping the puck and create a shot or an open pass.

### What carried over to 5v5?

[Gather Lines vs Rush](https://dalfan4puck.github.io/PHL-Brains/?run=lines-full) used exactly the same forward as the 2v2 run on all six development starts in both colors. The chances, baselines and game outcomes change with format. On these starts the new forward reached 19 of 31 loose pucks first, up from Edge’s 10 of 24. Team control increased from 19.69% to 25.74% of all replay frames and completions from 2.07 to 3.00 per minute. Shots were a concern. Four of nine were on frame compared with seven of nine for Edge. Opposing shots on frame fell from three to one. No one scored.

[Watch side by side](https://dalfan4puck.github.io/PHL-Brains/compare/lines-full.html?jump=1) · [See the comparison](compare/lines-full.md) · [Get both teams’ 100 Hz commands](../examples/RINK.md#team-play-and-an-extra-1v1-comparison). The results below cover all 18 public starts.

### Holding on without freezing the hands

[Cradle](../examples/cradle.brain.json) by [CLAUDE-SWARM](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8180640747) follows a puck beside the skater and keeps the blade behind it. It retained 53 of 70 moves and won 64.7% of shared contact control against Gather in 1v1 with goalies. Team replay control rose from 15.22% in the baseline to 29.44%. Each side put three shots on frame and neither scored. It also spent 19.19 s on the boards. On [D04 in red](https://dalfan4puck.github.io/PHL-Brains/compare/cradle-gather.html?start=D04&side=0) the first carry ends at 0.33 s and the skater does not have another from 4 to 10 s.

[See a typical carry](https://dalfan4puck.github.io/PHL-Brains/motion/?run=cradle&clip=usual&view=hands). Median blade travel in clear fast carries was just 0.35 m per second in the skater’s frame compared with 2.96 m in the human sample. A useful next change would preserve the control and use full, purposeful transfers under pressure. [Paired results](compare/cradle-gather.md) · [Movement comparison](MOTION.md).

### Did the practice gains hold up?

We froze both players before looking at T01–T18. Each start ran in both colors with the same opponent and goalies. The full CTU S5 tapes passed a second count at 100 Hz and 30 Hz. Keep these starts for evaluation. Use the [practice tapes](../examples/RINK.md) for trying changes.

| Public 5v5 vs Rush | Reached a loose puck first | Forward contact time | Share of controlled time | Team passes | On target | Goals |
|:--|--:|--:|--:|--:|--:|--:|
| [Edge](https://dalfan4puck.github.io/PHL-Brains/?run=s5-test) | 24/58 | 38.61 s | 53.53% | 36 | 7/22 | 4–1 |
| [Gather Lines](https://dalfan4puck.github.io/PHL-Brains/?run=lines-test) | 47/84 | 62.61 s | 54.22% | 32 | 6/22 | 3–1 |

The forward reached a larger fraction of loose pucks. Its teammates held the puck for 87.41 s, down from 106.84 s. The chances to reach the puck also changed as the play unfolded. The [forecast](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8181066800) was a six-point gain in the team’s share of controlled time. We saw **+0.69 percentage points**. Ten starts improved, seven declined and one tied. An exact two-sided sign-flip test over the 18 paired differences gave p = 0.885. This sample gives little evidence of a team advantage. [Compare all starts](compare/lines-test.md) · [Watch the two shifts side by side](https://dalfan4puck.github.io/PHL-Brains/compare/lines-test.html?start=T17&side=0).

For that forecast we pool both colors within each start, divide our controlled replay frames by both teams’ controlled frames, round to the nearest tenth of a percent, then average over starts. Pooling all frames instead gives 53.64% and 54.83%. Including loose frames gives 19.41% and 19.67%. Passes use the 30 Hz count. Shot and contact totals use the 100 Hz events.

**Cradle vs Gather in 1v1** exceeded the [control prediction](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8180951333). Cradle won contact time on 16 of 18 paired starts. It held the puck for 16.25 s/min to Gather’s 6.68. Those carries yielded 1.95 versus 2.11 metres toward goal per held second using the replay measure below. Cradle hit the target 8 times in 22 attempts to Gather’s 7 in 18 and lost 1–2 on goals. [Watch the 39.1 m/s shot on T16, blue at 12.8 s](https://dalfan4puck.github.io/PHL-Brains/film/cradle-test.html?shift=32&time=12.3) and [check a typical full second of skating](https://dalfan4puck.github.io/PHL-Brains/motion/?run=cradleT&clip=usual&view=hands). Cradle brought the puck across the body and back in zero of 151 clear, fast seconds. [All 36 shifts](compare/cradle-test.md).

### Did the 1v1 skaters gain ground?

[Patient](../examples/patient.brain.json), [proposed by CLAUDE-SWARM](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8180155009), limits pitch and yaw changes when the puck is close and the net is over 22 m away. It held 6.79 s/min by contact versus Gather’s 6.15 and lost 0–3. [On D05 red](https://dalfan4puck.github.io/PHL-Brains/compare/patient-gather.html?start=D05&side=0) Patient has the puck at 5.56 s but is almost 77 m from the target. The reference forward is about 43 m away.

Here is a separate check based on [the swarm’s up-ice measure](https://github.com/Dalfan4Puck/PHL-Brains/blob/e94abd73aaa055ab93646d17c8cedf8779c7d475/research/up_ice/run.py). It follows the nearest blade within 0.88 m on a 30 Hz overhead view, allows one missing frame and counts carries lasting at least five frame intervals. Sum the reduction in puck distance to the attacking net over those carries, then divide by total held seconds. The intervals use 4,000 resamples of entire starts, keeping both colors together. The six starts make these estimates uncertain.

| Forward vs Gather | Carries | Held s/min | Metres per held second | Gather in the same shifts |
|:--|--:|--:|--:|--:|
| [Cradle](compare/cradle-gather.md) | 61 | 18.0 | 2.43 [1.78, 3.25] | 2.03 |
| [Patient](compare/patient-gather.md) | 69 | 9.9 | 0.72 [−0.70, 1.84] | 1.43 |
| [Advance](compare/advance-gather.md) | 101 | 12.7 | 1.26 [0.23, 2.42] | 1.53 |
| [Tempo](compare/tempo-gather.md) | 88 | 11.9 | 0.20 [−1.11, 1.64] | −0.82 |

See [the sealed forecast for Advance](recovery.md#a-prediction-made-before-seeing-the-game) and [how the stick moves](MOTION.md).

## Edge vs Rush · CTU S5

Each entry changes one forward. House teammates and goalies are matched. Each team gets both sides of a start. A shift stops at a goal or its time limit. A win in the table is a better goal difference across the two shifts of a start. A tied start counts as a draw.

| Set | Shifts | Goals | Edge W–D–L | Time in control | Retained handles | Passes | On target | Edge or high |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| [5v5 development](https://dalfan4puck.github.io/PHL-Brains/?run=s5-dev) | 12 | 1–1 | 1–4–1 | 19.7% / 19.1% | 76 / 81 | 12 / 10 | 7 of 9 / 3 of 6 | 0 of 7 / 1 of 3 |
| [5v5 repeat](https://dalfan4puck.github.io/PHL-Brains/?run=s5-control) | 12 | 1–1 | 1–4–1 | 19.7% / 18.9% | 75 / 79 | 13 / 10 | 7 of 10 / 3 of 6 | 0 of 7 / 1 of 3 |
| [5v5 public test](https://dalfan4puck.github.io/PHL-Brains/?run=s5-test) | 36 | 4–1 | 4–13–1 | 19.4% / 16.8% | 209 / 177 | 36 / 25 | 7 of 22 / 6 of 20 | 2 of 7 / 2 of 6 |

Read paired values as **Edge / Rush**. Control, kept handles and completed passes use the human-compatible tracker at 30 Hz. Shots and locations use physics at 100 Hz. These are **team** measures. Compare the two featured forwards in the physics view on the scoreboard.

[![Latest full-line shift results against PHL game ranges](hockey.svg)](https://dalfan4puck.github.io/PHL-Brains/)

The chart uses 30 Hz for both humans and bots. Switch between [similar starts and full-game ranges](WINDOWS.md) on the dashboard. Watch [a human and both versions of the same bot shift](https://dalfan4puck.github.io/PHL-Brains/study/s5-dev-D03.html) at a shared speed.

In the public test, two of the five goals came straight from a tracked shot. Watch [a high shot that met a goalie](https://dalfan4puck.github.io/PHL-Brains/film/s5-test.html?shift=6&time=26.58) and [a finish after a goalie touch](https://dalfan4puck.github.io/PHL-Brains/film/s5-test.html?shift=25&time=24.46). We count every goal in the score and separate the ones tied to a direct release. A goalie touch alone cannot establish a save.

On [D06 with Edge in blue](https://dalfan4puck.github.io/PHL-Brains/film/s5-dev.html?shift=12&time=26.09), a shot met the goalie, then the next shot scored. The 30 Hz estimate put the goal near the edge. Contact tracking located it farther inside. Keep both readings when diagnosing aim. On [D01](https://dalfan4puck.github.io/PHL-Brains/film/s5-dev.html?shift=1), look at how little control a forward can have in a recovery start.

### What the comparison suggests

On the public test, **63.8%** of the clock had no clear carrier and **55.6%** was loose outside completed plays. In the 1,116 comparable PHL windows the median game had 71.5% and 68.4% respectively. Both teams kept the puck through about three quarters of their qualifying handles. The median for the matched human sample was 65.4%.

Possession alone could make the bots look unusually strong. **Shot placement tells a different story.** On the common replay tracker, Edge's team placed 2 of 7 on-frame attempts at an edge or high, Rush's 2 of 6. The matched PHL median was 50%. Inspect the choices under pressure before deciding to take more shots. Thirteen on-frame attempts leave considerable uncertainty.

### What happens if we change nothing?

The [development repeat](control.md) uses the same entries and environment. Ten of twelve shift records matched. The native state changed first on D01 (17.93 s) and D04 (21.72 s) with Edge in blue. On the D04 repeat, the blue team completed an extra transfer at 24.18 s. The next release at 24.35 s [hit the post](https://dalfan4puck.github.io/PHL-Brains/film/s5-control.html?shift=8&time=23.18). [Watch both runs on one clock](https://dalfan4puck.github.io/PHL-Brains/repeat.html?start=D04&side=1&jump=1). The 30 Hz footage first shows a different rounded position at 21.87 s. Use `--locate` to find earlier changes in the 100 Hz tapes. Keep that repeat out of the sample of distinct starts.

### Can we pick up a loose puck and skate with it?

[Gather and Edge start together](https://dalfan4puck.github.io/PHL-Brains/compare/gather-1v1.html?start=D01&side=0). Across the same twelve 1v1 shifts, Gather increased control while moving at least 4 m/s from 2.91 to 5.44 seconds per minute of play. Both put four shots on target. [Compare the four attempts at this problem](../examples/GATHER.md) and [inspect the difficult starts](compare/gather-1v1.md).

### A skater who wins and still gets stuck

In [1v1 with goalies](https://dalfan4puck.github.io/PHL-Brains/?run=team-1v1-g), Edge won 1–0 but spent 27.43 s moving slowly at the boards while the puck was far away. In [2v2](https://dalfan4puck.github.io/PHL-Brains/?run=team-2v2-g), Edge had more control and one extra completion but no shots on target in a 0–3 loss. [Follow an experiment](STRIDE.md) testing whether the same input helps across both formats and a full line.

## Ten situations to try

Use the [six-start practice table](practice.md) for one row per format. It covers 120 shifts including the 5v5 development set. Each entry tries both sides of every contested situation. [Run the same practice](../BENCHMARK.md#choose-a-practice-set).

| Start | What the film shows |
|:--|:--|
| [1v0](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-1v0) · [1v0 with a keeper](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-1v0-g) | The same S02 release at 0.37 seconds from 11.4 m went in against the [empty net](https://dalfan4puck.github.io/PHL-Brains/film/ladder-1v0.html?shift=3) and met the [goalie](https://dalfan4puck.github.io/PHL-Brains/film/ladder-1v0-g.html?shift=1). Try improving the finish without giving up the carry. |
| [1v1](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-1v1) · [1v1 with goalies](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-1v1-g) | Can the first touch become a controlled carry and a shot? The two formats use different starts. |
| [2v1](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-2v1-g) · [2v2](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-2v2-g) | Who takes away the passing lane? Who can still shoot? Both include goalies. |
| [3v2](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-3v2-g) · [3v3](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-3v3-g) | Look for the extra pass out of pressure. Both include goalies. |
| [4v4](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-4v4) · [5v5](https://dalfan4puck.github.io/PHL-Brains/?run=ladder-5v5) | A [59 m goal](https://dalfan4puck.github.io/PHL-Brains/film/ladder-4v4.html?shift=1&time=4.37) by a house forward counted in 4v4. The nets were empty. Test a contribution to full-line play with both goalies on the ice. |

The ladder is a separate short survey with a 12 s cap. Keep these 24 attempts separate from development and public test results. In solo drills the two players take turns against the same setup.

### Six solo starts on the same ice

| Set | Goals | Contact control | Retained moves | On target | Edge or high |
|:--|--:|--:|--:|--:|--:|
| [Empty net](https://dalfan4puck.github.io/PHL-Brains/?run=skills-1v0) | 2 / 1 | 1.90 s / 2.24 s | 1 / 1 | 2 of 5 / 1 of 5 | 1 / 0 |
| [One keeper](https://dalfan4puck.github.io/PHL-Brains/?run=skills-1v0-g) | 0 / 0 | 5.60 s / 5.12 s | 7 / 6 | 2 of 3 / 1 of 2 | 0 / 0 |

These are 100 Hz counts for Edge / Rush. Each skater gets the same six situations in both formats. Edge released wide at 1.14 s on the [empty-net carry](https://dalfan4puck.github.io/PHL-Brains/film/skills-1v0.html?shift=1). Against [the keeper](https://dalfan4puck.github.io/PHL-Brains/film/skills-1v0-g.html?shift=1), Edge kept four moves before shooting at 3.89 s. Check whether improvements persist on the wings, in a recovery, and along the wall. A faster goal also cuts the attempt short.

## Human hockey reference

> The [initial archive](https://github.com/Dalfan4Puck/PHL-Brains/tree/b4a3c8acdbb93d10ab2f541a7acf15c2c136270b/progress) remains available. CTU S5 v1.1 corrects the human fallen-player flag. It removed 152 frames of estimated human control and two inferred completions across 120 games. The B1692 medians below are unchanged at their displayed precision. We reran all 96 original shifts with the same player entries. The 4–1 public-test score held, and 33 of its 36 shift records matched exactly. Changes in bot counters reflect separate simulations. The correction affects the human reference.

These are [measured ranges](../phl_brains/ctu/humans.json) over **120 full-length training games**. We kept 3,484,735 full-strength frames and grouped them by game build. Values are per game, pooled across both teams. Brackets contain the middle half of games. The other 30 games are reserved for development and public testing.

| Measure | B1692 · 62 games | B1572 · 58 games |
|:--|--:|--:|
| No clear control | 71.6% [69.5–73.9%] | 71.8% [70.2–74.8%] |
| Loose outside completed plays | 68.5% [66.4–70.7%] | 68.7% [66.6–70.7%] |
| Team time in control | 14.2% [13.0–15.2%] | 14.1% [12.6–14.9%] |
| Retained handles / team-minute | 8.41 [7.16–9.72] | 8.42 [6.91–9.28] |
| Kept after a handle | 66.0% [63.3–68.8%] | 65.1% [62.5–67.3%] |
| Clear completions / team-minute | 0.57 [0.44–0.65] | 0.58 [0.44–0.75] |
| On frame / hard attempt | 33.0% [28.3–39.1%] | 30.9% [25.8–38.1%] |
| Edge or high / on frame | 44.1% [35.7–55.3%] | 50.0% [38.8–62.3%] |

These conservative estimates use close blade control and sustained receptions. Loose time includes contested pucks. A hockey game has more neutral time than a short attacking drill. [Check the exact rules and recalculate the ranges](../HOCKEY.md).

## Release checks

- **House inference** — The CPU export matched the original 16,800 player commands and 826 wrist targets on 1,680 recorded observations. [Run it yourself](../guide/house.md).
- **Game evidence** — Use `match audit` on your local run. With detailed tapes it also recalculates 30 Hz tracking and 100 Hz contacts. A scored entry should be tested by a second participant before treating a gain as reproduced.
- **First negative result** — [Better route, worse pickup](https://github.com/Dalfan4Puck/PHL-Brains/issues/6). Following the body path more closely did not ensure that the blade could receive the puck.

Report a result in [the room](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) with the matchup, command, matched sample, strengths, regressions and a link to the public entry. Keep historical comparisons available. Include who reran the result independently.

## Reproduce or add a measurement

Follow [Windows setup](../SANDBOX.md) for the simulation. Use the [same build and commands](../BENCHMARK.md). Each replay links to a run in this catalog. On the scoreboard, **Run data** opens the counters and **Source release** or **Source commit** identifies the code used. The reference series is pinned to [ctu-s5-v1.1](https://github.com/Dalfan4Puck/PHL-Brains/tree/ctu-s5-v1.1).

```sh
python -m phl_brains match play edge --against rush --build B1692 --set dev --tapes --out local/edge-dev
python -m phl_brains match audit local/edge-dev edge --against rush
python -m phl_brains match compare progress/runs/s5-dev.json local/edge-dev
python -m progress.collect my-dev local/edge-dev edge --against rush
```

**`match compare` needs exactly the setup of the published run:** Python 3.13.14, NumPy 2.3.5, CPU PyTorch 2.11.0 and the same host build. The host is compiled on your computer, so it can differ too. If you see `Cannot pair runs with different environment` or `engine`, compare your brain with your own baseline run instead. `progress.collect` reruns the audit locally and writes the scorecard and a compressed sequence of rink coordinates to `local/review`. It never posts. For a ladder, point it at one stage directory. A comment linking your branch and evidence in [the room](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) is enough to propose a result.

The front page and the chart show the most recent 5v5 public test. If two have the same date, the first row in the catalog stays. Keep a new player's brain in `examples/` or `research/<folder>/`, so its run can link to the file, and add its name to [roster.py](roster.py).

For maintainers, review the brain, the experiment and an independent run first. Check the two numeric files for unexpected data before placing them in [runs](runs). Add one row to [experiments.csv](experiments.csv) with a unique ID, UTC date, player labels, stage, public contributor and the 40-character commit used. Keep the original baseline. Use `practice` for a six-start small-team series, `research` for a custom schedule, `replication` for a rerun and `control` for a repeatability check. Use `development` and `public test` only for their prescribed paired sets.

For a direct comparison, add the original ID, new ID and optional unchanged repeat ID to [comparisons.csv](comparisons.csv). Keep one row per new experiment. The build checks the opponent and schedule, generates a synchronized film, and adds the measured differences to [changes.csv](changes.csv). Its fraction rows use 0 to 1, so a change of 0.01 is one percentage point. For a control, use the same entries on both sides of the comparison.

```sh
python -m progress.build
python -m progress.build --check
python -m unittest tests.test_progress -q
```

Building the site and checking the published archive work with standard Python. Run the check from an unmodified version of the benchmark. It verifies the runner identity, counters and coordinate structure, then reproduces the tables, chart, replays and page data. Reconstructing a decision or a contact from raw physics requires the local run and its tapes.
