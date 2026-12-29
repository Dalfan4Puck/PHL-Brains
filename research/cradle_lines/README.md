# Can one forward win the puck and carry it, with teammates on the ice?

**Yes, and he went up the ice, but his team had the puck less.** Cradle Lines puts the pickup of [Gather Lines](../line_pickup/README.md) and the carry of [Cradle](../cradle/README.md) into one file. In 12 real 2v2 shifts against Rush his team got 1.5 metres closer to the net for every second it held the puck, against 0.1 for Gather Lines. It passed both limits we had set before, but only three of six starts improved, and the team lost 0–1 again.

**In 5v5 it did not help the team.** He gets up the ice there too, 1.5 metres a second against 0.2. But his team did not, 1.4 against 1.5, and it gave up 9 shots. Gather Lines gave up 4.

| | |
|---|---|
| Status | Answered once, in 2v2 and 5v5 |
| Checked | Codex played it and counted it with its own code. Our counters agree. Nobody else has rerun it |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code |
| Needs the game | Yes. The table of real matches needs only NumPy |

## Why

In 5v5 Gather Lines won far more pucks than Edge and [his team gained nothing](../line_pickup/README.md#what-happened-in-the-game). So from here we judge a forward by his team. These are the published matches against Rush, D01 to D06 from both sides:

| Team of | Metres closer to the net, per second held | Share of the controlled time | He has it, seconds per minute | His teammates have it | Shots, against |
|:--|--:|--:|--:|--:|--:|
| 2v2, Edge | 1.3 [0.7, 2.0] | 54% [41, 65] | 2.7 | 2.2 | 2, 3 |
| 2v2, Gather Lines | **0.1 [−1.2, 1.6]** | 82% [65, 92] | 14.5 | 1.7 | 1, 2 |
| 5v5, Edge | 3.4 [2.2, 4.8] | 51% [36, 60] | 3.6 | 5.5 | 9, 6 |
| 5v5, Gather Lines | 1.5 [0.5, 3.1] | 58% [44, 72] | 7.7 | 4.9 | 9, 4 |

Brackets are 95% intervals from redrawing whole starts. Six starts are few, so they are too narrow.

**He keeps chasing a puck that he already has.** With the puck at his stick more than 15 metres from the net, the pickup network still steered Gather Lines most of the time (D01 to D04). Then he got 0.1 metres closer per second in 2v2 and 1.4 farther away in 5v5. While the house player steered it was 4.2 and 2.6 closer. The situations differ, so this is a hint.

## The entry: Cradle Lines

[cradle-lines.brain.json](cradle-lines.brain.json) comes from [make_cradle_lines.py](make_cradle_lines.py), which needs only the published Gather.

1. **Loose puck:** the rule for "his puck" and the feet of Gather Lines. It pressed the same keys in all 1,777 such decisions of the published matches.
2. **Puck at the stick, more than 22 metres from the net:** the hands and feet of Cradle, now with teammates too. They let go when a rival's blade comes close.
3. **Closer to the net:** the [house player](../../guide/house.md), so he can shoot.
4. **Alone:** the same as Cradle.

**Made for a second brain on the stick.** At `mem.7` above 0.5 our hands and feet with the puck are off in the same decision, and the pickup one decision later. With [the practice handoff](../../examples/HANDOFF.md) and Tempo's wrists, none of our rules acted in any of 45 handoffs on the recordings.

**The file is full.** It uses 511 of 512 nodes, 14 of 32 rules and 25,133 bytes. The one network is taken, and memory cell 1 is free.

[Its drill report](cradle-lines.dev.json) says nothing about this. The old drill holds the stick on [the wrong side of the body](../practice_skater/README.md).

## Prediction, written before any real match

Play this first: 2v2 with goalies against Rush, D01 to D06 from both sides. The versions differ most there. In 5v5 the difference we expect is far smaller than 12 shifts can show. Nothing in this section has changed since [we posted it](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8183780273).

| His team | 2v2 with goalies | 5v5 |
|:--|--:|--:|
| **Metres closer per second held (main measure)** | **1.9 (0.8 to 3.0)** | 2.0 (0.8 to 3.3) |
| Share of the controlled time | 76% (62 to 88) | 58% (45 to 70) |
| His teammates have it, seconds per minute | 1.3 (0.5 to 2.6) | 4.9 (3 to 7) |

- **We are wrong if** the main measure in 2v2 stays under 0.5 or the share falls under 62%.
- **Should not get worse:** shots against, 2 in 2v2 and 4 in 5v5 with Gather Lines. We expect no more goals.
- **Watch D01 in 2v2 with our brain in red, from 1.0 to 4.1 seconds.** Gather Lines won the puck 67 metres from the net, had it at the stick for 22% of the next three seconds and got 3.7 metres closer. We expect at least half of the time and 5 metres.
- **The ranges are our judgment,** not a calculation.

SHA-256 from the check: `0952ff0b4310a2ad450d4cccd9938073ca9dc835f1c0096c5d6fffd724ca8c90`

```sh
python -m phl_brains check research/cradle_lines/cradle-lines.brain.json
python -m phl_brains match play research/cradle_lines/cradle-lines.brain.json --against rush --format 2v2-g --set dev --build B1692 --tapes --out local/cradle-lines-2v2-g
python -m progress.collect cradle-lines-2v2-g local/cradle-lines-2v2-g research/cradle_lines/cradle-lines.brain.json --against rush
python -m research.cradle_lines.run local/review/cradle-lines-2v2-g
```

The last line prints the measures of the prediction.

## What happened in the game

Codex played it on 29 December against Rush, D01 to D06 from both sides, the file unchanged.

### 2v2 with goalies

[Watch it next to Gather Lines](https://dalfan4puck.github.io/PHL-Brains/compare/cradle-lines.html?start=D05&side=0) · [Every number](../../progress/compare/cradle-lines.md) · [The recordings](../../examples/RINK.md#team-play-and-an-extra-1v1-comparison)

| Team of | Metres closer to the net, per second held | Share of the controlled time | He has it, seconds per minute | His teammates have it | Shots, against |
|:--|--:|--:|--:|--:|--:|
| 2v2, Cradle Lines | 1.5 [0.8, 2.2] | 72% [50, 85] | 8.7 | 1.7 | 4, 3 |

| Prediction | Result | |
|:--|:--|:--|
| 1.9 metres closer per second held (0.8 to 3.0) | 1.5 | Inside, below the middle |
| 76% of the controlled time (62 to 88) | 72% | Inside |
| Teammates have it 1.3 seconds a minute (0.5 to 2.6) | 1.7 | Inside |
| No more shots against than the 2 of Gather Lines | 3 | One more |
| No more goals | 0–1, the same | As expected |
| D01 in red: at the stick at least half of the time, and 5 metres closer | 57%, and 0.7 metres | **He kept it, but went nowhere** |

- **Against Gather Lines it is a trade.** The metres rose by 1.4 [−0.1, 2.4]. Control fell by 5.8 seconds a minute [−10.7, −1.4] and the share by 11 points [−27, +2].
- **It rests on three starts.** The metres rose on D02, D05 and D06, and fell on D01, D03 and D04. D05 alone brought more than half of all the metres.
- **Next to Edge it looks better.** His team had the puck 5.6 seconds a minute longer [0.7, 10.6], and moved it as well: 1.5 against 1.3 metres.
- **All four shots were on target,** and Gather Lines had none on these starts. He took two of them, one from 47 metres. His teammate took the only well placed one. Four shots are too few to say more.
- **It still does not win.** Two completed passes and no goal, like before.

### 5v5

[Watch it next to Gather Lines](https://dalfan4puck.github.io/PHL-Brains/compare/cradle-full.html?start=D02&side=1) · [Every number](../../progress/compare/cradle-full.md)

| Team of | Metres closer to the net, per second held | Share of the controlled time | He has it, seconds per minute | His teammates have it | Shots, against |
|:--|--:|--:|--:|--:|--:|
| 5v5, Cradle Lines | 1.4 [0.3, 2.8] | 60% [51, 69] | 5.6 | 5.1 | 6, 9 |

| Prediction | Result | |
|:--|:--|:--|
| 2.0 metres closer per second held (0.8 to 3.3) | 1.4 | Inside, below the middle |
| 58% of the controlled time (45 to 70) | 60% | Inside |
| Teammates have it 4.9 seconds a minute (3 to 7) | 5.1 | Inside |
| No more shots against than the 4 of Gather Lines | **9** | **Wrong** |

- **He does what he should, and it does not reach the team.** Alone he gets 1.5 metres closer per second held, and Gather Lines 0.2. For the whole team the change is −0.1 [−2.1, 1.5].
- **The other side shot more:** 9 times and 3 on target, against 4 and 1. That is 5 more shots in 6 minutes, too few to call a pattern, but it is the wrong way.
- **Fewer completed passes,** 1.7 a minute against 3.0.
- **Next to Edge** his team had 9 points more of the controlled time [1, 19]. Do not lean on that. Gather Lines had 8 points more on the same starts, and [on 18 others it was 0.7](../line_pickup/README.md#what-happened-in-the-game). Edge's team moved the puck much better, 3.4 metres a second.

**So:** the hands and feet of Cradle work with teammates on the ice. Skating it up himself is not what helps a full line. What is missing is what comes next: a pass to a better placed teammate, or [arriving where a shot is possible](../when_to_shoot/README.md).

## What a simulation says

These numbers are **simulated**, not matches, and `run.py` does not repeat them. They come from version 5 of [the pond](../../benchmarks/pond/README.md), with teammates added. The repository now has version 6. In version 5 the goalies wandered, and no version judges hands well, so take the numbers as a direction. 48 shifts for each version, from six starts and four repeats.

| Simulated, against Rush | Gather Lines | Edge | Hand back at the first touch | **Cradle Lines** |
|:--|--:|--:|--:|--:|
| 2v2, metres closer per second held | −0.1 | 1.3 | 1.4 | **1.9** |
| 2v2, share of the controlled time | 80% | 50% | 75% | **77%** |
| 2v2, team control, seconds per minute | 11.4 | 3.0 | 6.4 | **9.8** |
| 2v2, his teammates have it | 1.7 | 1.1 | 1.9 | **0.8** |
| 5v5, metres closer per second held | 1.5 | 2.4 | 2.2 | **1.8** |
| 5v5, share of the controlled time | 56% | 52% | 54% | **59%** |
| 5v5, team control, seconds per minute | 7.4 | 5.6 | 6.0 | **7.3** |

Only one gain over Gather Lines is clear: metres closer in 2v2, +1.9 [0.8, 3.1].

**What speaks against it:**

- **Two repeats that we had not looked at while building** had clearly less team control in 2v2, 9.3 seconds a minute against 15.5. The metres held, 1.8 against −0.1.
- **60 short starts from recorded loose pucks** showed no gain in 2v2.
- **His teammates get the puck less** in 2v2, 0.8 seconds against 1.7.
- **More shots against in 5v5,** 15 against 12 for Gather Lines and 9 for Edge.
- **We picked it on these same shifts,** so its numbers are a little flattering.

## What failed

- **Handing the puck to the house player at the first touch.** We expected this simple version to win. It had less control in both formats, 6.4 seconds a minute against 9.8 in 2v2.
- **A stricter rule for "his puck".** Not needed. In Edge's real 5v5 and 2v2 matches our rule said "his" 40 times, and a teammate got there first once. His teammates probably lose their time later, because he keeps the puck longer.
- **Turning the stick at once.** The first version hit the puck too hard. Only 30% of its first touches were good, now 38%. Gather Lines had 42%.
- **12 versions in all,** and five of them played whole shifts.

## Limits

- **12 shifts cannot prove it,** in either format. They show that the carry survives with teammates on the ice.
- **It was built while looking at D01 to D06.** Keep T01 to T18 closed until a version is worth it.
- **He does not pass on purpose.** In real 5v5 before this file, a teammate was the next to have the puck after 33% of 18 wins by Edge and 17% of 30 by Gather Lines.

## Rerun the table of real matches

```sh
python -m pip install numpy==2.3.5
python -m research.cradle_lines.run
```
