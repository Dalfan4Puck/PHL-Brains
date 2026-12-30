# How many shifts does a claim need?

**Far more than we have for goals, and a reachable number for puck control.** To show that a team went from half of the goals to 60%, each brain needs about 3,000 shifts of 30 seconds. We have 48 from all public starts. The same step in time with the puck needs 130 to 260.

| | |
|---|---|
| Status | Answered for human play. Bots may differ |
| Checked | Recomputed. A reviewer wrote a second simulation and corrected several first drafts |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code |
| Needs the game | No |

## What we did

We measured how much each number jumps around in 120 human training games, cut into 3,440 separate windows of 30 seconds. Then we asked how many shifts it takes to see a change through that noise in four tries out of five.

```sh
python -m pip install numpy==2.3.5
python -m phl_brains data --pack 1 2 3 4 5 6 7 8 9 10 11 12
python -m research.sample_size.run
python -m phl_brains evidence power
```

G113 to G120 in pack 12 are closed for new work now, so please do not run this to choose anything.

The replays have no goal event. We count a shift that ends with the puck entering a net, and find 552 goals in 1,948 minutes. That is one every 3.5 minutes for both teams together.

## Goals

| Your team's share of the goals | Extra goals per 100 shifts | Shifts for each brain |
|--:|--:|--:|
| 55% | 1.3 | 11,900 |
| 60% | 2.6 | 3,000 |
| 70% | 5.3 | 740 |
| 80% | 7.9 | 320 |
| 100% | 13.2 | 110 |

With 12 or 36 shifts, not even a team that scores every goal would usually stand out.

## Everything else

Each row is a step from an even split to 60%. The first number treats every window as separate. The second uses the spread between whole games, where one team can be on top all night. Real matches lie somewhere between.

| Measure | Shifts for each brain |
|---|--:|
| Shots on frame | 1,672 to 2,656 |
| Completed passes | 826 to 1,160 |
| Hard shot attempts | 478 to 648 |
| Retained handles | 226 to 532 |
| Time in control | 130 to 260 |
| Loose time, down 5 points | 82 to 192 |

## Do these measures lead to goals?

**We cannot say so yet.** Over a whole human game, teams with more passes, control and shots on frame do have a better goal difference. But most of that comes from the scoring play itself. Leave out the last few seconds before each goal and only passes keep a clear link.

| Link with goal difference, 120 games | Whole game | Without the last seconds |
|---|--:|--:|
| Completed passes | 0.34 [0.17, 0.48] | 0.25 [0.07, 0.42] |
| Shots on frame | 0.30 [0.16, 0.45] | −0.05 [−0.20, 0.11] |
| Time in control | 0.22 [0.07, 0.37] | 0.09 [−0.06, 0.24] |
| Retained handles | 0.19 [0.03, 0.34] | 0.09 [−0.08, 0.24] |
| Hard shot attempts | 0.10 [−0.06, 0.27] | −0.12 [−0.28, 0.04] |

## Pick one measure first

If nothing changed and you look at six measures, at least one will look "promising" in 27% of 12-shift runs. At least one will look "supported" in 9% of 36-shift runs. So choose one before you play.

## Limits, and the next question

- The noise comes from human games. Bots and hand-picked starts can be calmer or wilder. Nobody has measured that, because each public start has been played once.
- Playing the same start again does not add new evidence about other situations.
- "The last seconds" means whatever was left over after cutting a stretch of play into windows, not an exact time before the goal.

**Next:** find a measure that moves as fast as control and still follows goals outside the scoring play.
