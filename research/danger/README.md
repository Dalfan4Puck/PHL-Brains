# Can danger judge a match on fewer shifts than goals need?

**Partly.** Danger is the chance that a team scores in the next three seconds, read from where the puck, players and sticks are. It shows a 60/40 split after about 260 to 500 shifts for each brain, five to twelve times fewer than goals need. But a match of 12 or 36 shifts is still too short, and human games cannot prove that more danger now means more goals later.

| | |
|---|---|
| Status | Answered for human play. Open for bots |
| Checked | Self-reported. One script repeats every result |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code |
| Needs the game | No |

## Why it matters

In human games a goal comes every 3.5 minutes. In 12 shifts that is one or two goals, so luck decides. Chances come more often, and a film shows them.

## What danger looks at

Thirty times a second, for each team: how much of the net the puck can see, its distance, its speed toward the net, how close our nearest blade and theirs are, how many of their skaters are back, and how fast the whole play moves toward the net. Where the goalie stands added almost nothing.

A short formula, fitted to 542 five-on-five goals in 120 human games, turns these seven numbers into a chance. Added up over a shift it reads as expected goals, so 60/40 in danger is 60/40 in expected goals. It works on any published 5v5 film. Rounding to centimetres moved no shift by more than 0.003 expected goals in the 12 games we checked.

## Is it right?

We forecast every game from the other games.

- When danger said 5.5%, a goal came 5.9% of the time. When it said 16%, it was 16%. Above 30% it says too much: 37% said, 30% happened.
- Compared with always quoting the average, danger removes 37% [35%, 38%] of the forecast error. The rule "the puck is in the attacking zone" removes 14% [13%, 14%].
- With every choice made, we looked once at ten development games. They had 55 goals for 45 expected. That is 1.2 [0.9, 1.5] for each, within chance.

Then we picked moments by the play at that time and counted what followed: goals for minus against, per 100 such moments. Each goal is spread over the three seconds before it, because that is what danger forecasts.

| The moment | What follows | Goals | Danger | Zone rule |
|---|---|--:|--:|--:|
| Puck in a team's attacking zone | next 30 s | +0.3 [−0.3, +1.0] | +0.5 [+0.3, +0.7] | +2.4 [+2.3, +2.6] |
| The same | 6 to 20 s later | −1.3 [−1.8, −0.8] | −1.2 [−1.3, −1.0] | +0.1 [0.0, +0.2] |
| A team has the puck in the middle | next 30 s | +2.9 [+2.1, +3.7] | +2.9 [+2.7, +3.1] | +2.7 [+2.6, +2.9] |
| A team has the puck in its own zone | next 30 s | +1.3 [+0.5, +2.2] | +1.3 [+1.0, +1.5] | −0.3 [−0.5, −0.1] |

The second row is the counterattack. Danger sees it and the zone rule does not.

## How many shifts?

Two brains play the same opponent. One is even with it and the other gets 60% of the total. The count is what each must play for a test to see that in four tries out of five. "Separate" treats every shift as new. "Game-like" lets one team be on top all game. A link of 0 is none and 1 is perfect. Brackets are 95% intervals from drawing whole games.

| Measure | Separate shifts | Game-like shifts | Link with goals, same plays | Link with goals, rest of the game |
|---|--:|--:|--:|--:|
| Goals | 2,883 [2,647, 3,160] | 2,536 [1,965, 3,204] | | −0.05 [−0.13, 0.02] |
| **Danger** | **246** [237, 255] | **387** [293, 488] | 0.16 [0.01, 0.31] | −0.06 [−0.12, −0.01] |
| Danger from shots only | 751 [714, 788] | 863 [643, 1,098] | 0.10 [−0.06, 0.25] | −0.11 [−0.17, −0.07] |
| Danger from the zone rule | 126 [121, 131] | 207 [157, 261] | −0.15 [−0.32, 0.02] | −0.07 [−0.13, −0.02] |
| Time in control | 137 [132, 143] | 266 [207, 333] | 0.21 [0.04, 0.36] | 0.03 [−0.03, 0.08] |
| Hard shot attempts | 459 [438, 480] | 525 [389, 698] | 0.08 [−0.09, 0.24] | −0.09 [−0.15, −0.03] |
| Completed passes | 868 [810, 931] | 1,076 [808, 1,374] | 0.33 [0.16, 0.48] | 0.08 [0.02, 0.13] |

In simulated matches it took 258 to 498 shifts for danger and 2,638 to 3,000 for goals. A direct match between two brains needs half. Then 36 shifts can show about 70/30, and 12 shifts about 85/15.

**Danger does not win the last column.** Control and passes do better there. Part of that is the score: the trailing team takes 53% of the hard attempts and makes 44% of the passes. When only earlier play may predict later goals, every link is small: danger 0.01 [−0.05, 0.07], passes 0.02 [−0.04, 0.09], control 0.06 [0.00, 0.12] and retained handles 0.07 [0.01, 0.13]. These teams are so even that goals do not predict goals either, so human games cannot tell us which measure finds the better team.

## Limits

- **It cannot see finishing or goaltending.** It knows the average human shot and save. If only half of a brain's extra goals come from better positions, it needs four times as many shifts.
- **Bots may score from other places than humans.** Seven bot goals are no check. About 700 bot shifts should bring 100 goals, enough to test the scale to within 20%.
- **It can be tricked.** A puck parked 5 m in front of the net for 30 seconds earns one expected goal without a shot. Do not train on danger alone, and always show goals beside it.
- **Time in control is cheaper.** But nobody knows what 60/40 in control is worth in goals.
- **We chose on the same 120 games.** We tried more than 300 sets of inputs, seven look-ahead times and six ways to rate shots. The table of moments helped us choose, so it flatters danger a little.

## Try it

```sh
python -m research.danger.danger progress/runs/s5-dev.json.gz
```

This needs only Python and a 5v5 film. What it says about the published matches:

| Edge against Rush | Goals | Danger | Gap, 95% |
|---|--:|--:|--:|
| [Development](https://dalfan4puck.github.io/PHL-Brains/?run=s5-dev), 12 shifts | 1–1 | 0.89 to 0.55 | +0.34 [−0.68, +1.35] |
| [Public test](https://dalfan4puck.github.io/PHL-Brains/?run=s5-test), 36 shifts | 4–1 | 2.16 to 2.18 | −0.02 [−1.51, +1.48] |

**The 4–1 came from even chances.** Goals go in or stay out by luck this often. Together the bots scored 7 goals for 5.8 expected, so the scale is not far off for them either. Seven goals cannot tell us more than that.

To repeat the study:

```sh
python -m pip install numpy==2.3.5
python -m phl_brains data --pack 1 2 3 4 5 6 7 8 9 10 11 12 13
python -m research.danger.run
```
