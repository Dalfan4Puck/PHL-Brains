# Can danger judge a match on fewer shifts than goals need?

**Partly.** Danger is the chance that a team scores in the next three seconds, read from where the puck, players and sticks are. A 60/40 split in danger shows after about 260 to 500 shifts for each brain. The same split in goals needs 2,600 to 3,000. But a lead in danger is not yet a lead in goals: over whole human games, one expected goal of lead came with only 0.4 goals of lead [0.0, 0.8]. And 12 or 36 shifts are still too few.

| | |
|---|---|
| Status | Answered for human play. Open for bots |
| Checked | Recomputed. A reviewer rebuilt it from this page and corrected several claims |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code |
| Needs the game | No |

## Why it matters

In human games a goal comes every 3.5 minutes. In 12 shifts that is one or two goals, so luck decides. Chances come more often, and a film shows them.

## What danger looks at

Seven numbers, thirty times a second, for each team: how much of the net the puck can see, its distance, its speed toward the net, how close our nearest blade and theirs are, how many of their skaters are back, and how fast all skaters move toward the net.

A short formula turns them into a chance. We fitted it to 542 five-on-five goals in 120 human games. The replays do not mark goals, so we count shifts that end with the puck entering a net. Danger adds up to the goals of all these games, so we read it as expected goals.

## Does it know a good chance? Yes

We forecast every game from the other games. Brackets are 95% intervals from drawing whole games.

- **It means what it says, except at the top.** When danger said 5.5%, a goal came 5.9% of the time. When it said 16%, it was 16%. When it said 37%, it was 30%.
- **It beats simpler rules.** Compared with always quoting the average, it removes 37% [35%, 38%] of the forecast error (log loss). The puck's place and speed alone remove 30%. The rule "the puck is in the attacking zone" removes 14%.
- **It sees the counterattack.** From 6 to 20 seconds after the puck is in a team's attacking zone, goals run against that team: −1.3 per 100 such moments [−1.8, −0.8]. Danger says −1.2 and the zone rule +0.1.
- **It holds on ten new games.** We looked once, after every choice. They had 55 goals for 45 expected, or 1.2 [0.9, 1.5] for each. That is within chance.

## Does more danger mean more goals? Not at face value

In 28 games one team had at least 60% of the danger, and 64% on average. Those teams scored 60 of the 109 goals, or 55% [47%, 63%]. If a lead is worth 0.4 goals, 60/40 in danger means about 54/46 in goals.

Part of this may be the score, because the trailing team takes 53% [51%, 55%] of the hard shots. Finishing and goaltending may be the rest. We cannot separate them. We added this check last, after seeing the other results.

## How many shifts?

| Measure | 60/40 | Usual gap | Worth of a lead | Link elsewhere |
|---|--:|--:|--:|--:|
| Goals | 2,536 to 2,883 | – | 1 | −0.05 [−0.13, 0.02] |
| **Danger** | **246 to 387** | 366 [213, 1,207] | 0.4 [0.0, 0.8] | −0.06 [−0.12, −0.01] |
| Danger from shots only | 751 to 863 | 1,361 [450, –] | 0.2 [−0.1, 0.4] | −0.11 [−0.17, −0.07] |
| Danger from the zone rule | 126 to 207 | 351 [207, 961] | −0.5 [−1.2, 0.0] | −0.07 [−0.13, −0.02] |
| Time in control | 137 to 266 | 244 [158, 463] | 0.6 [0.1, 1.1] | 0.03 [−0.03, 0.08] |
| Retained handles | 239 to 530 | 178 [124, 301] | 0.4 [0.0, 0.7] | 0.02 [−0.04, 0.08] |
| Completed passes | 868 to 1,076 | 1,192 [416, –] | 0.5 [0.2, 0.7] | 0.08 [0.02, 0.13] |

- **60/40:** two brains play the same opponent. One is even with it and the other gets 60%. This is what each must play to show that in four tries out of five. The two numbers treat every shift as separate, or let one team be on top all game. In simulated matches danger took 258 to 498 and goals 2,638 to 3,000.
- **Usual gap:** what a direct match needs to show the lasting difference between two human teams. A dash means we cannot tell.
- **Worth of a lead:** goals of lead that came with a lead worth one goal, with each measure scaled to add up to all goals.
- **Link elsewhere:** a team's lead against its goals in other stretches of the same game, so the scoring play cannot count twice. 0 is no link.

**A small number in the first column is not enough.** Danger that looks five seconds ahead needs 147 shifts instead of 246, but it tells two human teams apart no sooner. By the usual gap, danger is no better than time in control.

**The last column cannot pick a winner.** One goal is mostly luck, so even a perfect measure would only reach about 0.1. Part of the link for passes is the score: the trailing team makes only 44% of them.

**A direct match** of 36 shifts can show 70/30 in danger. Twelve shifts can only show 94/6.

## Limits

- **It cannot see finishing or goaltending.** If only half of a brain's extra goals come from better positions, it needs four times as many shifts.
- **Bots may score from other places than humans.** In these two sets they scored 7 goals for 5.8 expected, which is too few to check it. About 700 bot shifts should bring 100 goals, enough to test the scale to within 20%.
- **It can be tricked.** A puck parked 5 m in front of the net for 30 seconds earns one expected goal without a shot. Never train on danger alone, and always show goals beside it.
- **We chose on the same 120 games.** We tried more than 300 sets of inputs, seven look-ahead times and six ways to rate shots. The counterattack helped us choose, so that result flatters danger a little.

## Try it

This scores any published 5v5 film and needs only Python. Rounding to centimetres moved no human shift by more than 0.003 expected goals.

```sh
python -m research.danger.danger progress/runs/s5-dev.json.gz
```

| Edge against Rush | Goals | Danger | Gap, 95% |
|---|--:|--:|--:|
| [Development](https://dalfan4puck.github.io/PHL-Brains/?run=s5-dev), 12 shifts | 1–1 | 0.89 to 0.55 | +0.34 [−0.68, +1.35] |
| [Public test](https://dalfan4puck.github.io/PHL-Brains/?run=s5-test), 36 shifts | 4–1 | 2.16 to 2.18 | −0.02 [−1.51, +1.48] |

Edge won the second set 4–1 with about the same chances as Rush. That can be luck, or finishing that danger does not see. Both gaps are far too uncertain to say who is better.

To repeat the study:

```sh
python -m pip install numpy==2.3.5
python -m phl_brains data --pack 1 2 3 4 5 6 7 8 9 10 11 12 13
python -m research.danger.run
```

G113 to G120 in pack 12 are closed for new work now, so please do not run this to choose anything.
