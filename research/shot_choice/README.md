# Can a brain tell when to change its swing?

**Not yet. Our simulation seemed to help, but it scores no more goals than the original swing.** On nine check games it scores from 252 of 327 moments and the original from 255 (−3, interval −11 to +5). A small gain or a small loss is still possible, so that part is not settled. **The gain of 19 shots that we first reported came from an early look at the puck, and that look was wrong.**

| | |
|---|---|
| Status | Answered for this simulation, on single shots without opponents. Open for a chooser that learns from real goals, and for matches |
| Checked | Goals: self-reported, counted after every choice was fixed. Early look: recomputed by two reviewers |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck). The shots come from [examples/STRIKES.md](../../examples/STRIKES.md), the goals from [the flight study](../flight/CHOICES.md) |
| Needs the game | No |

## Why it matters

The game was played 16 times from each of 1,584 moments just before a shot. Only one aim changed: the original, or up to 5 degrees of swing and 3 degrees of pitch more or less. No single change is clearly better. So a brain must see from the moment itself which one will help. The moments come from 45 games. We made every choice on 36 of them, the fit games, and kept nine for the check.

## What we did

For each moment we simulate all 16 swings from what a brain sees: the blade, the puck, the body and the last two aims. The stick and the touch follow rules fitted earlier on [other measurements](../../examples/stick/README.md). They never saw these shots.

A brain cannot see how the house player goes on with the swing. So we try six ways, from 12 to 28 degrees per decision, and take the average. Each swing gets a score, and a slow shot on target is worth about 1 point. We change the swing only if the new one scores at least 0.1 higher.

**First we judged every swing by an early look:** where the puck flies 0.03 seconds after the strongest push. On 29 December Codex found that the puck can still be on the blade then. So it played all 16 swings of the 327 check moments again and followed the puck to the goal line. We left the simulation and every other chooser as they were and counted the goals.

## What really goes in

Changes are against the original swing on the same moments. Gained and lost count the moments where only one of the two scores. Brackets are 95% intervals from drawing whole games. A hard goal leaves the blade at 32 m/s or more.

| Check games, 327 moments | Changed | Goals | Gained / lost | Games better / equal / worse | Hard goals |
|---|--:|--:|--:|--:|--:|
| Original | 0 | 255 | | | 158 |
| **Simulated swing** | 146 | **252, −3 [−11, +5]** | 8 / 11 | 2 / 3 / 4 | 157, −1 [−8, +6] |
| Simulated swing, even for a small promise | 228 | 246, −9 [−17, 0] | 12 / 21 | 1 / 2 / 6 | 149, −9 [−17, 0] |
| Only 5 degrees more or less swing | 91 | 256, +1 [−3, +5] | 3 / 2 | 3 / 4 / 2 | 160, +2 [−2, +7] |
| The copy in a brain file | 66 | 255, 0 [−3, +3] | 1 / 1 | 1 / 7 / 1 | 159, +1 [0, +3] |
| Simulation, corrected on other games | 261 | 254, −1 [−10, +8] | 14 / 15 | 4 / 0 / 5 | 162, +4 [−5, +13] |
| Learned formula of the example | 79 | 251, −4 [−11, +3] | 4 / 8 | 3 / 2 / 4 | 155, −3 [−9, +2] |
| The same formula, retuned | 153 | 259, +4 [−7, +15] | 15 / 11 | 5 / 0 / 4 | 160, +2 [−7, +11] |
| Always 5 degrees less | 327 | 251, −4 [−14, +6] | 17 / 21 | 3 / 1 / 5 | 157, −1 [−12, +10] |
| Always 5 degrees more | 327 | 240, −15 [−29, −2] | 18 / 33 | 1 / 2 / 6 | 116, −42 [−58, −27] |
| Always the main aim, with a jump | 327 | 244, −11 [−23, 0] | 15 / 26 | 2 / 1 / 6 | 136, −22 [−35, −9] |

- **Does the simulated swing still help? We see no gain.** It wins 8 goals and loses 11. Hard goals hardly change, 157 instead of 158. Even its biggest promises do not hold: there the original scores 30 of 33 and the new swing 28.
- **No other chooser is clearly better.** The retuned formula has the most goals, 259, but its interval includes zero. The corrected simulation and both formulas learned from the early look at the fit games, not from goals. Eleven other versions of the simulation score 249 to 258, and a control that turns every choice the wrong way round scores 247.
- **More swing makes it worse.** 5 degrees more every time gives 116 hard goals instead of 158, and fewer in all nine games.
- **So does the jump.** The original slides to its aim. The 15 other swings jump there at once. The main aim with a jump gives 136 hard goals instead of 158, so every change starts with a handicap.
- **The original is hard to beat.** The net is empty and it already scores 255 times. In 299 moments at least one of the 16 swings scores, so a perfect chooser could win only 44 more. In 159 moments all 16 go in, and in 28 none. A change drawn at random scores 246.
- **One small plus, maybe luck.** With only 5 degrees more or less, 100 goals land in the outer or upper third of the net instead of 96 (+4 [+1, +7]). We looked at three numbers for each of ten choosers, so one can easily look good.

## Why the early look was wrong

**It comes before the swing is over.** The puck still flies to one side then, and the blade brings it round to the net. The last two columns say where the middle shot goes, measured from the middle of the net. Minus is the side the swing comes from. The post is at 1.7 m.

| Strongest push to last touch | Swings | Looked on target | Go in | Place by the early look | Place at the goal line |
|:--|--:|--:|--:|--:|--:|
| 0 to 0.01 s | 499 | 71% | 78% | 0.2 m | 0.2 m |
| 0.02 to 0.03 s | 948 | 67% | 77% | 0.4 m | 0.4 m |
| 0.04 to 0.05 s | 893 | 65% | 71% | −0.9 m | 0.0 m |
| 0.06 to 0.08 s | 1,652 | 25% | 79% | −2.9 m | 0.2 m |
| 0.09 s or more | 1,206 | 4% | 73% | −5.0 m | 0.6 m |

- **More than half of the swings keep the puck on the blade for another 0.06 seconds or more.** They go in about as often as the others, but the early look calls most of them wide.
- **The early look calls 2,040 of the 5,232 swings on target, and 3,946 go in.** Only 1,823 are the same. Look and goal agree on 55% of the swings.
- **The shots we seemed to win were goals anyway.** By the early look the simulated swing won 33 shots. The original swing had scored on 28 of them.
- **The simulation makes the same mistake.** It reads its own puck 0.03 seconds after the strongest push. So it looks for swings that are good at that moment, not for goals. Its scores agree a little with the early look (0.17, where 1 is perfect) and not at all with the goals (0.01).
- **Even in hindsight the early look is a poor guide.** Whoever takes the best of the 16 swings by it gets 258 goals. More of them are well placed, 120 instead of 96.

## What we tried after we had seen the goals

**Six more tries, and none beats the original.** A gain here would have needed new games to prove it.

- **Read the simulated puck after its last push:** 252 goals.
- **Teach the three learned choosers with real goals** from the eight other check games: 246, 250 and 251.
- **Tell the simulation the rest of the swing,** which no player can know: 248. If it also reads the puck after the last push: 255. This was our old next question, and [Codex has measured the rest of the swing](../../examples/STRIKES.md#what-did-the-stick-do-after-this-decision) since.

**So a later look alone does not save the simulation.** Even when it knows the whole swing, it cannot tell which of the 16 goes in.

## Can a brain use it?

[swing.brain.json](swing.brain.json) is a small copy of the simulation. **On the check games it changes 66 of the 327 swings, wins one goal and loses one.** So it is not worth using yet.

- **How it works.** The puck is under control, the goal is 3.75 to 28 m away, and the aim turns by more than 9 degrees toward the goal. If 5 degrees more or 5 less promises more than 0.10, it holds that aim for one decision and then waits half a second. It learned from 168,438 simulated moments and never from a real outcome.
- **It has never been played** in a match. The script that trained it needs PyTorch and is not here.
- **[Its drill report](swing.dev.json) says nothing about shots.** That old drill ends when the blade reaches the puck. There the brain is slightly worse than Rush: a gap of 0.476 m against 0.460 m, and 74 clean arrivals against 77.

## By the early look

**This was our first answer. Do not choose a swing by these numbers.** We keep them because nobody has measured the goals of the fit games. By this look 160 of 327 check moments ended on target instead of 141, and 590 of 1,257 fit moments instead of 548. "Fast" is on target at 32 m/s or more, and "placed" is in the outer or upper third of the net.

| Fit games, 1,257 moments, early look | Changed | On target | Gained / lost | Fast | Placed |
|---|--:|--:|--:|--:|--:|
| Original | 0 | 548 | | 309 | 212 |
| **Simulated swing** | 515 | **590, +42 [+23, +63]** | 78 / 36 | +23 [+5, +42] | +26 [+5, +47] |
| Only 5 degrees more or less swing | 331 | 576, +28 [+12, +44] | 50 / 22 | +12 [−1, +26] | +18 [+3, +33] |
| The copy in a brain file | 264 | 566, +18 [+2, +35] | 38 / 20 | +4 [−9, +17] | +13 [−1, +27] |
| Simulation, corrected on other games | 955 | 579, +31 [+8, +55] | 104 / 73 | +19 [−3, +42] | +25 [+1, +52] |
| Learned formula of the example, other games | 378 | 556, +8 [−9, +25] | 35 / 27 | −9 [−23, +5] | +4 [−10, +18] |
| The same formula, retuned | 689 | 576, +28 [+6, +51] | 72 / 44 | +2 [−18, +21] | +26 [+4, +47] |
| Always 5 degrees less | 1,257 | 516, −32 [−55, −10] | 98 / 130 | −3 [−27, +20] | +5 [−22, +33] |

| Check games, 327 moments, early look | Changed | On target | Gained / lost | Fast | Placed |
|---|--:|--:|--:|--:|--:|
| Original | 0 | 141 | | 87 | 68 |
| **Simulated swing** | 146 | **160, +19 [+1, +39]** | 33 / 14 | +4 [−7, +17] | −1 [−12, +13] |
| Always 5 degrees less | 327 | 152, +11 [−6, +30] | 42 / 31 | +3 [−12, +16] | +6 [−11, +25] |

**The simulation is only good for the near future.** When the real touch comes in the first four steps of 0.01 s, it finds the time within one step in 89% of swings and the early direction within 3.4 degrees in the middle case. After eight steps it is 12% and 23 degrees.

## Limits, and the next question

- **No goalie and no opponents.** Three of four swings go into an empty net, so there is little to win here. Against a goalie speed and place count more.
- **The check is small.** It has nine games and 136 different shots. The interval of −11 to +5 comes from redrawing nine games and is too narrow. The usual correction for so few games gives about −13 to +7.
- **The goals come from playing the same swings a second time.** All 5,232 have a clear end, and the early look came out the same in all but 13.
- **We have now seen these goals.** The next idea needs goals from other games.
- **Only one decision changes.** The later commands stay as recorded. In a match the house player would react.
- **We chose everything by the early look.** We tried about 60 versions of the simulation, the doubt and the correction on the fit games.
- **The rules for the touch are our own, and their review is not finished.** The numbers are at the top of `run.py`.

**Next:** follow the 1,257 fit moments to the goal line too. This needs the game, and the script is there: `python -m research.flight.bank --choices 16 --split train --fetch --play local/fit-goals`. Then a chooser can learn from many real goals. [Another shooter](../swing_menu/README.md#a-small-correction-nearly-doubles-the-goals) nearly doubled its goals that way. After that, try a menu whose swings slide to their aim like the original.

## Rerun it

```sh
python -m pip install numpy==2.3.5
python -m research.shot_choice.goals --fetch
python -m research.shot_choice.run
```

The first script downloads [the goals](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-swing-banks-v1) (0.5 MB) and writes [goals.json](goals.json) in half a minute. The second has the early look and writes [results.json](results.json) in ten seconds. Add `--other` for the eleven other versions and a control, about a minute in all.
