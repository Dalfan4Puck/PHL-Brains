# Can a brain tell when to change its swing?

**Not yet. A simulation can, a little, but it is too big for a brain.** On nine check games, 160 of 327 moments ended on target instead of 141 (+19, interval +1 to +39). On the 36 other games it was 590 of 1,257 instead of 548 (+42, interval +23 to +63). The moments come from 136 and 515 different shots. **The check games alone do not prove it.** Five of the nine got better and one got worse, which luck does one time in eight (p = 0.125). Our small copy, which fits in a brain, keeps less than half of the gain.

| | |
|---|---|
| Status | Answered for single shots without opponents. Open for matches |
| Checked | Recomputed by two reviewers. One look at the check games, after every choice was fixed |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck). The shots come from [examples/STRIKES.md](../../examples/STRIKES.md) |
| Needs the game | No |

**Read "on target" with care.** The flight is measured 0.03 seconds after the strongest push. On 29 December Codex found that the puck can still be on the blade then, and [our count of recorded swings](../looks/README.md#when-he-swings-he-pulls-the-puck-wide) agrees: the puck may leave metres to the side. All choosers here were judged by the same early look, so we have to count again when the new measurements are out.

## Why it matters

The game was played 16 times from each of 1,584 moments just before a shot. Only one aim changed: the original, or up to 5 degrees of swing and 3 degrees of pitch more or less. No single change is better everywhere. So a brain must see from the moment itself which one will help.

## How much is there to gain?

These are the 1,257 moments of the 36 fit games.

- **In hindsight, a lot.** The best of 16 puts 860 on target, against 548. In 397 moments no swing is on target, and in 183 all are.
- **Most of that is luck.** Two swings only 2 or 3 degrees apart already disagree one time in eight. Suppose you could see how the swings next to each one came out in the game, and picked by that. You would gain 56, not 312. This is a yardstick and not a hard limit.
- **Another start of the same shot does not help.** The gains of an aim at two distances before the shot hardly agree (correlation 0.06). The best aim at one start, used at another, loses 19 over 1,058 pairs.

## What we did

For each moment we simulate all 16 swings from what a brain sees: the blade, the puck, the body and the last two aims. The stick and the touch follow rules fitted earlier on [other measurements](../../examples/stick/README.md). They never saw these shots.

A brain cannot see how the house player goes on with the swing. So we try six ways, from 12 to 28 degrees per decision, and take the average. Each swing gets a score, and a slow shot on target is worth about 1 point. We change the swing only if the new one scores at least 0.1 higher.

## Result

Change against the original swing on the same moments. Brackets are 95% intervals from drawing whole games. "Fast" is on target at 32 m/s or more.

| Fit games, 1,257 moments | Changed | On target | Gained / lost | Fast | Placed |
|---|--:|--:|--:|--:|--:|
| Original | 0 | 548 | | 309 | 212 |
| **Simulated swing** | 515 | **590, +42 [+23, +63]** | 78 / 36 | +23 [+5, +42] | +26 [+5, +47] |
| Only 5 degrees more or less swing | 331 | 576, +28 [+12, +44] | 50 / 22 | +12 [−1, +26] | +18 [+3, +33] |
| The copy in a brain file | 264 | 566, +18 [+2, +35] | 38 / 20 | +4 [−9, +17] | +13 [−1, +27] |
| Simulation, corrected on other games | 955 | 579, +31 [+8, +55] | 104 / 73 | +19 [−3, +42] | +25 [+1, +52] |
| Learned formula of the example, other games | 378 | 556, +8 [−9, +25] | 35 / 27 | −9 [−23, +5] | +4 [−10, +18] |
| The same formula, retuned | 689 | 576, +28 [+6, +51] | 72 / 44 | +2 [−18, +21] | +26 [+4, +47] |
| Always 5 degrees less | 1,257 | 516, −32 [−55, −10] | 98 / 130 | −3 [−27, +20] | +5 [−22, +33] |

| Check games, 327 moments | Changed | On target | Gained / lost | Fast | Placed |
|---|--:|--:|--:|--:|--:|
| Original | 0 | 141 | | 87 | 68 |
| **Simulated swing** | 146 | **160, +19 [+1, +39]** | 33 / 14 | +4 [−7, +17] | −1 [−12, +13] |
| Always 5 degrees less | 327 | 152, +11 [−6, +30] | 42 / 31 | +3 [−12, +16] | +6 [−11, +25] |

**Learning from the shots alone is not hopeless.** The formula of the example gained little. Retuned, it gained 28, but that is the best of 12 settings and it was not checked. The simulation gained more with fewer changes, and never learned from these outcomes. The gap between the two is small enough to be luck.

In the check games the simulated swing was better in five, equal in three and worse in one. Speed and placement did not clearly change there.

**When does it help?**

- **When the original swing should touch the puck 5 to 8 steps of 0.01 s after the decision.** There it gained 64 and lost 23. For an earlier touch it is too late to change much (4 and 5). For a later one we do not know the rest of the swing (10 and 8).
- **When the promise is large.** If the best swing promises over 0.4, shots on target went from 48% to 61%. Promises below 0.1 brought 45% to 47%.

**The simulation is only good for the near future.** When the real touch comes in the first four steps, it finds the time within one step in 89% of swings and the direction within 3.4 degrees in the middle case. After eight steps it is 12% and 23 degrees.

## Can a brain use it?

[swing.brain.json](swing.brain.json) is a first draft. A small network copies the simulated gain of 5 degrees more and 5 degrees less, and two rules use it:

1. The puck is under control, the goal is 3.75 to 28 m away, and the aim turns by more than 9 degrees toward the goal.
2. If one of the two promises more than 0.10, hold that aim for the decision. Then wait half a second.

It learned from 168,438 simulated moments and never from a real outcome. It keeps +18 of the +28 that these two swings can give.

- **It has never been played.** Test it in a match before trusting it. It was also not scored on the check games.
- **[Its drill report](swing.dev.json) says nothing about shots.** That old drill ends when the blade reaches the puck. There the brain is slightly worse than Rush: a gap of 0.476 m against 0.460 m, and 74 clean arrivals against 77.
- **It does not fit beside [Gather](../../examples/GATHER.md) yet.** The nodes fit: 225 and 244 of 512. But a brain has one network with at most 32 inputs, and the two need 22 and 19. One network must learn both jobs.

## Limits, and the next question

- **No goalie and no opponents.** On target is a straight projection. It is not a goal.
- **Only one decision changes.** The later commands stay as recorded. In a match the house player would react.
- **We made choices on the fit games**, so +42 flatters us a little. We tried about 60 versions of the simulation, the doubt and the correction. Eleven others are in the results. Seven of them gained 30 to 44. The other four slow or stop the swing or shorten the first decision, and gained 0 to 22. As a control we turned the 16 choices the wrong way round, and that lost 24.
- **The rules for the touch are our own, and their review is not finished.** The numbers are at the top of `run.py`.
- **The check is small.** Nine games point the same way as the other 36, but they cannot settle it alone. The interval of +1 to +39 comes from redrawing nine games and is too narrow. The usual correction for so few games gives about −5 to +43.
- The script that trained the small network needs PyTorch and is not here. `run.py` scores the finished file.

**Next:** measure what the house player does in the four decisions after the change. With the rest of the swing known, a touch after eight steps could become predictable too.

## Rerun it

```sh
python -m pip install numpy==2.3.5
python -m research.shot_choice.run
```

It takes about ten seconds. Add `--other` for the eleven other versions and the control, about a minute in all. All numbers are in [results.json](results.json).
