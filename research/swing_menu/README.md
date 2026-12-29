# Does the shooting network see the situation, or does it only know a better swing?

**It sees the situation, but it learned to look too early.** Codex played all 2,520 swings again and followed the puck into the net. The [shooting network](../../examples/release/README.md) scores from 30 of 105 starts, the best single swing from 15 and a swing drawn at random from 13. But two simple methods come close, with 24 and 28. **With a small correction that learned from real goals it scores 55.**

| | |
|---|---|
| Status | Answered for practice shots without opponents. The correction still has to prove itself while skating |
| Checked | Recomputed. The network's own row matches the published one |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code. The shots, the goals and the network are from Codex |
| Needs the game | No |

## Why ask

The published table compares the network with a standard swing. That is a weak rival. So most of the gain could have come from knowing one good swing. It does not.

## What we did

Each of the 105 starts comes with 24 swings that were all tried in the game. A chooser picks one before it sees the results. All of them learn only from the other 1,047 starts. On target counts 1 point, and fast on target 2.5 more.

- **Best single swing:** the one with the most points on the training starts, one for each of the two kinds of start.
- **Simple formula:** a straight-line fit on the network's 69 inputs and their squares.
- **The 40 most similar swings:** the average result of the closest swings from the training starts.

**All of them learned from an early look:** where the puck flies 0.03 seconds after the strongest push. On 29 December Codex found that the puck can still be on the blade then. So it played the 105 starts again until the puck crossed the line. The early look calls 280 of the 2,520 swings on target, and 309 go in. Only 140 are the same.

## What really goes in

| 105 starts | Goals | Hard goals, 32 m/s or more | The network is better / worse | p |
|---|--:|--:|--:|--:|
| Standard swing | 2 | 0 | 28 / 0 | below 0.001 |
| Best single swing | 15 | 5 | 24 / 9 | 0.014 |
| Simple formula | 24 | 11 | 18 / 12 | 0.36 |
| The 40 most similar swings | 28 | 16 | 17 / 15 | 0.86 |
| **Network** | **30** | **13** | | |
| **Network and correction** | **55** | **16** | 7 / 32 | below 0.001 |

Better and worse count the starts where only one of the two scored. In 93 of the 105 starts at least one of the 24 swings goes in.

**The puck stays on the blade, and the network does not know it.** This is the time from the strongest push to the last touch, for all shots and for the picks of the network:

| Time on the blade | All shots | Go in | Hard goals | Picks of the network | It looked on target | Goals |
|:--|--:|--:|--:|--:|--:|--:|
| 0.02 to 0.03 s | 476 | 15% | 3% | 29 | 16 | 16 |
| 0.04 to 0.05 s | 543 | 16% | 4% | 28 | 16 | 10 |
| 0.06 to 0.08 s | 771 | 16% | 8% | 28 | 14 | 3 |
| 0.09 s or more | 174 | 11% | 5% | 9 | 2 | 0 |

**So a long touch is not a bad swing.** It goes in as often as a short one, and more than twice as often hard. It only goes somewhere else than the early look says.

## A small correction nearly doubles the goals

The network says 15 things about each swing: chances, time, speed, direction and height. We keep it as it is. On top we put a straight-line fit on these 15 numbers, their squares and their products, 136 weights in all, and teach it with the real goals. Each start is judged by a fit that learned from the 104 others.

- **55 goals instead of 30,** a gain of 25 [14, 36]. It wins 32 starts and loses 7.
- **The label does most of it.** The same fit taught with the early look gets 41.
- **It needs few starts.** With 20 starts it gets 40 to 53 in five tries, with 40 starts 49 to 57.
- **It is not luck of the method.** With the goals of the starts mixed up it gets 13 to 19.
- **We tried ten recipes on these starts:** three sets of inputs with three strengths each, and one without products. The other three on the 15 numbers got 45 to 56. The six that used the network's 69 inputs got 31 to 47.

## By the early look

This was our first answer. The network had looked far better than the simple methods:

| 105 starts | On target | Fast and on target | Placed | The network is better / worse | p |
|---|--:|--:|--:|--:|--:|
| Standard swing | 8 | 0 | 2 | 42 / 1 | below 0.001 |
| Best single swing | 14 | 1 | 6 | 39 / 4 | below 0.001 |
| Simple formula | 33 | 7 | 9 | 22 / 6 | 0.004 |
| The 40 most similar swings | 35 | 7 | 11 | 19 / 5 | 0.007 |
| **Network** | **49** | **15** | **16** | | |

A swing drawn at random hits 11.7. From 12 to 20 metres the network hit 26 of 47, and from beyond 20 metres 21 of 49. In human games [shooting from beyond 20 metres](../when_to_shoot/README.md) does not pay, so the first number matters more. Here we measure from the skater to the net, there from the puck, which is usually about half a metre closer in these starts. Measured from the puck, [44 starts](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8183322163) fall in this range.

## Limits

- **No goalie, no defender, fixed skating.** An empty net is easier than a game.
- **It does not fit in a brain.** It is six networks with 160 units a layer, and it compares 24 swings at once. A brain has one network with at most 32 units a layer. The formula is much smaller, but it also has to compare swings.
- **105 starts are few,** and they may have been used to choose the network. We chose the recipe of the correction on them too, so it needs new starts.
- **39 of the 2,520 shots had not reached the line** when the recording ended. They count as no goal. None of the network's picks is among them.

**Next:** the same correction for [Drive](../../examples/drive/README.md), which shoots while it skates.

## Rerun it

```sh
python -m pip install numpy==2.3.5
python -m research.swing_menu.goals --fetch
python -m research.swing_menu.run
```

The first script downloads [the goals](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-swing-banks-v1) (0.2 MB) and writes [goals.json](goals.json) in 15 seconds. The second has the early look and writes [results.json](results.json).
