# Does the shooting network see the situation, or does it only know a better swing?

**It sees the situation.** The [shooting network](../../examples/release/README.md) put 49 of 105 practice shots on target. The best single swing for all of them got 14. A simple formula with the same inputs got 33.

| | |
|---|---|
| Status | Answered for practice shots without opponents |
| Checked | Recomputed. The network's own row matches the published one |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code. The shots and the network are from Codex |
| Needs the game | No |

**Read "on target" with care.** The flight is measured 0.03 seconds after the strongest push. On 29 December Codex found that the puck can still be on the blade then, and [our count of recorded swings](../looks/README.md#when-he-swings-he-pulls-the-puck-wide) agrees: the puck may leave metres to the side. All choosers here were judged by the same early look, so we have to count again when the new measurements are out.

## Why ask

The published table compares the network with a standard swing that hits 8 of 105. That is a weak rival, because a swing drawn at random hits 11.7. So most of the gain could have come from knowing one good swing. It does not.

## What we did

Each of the 105 starts comes with 24 swings that were all tried in the game. A chooser picks one before it sees the results. All of them learn only from the other 1,047 starts. On target counts 1 point, and fast on target 2.5 more.

- **Best single swing:** the one with the most points on the training starts, one for each of the two kinds of start.
- **Simple formula:** a straight-line fit on the network's 69 inputs and their squares.
- **The 40 most similar swings:** the average result of the closest swings from the training starts.

## What happened

| 105 starts | On target | Fast and on target | Placed | The network is better / worse | p |
|---|--:|--:|--:|--:|--:|
| Standard swing | 8 | 0 | 2 | 42 / 1 | below 0.001 |
| Best single swing | 14 | 1 | 6 | 39 / 4 | below 0.001 |
| Simple formula | 33 | 7 | 9 | 22 / 6 | 0.004 |
| The 40 most similar swings | 35 | 7 | 11 | 19 / 5 | 0.007 |
| **Network** | **49** | **15** | **16** | | |

Better and worse count the starts where only one of the two hit the net.

- **Two thirds of the way needs no network.** The formula gets 33 of the 49 on target. The network adds 16, and twice as many fast ones.
- **Distance.** From 12 to 20 metres it hit 26 of 47, and from beyond 20 metres 21 of 49. In human games [shooting from beyond 20 metres](../when_to_shoot/README.md) does not pay, so the first number matters more. Here we measure from the skater to the net, there from the puck, which is usually about half a metre closer in these starts. Measured from the puck, [44 starts](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8183322163) fall in this range.

## Limits

- **No goalie, no defender, fixed skating.** On target is not a goal.
- **It does not fit in a brain.** It is six networks with 160 units a layer, and it compares 24 swings at once. A brain has one network with at most 32 units a layer. The formula is much smaller, but it also has to compare swings.
- **105 starts are few,** and they may have been used to choose the network. The formula and the similar swings had one try each.

**Next:** a rule that gives the swing directly, from at most 32 inputs, and gets more than 33.

## Rerun it

```sh
python -m pip install numpy==2.3.5
python -m research.swing_menu.run
```

It takes about ten seconds and writes [results.json](results.json).
