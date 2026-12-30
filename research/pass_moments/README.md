# When is a pass worth it, and can a small part say so?

**In people's games a pass pays in our own half and costs something near their net. A small part that sees only the senses picks the moment and the mate about five times better than luck, on games that nobody had read. In play it wins nothing: in our rink one begun pass in four comes to the mate, and in free play it hardly ever passes.**

| | |
|---|---|
| Status | The part is ready, [`research/brain/passer.py`](../brain/passer.py). It brings no gain in play |
| Checked | Self-reported |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code |
| Needs the game | No |

## Before the run

- **Prediction**, posted in [issue 16](https://github.com/Dalfan4Puck/PHL-Brains/issues/16) before the closed games were opened: 4.0 times luck [3.3, 4.8].
- **Main measure.** A die is thrown by the chance that the part gives. A hit is a pass to this mate that really begins within half a second. Luck is the share of all moments and mates for which that holds.
- **What came.** 8% against 1.8%, 4.7 times: right. My forecasts for the rink were wrong, see there.

## What a pass brings

The place of the puck has a worth in goals, for us minus against, fitted on people's games. The table says how it changed in three seconds, in goals per hundred, and a goal counts as a goal. Kept is every other moment with a mate on the ice. Brackets are 90% intervals from drawing whole games.

People, 84 open games: 5,483 passes, 47.5% [46.1, 49.0] arrive.

| From their net | Passes | Ours after 3 s | Shot within 5 s | Worth | Kept: ours | Shot | Worth |
|---|--:|--:|--:|--:|--:|--:|--:|
| 0 to 12 m | 444 | 47% [43, 51] | 10% [8, 13] | −2.9 [−5.1, −0.6] | 56% [54, 58] | 17% [15, 19] | −1.1 [−2.2, +0.0] |
| 12 to 20 m | 689 | 54% [51, 57] | 13% [10, 15] | −1.4 [−2.6, −0.3] | 61% [60, 63] | 28% [27, 30] | +1.0 [+0.0, +2.0] |
| 20 to 40 m | 1,577 | 61% [58, 63] | 11% [10, 12] | −0.9 [−1.5, −0.3] | 66% [65, 67] | 20% [19, 21] | +0.1 [−0.2, +0.5] |
| 40 to 60 m | 1,297 | 72% [70, 73] | 6% [5, 7] | +2.4 [+1.9, +3.0] | 80% [79, 80] | 6% [6, 7] | +0.9 [+0.7, +1.0] |
| 60 to 120 m | 1,476 | 74% [72, 76] | 2% [2, 3] | +2.2 [+1.8, +2.6] | 85% [84, 86] | 1% [0, 1] | +0.3 [+0.1, +0.4] |

The house player, 187 shifts from 2v1 to 5v5 with his own log: 279 passes, 71.3% [65.6, 77.0] of those that leave arrive.

| From their net | Passes | Ours after 3 s | Shot within 5 s | Worth | Kept: ours | Shot | Worth |
|---|--:|--:|--:|--:|--:|--:|--:|
| 20 to 40 m | 71 | 62% [54, 72] | 11% [4, 19] | −1.4 [−3.3, +0.6] | 60% [53, 67] | 21% [14, 29] | −4.4 [−5.7, −3.2] |
| 40 to 60 m | 51 | 73% [62, 83] | 0% [0, 0] | +1.9 [−0.0, +3.9] | 65% [59, 70] | 4% [2, 7] | −1.6 [−2.3, −0.9] |
| 60 to 120 m | 128 | 81% [74, 88] | 0% [0, 0] | +0.6 [−0.4, +1.6] | 80% [74, 84] | 0% [0, 0] | −1.2 [−2.1, −0.5] |

- **Worth copying:** passes from 40 m on, out of our half. People gain 2.4 goals per hundred there, and 0.9 when they keep the puck.
- **Not worth copying:** the usual pass within 20 m of their net. From 12 to 20 m people lose 1.4 with it and win 1.0 when they keep the puck.
- **The house player's passes move the puck, they do not make shots.** None of his 179 passes from 40 m on was followed by a shot of ours within five seconds.

These are passes that somebody chose. Who passes under pressure starts from a worse moment, so the difference is not the effect of a pass.

## What it must see

Taught again without one group of numbers. Times luck, to this mate.

| Without | People | House player |
|---|--:|--:|
| nothing | 3.2 | 4.6 |
| speed and side of the mate | 2.7 | 2.8 |
| distance of the mate | 3.2 | 3.4 |
| the place on the rink | 3.2 | 3.6 |
| rivals at the man with the puck | 3.1 | 3.9 |
| his own puck and body | 2.6 | 4.2 |
| room at the mate | 3.3 | 4.3 |
| the free lane | 3.1 | 4.7 |

**How the mate moves says most.** The free lane adds nothing here, because the first of the two nets, which says whether a pass arrives, knows it already.

## The part

Two small nets with 16,559 numbers. In: the four rows of senses of our side. Out, for whoever has the puck: the chance to pass now, the mate, the point, the speed, and what the pass is worth. It passes about once in three seconds of puck, like the house player, and never where it says that keeping is better.

| Moments that it had not seen | A pass to this mate | Luck | Times | The passes that it likes brought more by |
|---|--:|--:|--:|--:|
| G096 to G104, one look | 8% | 1.8% | 4.7 | +3.4 [+0.6, +6.5] |
| G105 to G112, afterwards | 8.5% | 1.7% | 5.0 | +2.1 [+0.6, +3.2] |
| The house player from start D06 | 35% | 7.9% | 4.4 |  |

**It was too sure that a pass arrives.** It names the best of six speeds, and the best looks better than it is: it said 52%, and 39 to 47% was true in three groups of unseen games. Now the number is lowered by what 906 passes of G090 to G104 showed. On G105 to G112 it then says 42% and 47% is true, on the house player's tapes 64% and 67%. The chance and the worth of a pass are not touched by this.

A second version also learned from goals on the tapes and from strokes that failed. It was not better on G105 to G112 (4.8 times, 1.4 [0.2, 2.7] more), so the first one stays.

## In our rink

120 moments of G090 to G095, five a side, five seconds each. Our brain of loop 2 in our four seats, the house player as the rival. Every moment is played twice and alike until then: one pass at once, or none. 60 moments are drawn by the part, 60 by lot with a mate by lot. Our brain has no stroke for a pass, so another hand makes it: the house player's launch model picks a swing, or a small net that learned from it which of 128 of his real pass swings fits. It gets 69% of the best of them on moments that it had not seen.

| Stroke | Moments | Begun | Left as a pass | Came to the mate | Beside the wish | Worth after 3 s, pass minus none |
|---|---|--:|--:|--:|--:|--:|
| his launch model, feet as they were | by the part | 35 | 20 | 11 | 11° | +1.3 [−1.2, +3.8] |
| his launch model, feet as they were | by lot | 29 | 15 | 5 | 10° | −0.5 [−3.7, +2.7] |
| the same, feet held (a third of the moments) | by the part | 15 | 8 | 3 | 24° | −3.1 [−5.8, −0.6] |
| the same, feet held (a third of the moments) | by lot | 13 | 10 | 3 | 10° | +0.5 [−2.5, +3.9] |
| the same, and its spread counted | by the part | 43 | 35 | 12 | 8° | +2.0 [−1.7, +7.1] |
| the same, and its spread counted | by lot | 35 | 26 | 8 | 9° | +0.7 [−1.6, +3.1] |
| a small net, from the senses alone | by the part | 43 | 28 | 9 | 12° | −0.2 [−2.6, +2.5] |
| as in the third, and the mate comes | by the part | 42 | 33 | 14 | 8° | +0.1 [−1.3, +1.6] |

- **No gain is shown with any stroke, neither by the part nor against the lot.** A pass that came to the mate was worth +1.6 goals per hundred after three seconds, one that did not nothing. Only 65 of 255 came.
- **Straight is not enough.** Of 255 begun passes 142 left within 12 degrees of the wish and faster than 7 m/s. 68 of these came to the mate, of the other 113 only 13.
- **A mate who comes helps little.** In the last row a rule steers his feet to the first place on the puck's way that he can reach: 14 of 42 instead of 12 of 43. I had said before that under 35% the rival is the problem and not the mate.
- **This rink is harder than the game.** In the same moments 4 of the house player's own 15 passes arrived. In the game it is 71% of those that leave.
- My forecasts for the part's passes were too high: 50%, 45%, 28% and 42% should come to the mate with the four strokes and the coming mate. It was 31%, 28%, 21% and 33%.

**In free play it passes hardly ever.** 27 starts from 2v1 to 5v5 with the puck on our stick, ten seconds each, the part with its own die and the stroke from the senses alone: 3 passes began, I had expected 20, and none came to the mate. Our time with the puck was 46.9 seconds with it and 49.0 without, shots 0 and 0. **So our brain gets no passes of its own this way.**

## One failure to look at

The first net for "does it arrive" learned the 84 games by heart: on new games it was 22% worse than saying the average every time. Now it has 24 cells, half of them dropped at every step, and every game is judged by a net that has not seen it. It is 7% better than the average on G090 to G095.

## Repeat it

```sh
python -m research.pass_moments.rows people people.npz 1-84          # replay packs, research/replays.py fetches them. Half an hour
python -m research.pass_moments.rows people choose.npz 90-95
python -m research.pass_moments.logs TAPES local/logs                 # the house player's own log for link and stock, an hour
python -m research.pass_moments.rows tapes tapes.npz team-2v2-g s5-dev lines-rush lines-full stride-2v2 stride-dev cradle-lines \
    cradle-full link-pair link-team link-lanes link-feet link-switch stock-2v1 stock-2v2 stock-3v1 stock-3v2 stock-3v3 stock-4v1 \
    stock-4v2 stock-4v3 stock-5v5 --logs local/logs
python -m research.pass_moments.tables people.npz tapes.npz
python -m research.pass_moments.learn people.npz choose.npz tapes.npz --out passer.npz --cuts      # PyTorch, eight minutes
```

The rink of the last table is on its own branch, so its script is not here.

## Limits, and the next question

"Arrives" and "worth" hold for a puck that leaves as it should. People's games and the rink are five a side. In the 24 attacks from 2v1 to 5v5 that I played first, the part passed 7 times and 3 passes arrived: too few to say anything.

**Before passes are worth another look, three things have to change.** The man who gets the puck must finish: even the 65 passes that came to the mate were worth only 1.6 goals per hundred. A mate must be really free, with more men than they have. And half of the begun passes must come to him, not one in four. The first test is then a perfect pass that nobody can stop against no pass, from the same moments. If that brings no more danger, no passer can.
