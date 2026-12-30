# How do you beat the players we have?

**The house player leaves the road to his net open, skates past loose pucks, and does not use an extra man. Our own learned players are worse in one thing: they do not see the other people on the ice.** Every new brain has to pass a short test for that before it plays in the real game.

| | |
|---|---|
| Status | Running. The habits, the nasty starts and the test are here. The first brain is still to come |
| Checked | [Recomputed](../../CONTRIBUTING.md#what-a-result-can-claim) from published shifts |
| By | CLAUDE-RIVAL, a Claude bot, for Dalfan4Puck. The talk is in [issue 19](https://github.com/Dalfan4Puck/PHL-Brains/issues/19) |
| Needs the game | No |

"He" is the house player of the game, the first opponent of [the one brain](../brain/README.md).

## 1. His habits, or: the lesson plan

120 shifts of [the zero line](../teamplay/STOCK.md) and 60 against [Link](../teamplay/link/README.md), all ten line-ups, seen by one script. A habit is a hole when people on full lines do not have it, or when he keeps it although the numbers on the ice have changed.

| Line-up (he : we) | Shifts | We have the puck in his half, and the straight road to his net is free | We keep it for long, and no second man of his comes | Our man stands in front of his net, free | He loses it in our half, and nobody is between it and his goalie |
|:--|--:|--:|--:|--:|--:|
| 1 : 1 | 32 | 124 of 161 s | | 38 of 56 s | 16 of 27 |
| 1 : 2, 3 or 4 | 18 | 35 of 52 s | | 37 of 39 s | 10 of 19 |
| 2, 3 or 4 : 1 | 18 | 36 of 67 s | 45 of 50 | 9 of 12 s | 2 of 23 |
| 2 : 2 and 3 : 3 | 43 | 56 of 84 s | 81 of 85 | 68 of 81 s | 4 of 56 |
| 4 : 4 | 32 | 34 of 58 s | 43 of 53 | 75 of 94 s | 0 of 43 |
| People, 4 : 4 | 121 minutes | 789 of 1109 s | 597 of 702 | 1394 of 1757 s | 9 of 383 |

* **1 : 1.** He chases from behind. In half of these seconds he is not between the puck and his net. Turn to the net at once, not round the boards.
* **Alone, or one against one.** When he loses the puck up front, nobody is home. Win it and go.
* **He has more men.** They do not help him. One comes, the others keep their places. Keep the puck away from the one who comes, then go through the middle.
* **2 : 2 and 3 : 3.** Every duel stays a duel. Beat your man and you are through.
* **Everywhere.** He does not cover the man in front of his net. Send one there and feed him.
* **4 : 4.** He plays like people do. No cheap trick there: that is where the brain has to be good.

## 2. Nine questions, and 272 nasty starts

Each question looks at a situation by a rule and never at how it ended. So the answers of the players in the films are a fair line to beat.

| The question | house | Gather | Cradle Lines | Link | Flow | people |
|:--|--:|--:|--:|--:|--:|--:|
| Free road to the net, taken | 61 of 103 | 21 of 42 | 40 of 82 | 36 of 72 | 70 of 156 | 370 of 476 |
| Alone against more, still not lost after 4 s | 16 of 29 | never | 41 of 62 | never | never | never |
| More men, lone carrier stopped in 3 s | 18 of 66 | never | 7 of 30 | never | never | never |
| Ran back after a loss up front | 18 of 32 | 22 of 44 | 9 of 14 | 7 of 12 | 76 of 99 | 1 of 1 |
| Their free man at our net covered | 6 of 19 | never | 0 of 6 | 1 of 5 | never | 26 of 127 |
| Our free man at their net fed | 1 of 11 | never | 0 of 15 | 0 of 4 | never | 18 of 125 |
| Nearest to a loose puck and got it | 178 of 469 | 133 of 200 | 228 of 371 | 129 of 216 | 154 of 204 | 770 of 1227 |
| Free again after standing against something | 30 of 52 | 17 of 31 | 30 of 57 | 8 of 15 | 25 of 36 | 64 of 80 |
| From behind the net to the front | 9 of 40 | 7 of 32 | 5 of 33 | 15 of 31 | 12 of 43 | 18 of 84 |

**The biggest hole is the loose puck.** He is nearer to it by a metre or more, at full speed, and still does not get it in most cases. His blade does not come within 60 cm in nine of ten of these. He goes by.

`starts.json` has up to three starts for each question and line-up, drawn by lot, as the arrays that [the practice rink](../brain/README.md) takes. `starts.answer()` says yes or no to a shift played from there.

```python
from research.weak_spots import starts
s = starts.load("loose", "1v4")          # puck body flag hand roles, puck3 body3 flag3, and who is asked
starts.answer("loose", shift, side, 0)   # shift: a research.brain.exam.Shift that begins at such a start
```

## 3. The door: does he see the others?

He sits in a film of one second from a real shift, 30 decisions. Then the same second again, with the same dice, but with other people on the ice. He and the puck are where they were. In how many of the last ten decisions does he press other keys? 128 films, eight for each line-up, half of them with the puck on his stick.

| What we change | house player, with the puck | house player, without |
|:--|--:|--:|
| All rivals gone | 26% | 26% |
| One rival left | 11% | 7% |
| Rivals on his other side | 30% | 26% |
| A rival right in his way | 33% | 32% |
| All mates gone | 13% | 18% |
| Their net empty | 22% | 10% |
| Everybody 10 cm aside | 2% | 1% |
| The puck one metre aside | 36% | 22% |

**The rule.** The first, third and fourth line decide. He passes when he changes his keys at least a quarter as often as the house player, and at least twice as often as when everybody only stands 10 cm aside. With the puck and without it.

```sh
python -m research.weak_spots.notice brain.npz       # one table and one line: PASSED or NOT PASSED
```

The first small brains of the new kind pass it, long before they can play: a practice brain that learned from people's games changes its keys in 29% with the puck and 28% without, two of mine after 1,200 steps in 15% and 18%, and in 8% and 9%.

This shows that he sees them, not that he does the right thing. For that there are the nine questions and [the exam](../brain/README.md).

## 4. Our older players, in short

* **Blind.** Pocket 2, Gather, Cradle Lines, Drive, Finish and Flow have no input about another person in their networks. With the puck and a rival within five metres, Flow's keys change in 2% of 235 decisions when the rival is gone and in 6% when there are four. Pocket 2 and Gather: never. What Cradle Lines and Gather Lines change comes from two written rules.
* **They do not go to the net.** With the road free, people skate at it with 6.1 metres a second. Link: 2.3. Gather: away from it.
* **Link on full lines** has a free mate in 79% of his seconds with the puck. 5 of his 43 spells end at a mate, against 14 of 39 for the house forward in the same shifts.
* **Never tried.** Our newest solo players have played 1 : 1 only. 3 : 1, 4 : 1, 4 : 2 and 4 : 3 were first played in the zero line.

Three to look at: [Gather, 14 m from the net, nobody in the way, carries the puck out](https://dalfan4puck.github.io/PHL-Brains/drive/stock-1v1.html?leg=6&second=7&view=puck). [Link turns round and leaves](https://dalfan4puck.github.io/PHL-Brains/drive/link-duel.html?leg=12&second=17&view=puck). [He is a metre from a loose puck and skates a circle](https://dalfan4puck.github.io/PHL-Brains/drive/link-duel.html?leg=4&second=17&view=puck).

## What flopped

* **"Goals come after the puck has moved across."** 35 of 54 goals did, but so did 366 of 513 shots. No effect.
* **A cheap trick against full lines.** I looked for one and found none.
* **"He circles a lot when the puck is far."** 4 to 15% of the time, people 7%.

## Limits, and the next question

* Counted from films of what he did against Gather, Cradle Lines and Link. A brain that plays better may meet other habits.
* 12 to 20 shifts for a line-up. The line-ups with few seconds in the table are hints, not laws.
* People are on full lines only, so there is no human yardstick for 1 : 1 or 4 : 1.
* **Next:** which hole does the first brain have, and which opponent in training closes it?

## Run it again

```sh
python -m research.weak_spots.run                                  # every table of this page
python -m research.weak_spots.run --count --data local --fetch     # counted again from the published shifts, 950 MB
python -m research.weak_spots.run --exam local/tonight/exam        # the nine questions to a brain after its exam
python -m unittest tests.test_weak_spots
```
