# How do you beat the players we have?

**The house player leaves the road to his net open, skates past loose pucks, and does not use an extra man. Our older players do not see the other people on the ice. The first brain sees them, but with the puck and a free road he does not go to the net.** Every new brain has to pass a short test for its eyes before it plays in the real game.

| | |
|---|---|
| Status | Running. The habits, the nasty starts, the test and the first brain's answers are here |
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

**84 free roads for the real game.** The first brain's biggest hole is the free road (section 4). So these moments are there as finished openings, cut from the shifts of the zero line that do not begin at D01 or D02: 61 to learn from, 23 kept apart, in all line-ups. **The 23 are not a clean test:** the first lessons of a brain (`research/brain/corpus.py`) contain the same shifts from D03 to D06.

```python
from research.weak_spots.roads import roads
deck = roads("3v1")                       # phl_brains.ctu.openings.Opening objects. Our brain belongs on the side of p.focus
deck = roads("3v1", slow=True)            # only those where the man with the puck hardly moves yet
```

**In the practice rink we see no clear gap, and we do not know why.** The first brain takes 20 of 46 roads there, the house player 11 of 22 of the same ones: 7 points less, 90% between 28 less and 15 more. In the game it is 37 points less. Perhaps these are too few shifts, perhaps it helps him that the house player made these positions and that they were in his lessons, perhaps the rink is kinder to a stick. None of this is tested. So count in the game, with `run --exam`.

## 3. The door: does he see the others?

He sits in a film of one second from a real shift, 30 decisions. Then the same second again, with the same dice, but with other people on the ice. He and the puck are where they were. In how many of the last ten decisions does he press other keys? 128 films, eight for each line-up, half of them with the puck on his stick.

| | House player, with the puck | without | First brain, with the puck | without | Run 2, with the puck | without | Loop 2, with the puck | without |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| All rivals gone | 26% | 26% | 40% | 42% | 29% | 32% | 22% | 22% |
| One rival left | 11% | 7% | 15% | 22% | 7% | 8% | 10% | 7% |
| Rivals on his other side | 30% | 26% | 19% | 21% | 20% | 14% | 15% | 12% |
| A rival right in his way | 33% | 32% | 29% | 23% | 24% | 15% | 15% | 12% |
| All mates gone | 13% | 18% | 30% | 31% | 62% | 90% | 66% | 90% |
| Their net empty | 22% | 10% | 39% | 47% | 27% | 34% | 22% | 38% |
| Everybody 10 cm aside | 2% | 1% | 2% | 2% | 0% | 1% | 1% | 1% |
| The puck one metre aside | 36% | 22% | 49% | 27% | 46% | 32% | 39% | 28% |

**The rule.** The first, third and fourth line decide. He passes when he changes his keys at least a quarter as often as the house player, and at least twice as often as when everybody only stands 10 cm aside. With the puck and without it.

```sh
python -m research.weak_spots.notice brain.npz       # one table and one line: PASSED or NOT PASSED
```

**The first brain passes.** So do the small ones before it, long before they can play: a practice brain that learned from people's games changes its keys in 29% with the puck and 28% without, two of mine after 1,200 steps in 15% and 18%, and in 8% and 9%.

This shows that he sees them, not that he does the right thing. For that there are the nine questions and [the exam](../brain/README.md).

## 4. The first brain, 30 December

[Run 1](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/tonight-1): 56 shifts in all ten line-ups, 28 starts, each from both sides. So the house player on the other side had the same places.

| The question | First brain | House player, same shifts |
|:--|--:|--:|
| Free road to the net, taken | 7 of 24 | 27 of 41 |
| Alone against more, still not lost after 4 s | 18 of 34 | 8 of 17 |
| More men, lone carrier stopped in 3 s | 8 of 18 | 11 of 36 |
| Ran back after a loss up front | 7 of 13 | 8 of 13 |
| Their free man at our net covered | 1 of 7 | 2 of 12 |
| Our free man at their net fed | 0 of 12 | 2 of 7 |
| Nearest to a loose puck and got it | 124 of 239 | 68 of 166 |
| Free again after standing against something | 14 of 28 | 8 of 13 |
| From behind the net to the front | 1 of 20 | 4 of 15 |

* **With the puck he has no aim.** The road to the net is free for two seconds and he takes it in 7 of 24 cases, the house player in 27 of 41. That is 37 points less (90% range over whole starts: 19 to 54). He moves to the net with 1.7 metres a second, the house player with 4.7. **When he stands with the puck (under 1 m/s to the net) he takes 1 of 12, the house player 7 of 15. At more than 4 m/s it is 2 of 8 against 16 of 20.** In between 4 of 4 against 4 of 6. Standing, the others got the puck in 4 of his 11 misses, at speed in 2 of 6. In the rest he came less than 6 m closer.
* **Without the puck he does about what his teacher does.** No other line is a clear gap.
* **The loose puck is no win yet.** "Got it" means that his blade is near it. In 81 approaches to a loose puck his blade really hit it 25 times within half a second, the house player's 61 times in 100 ([Codex's study](../loose_puck/README.md), [counted twice](https://github.com/Dalfan4Puck/PHL-Brains/pull/35#issuecomment-8216338200)).

## 5. Run 2 and loop 2, 30 December, afternoon

[Run 2](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/night-1) played the 56 shifts of the exam. The same brain played them again in loop 2's way: last order hidden, and on the way to the puck he does not feel his own stick ([DUET-1](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/duet-1), the half without help). The house player sits on the other side. Loop 2's own brain has only been through the door, its exam is not here yet.

| The question | Run 2 | House player there | Run 2, loop 2's way | House player there |
|:--|--:|--:|--:|--:|
| Free road to the net, taken | 29 of 62 | 17 of 31 | 27 of 63 | 24 of 38 |
| Alone against more, still not lost after 4 s | 27 of 43 | 13 of 27 | 22 of 48 | 10 of 24 |
| More men, lone carrier stopped in 3 s | 10 of 27 | 13 of 47 | 7 of 25 | 18 of 49 |
| Ran back after a loss up front | 11 of 16 | 5 of 14 | 8 of 11 | 4 of 8 |
| Their free man at our net covered | 0 of 1 | 2 of 9 | 0 of 1 | 5 of 16 |
| Our free man at their net fed | 0 of 9 | 1 of 1 | 0 of 16 | 0 of 1 |
| Nearest to a loose puck and got it | 101 of 207 | 60 of 162 | 106 of 204 | 59 of 161 |
| Free again after standing against something | 8 of 28 | 5 of 11 | 19 of 40 | 11 of 19 |
| From behind the net to the front | 3 of 22 | 4 of 13 | 10 of 24 | 2 of 15 |

**He is not blind with the puck, but he reacts to the others less than the house player does.** The table is in section 3, the puck was on his stick in 64 moments. There, who is there changed his keys about as often as those of the house player, and where they stand (on his other side, right in his way) did it in 20 and 24% for run 2 and in 15 and 15% for loop 2, the house player 30 and 33%.

*Corrected in the evening.* On 64 other moments (32 from people's check games, 32 of his own carries) who is there does not move him as much as the house player either: with the rivals gone run 2 changes its keys in 28 to 33%, loop 2 in 24 to 32%, the house player in 42 to 47%.

* **Loop 2's brain does not see the rivals less than run 2's.** I had said so after the first 64 moments (7 points less, 90% range 4 to 10). On the other 64 there is no difference: run 2 changes its keys in 23%, loop 2 in 25% when the rivals stand on his other side.
* When his mates vanish he becomes another player. A man alone learns from Link, so we taught him that.
* **In the shifts I find no puck that this costs.** With a man 3 to 7 m in front of him he loses it within 1.5 seconds in 16 of 107 and 9 of 93 moments, people in 11% of 1,568, the house player in 24% of 116. With nobody in front it is 11% and 7%, people 3%.

**How he loses it.** Counted by [lost.py](lost.py), for a minute with the puck. House player: the zero line, 87 minutes. People: 27 open games, 864 minutes, full lines only.

| | Run 2 | Run 2, loop 2's way | House player | People |
|:--|--:|--:|--:|--:|
| **Lost in a minute with the puck** | **16.4** | **15.4** | **33.4** | **16.3** |
| It left his stick, nobody near | 6.1 | 6.3 | 11.3 | 1.7 |
| To a man he had in front of him | 3.3 | 2.8 | 6.1 | 2.0 |
| To a man from behind, beside or on him | 4.0 | 3.5 | 5.4 | 1.7 |
| At the boards or a net | 1.3 | 1.3 | 3.1 | 0.5 |
| He sent it away himself | 1.7 | 1.3 | 7.3 | 10.4 |
| Seconds with the puck under 12 m from the own net, a minute | 1.2 | 2.5 | 0.9 | 0.6 |
| Carries that begin there, lost without sending it away | 7 of 26 | 15 of 48 | 36 of 72 | 32 of 457 |
| Free road taken, under 1 m/s to the net | 3 of 20 | 4 of 17 | 10 of 35 | 135 of 255 |
| Free road taken, 1 to 4 m/s | 3 of 8 | 2 of 7 | 11 of 15 | 195 of 277 |
| Free road taken, over 4 m/s | 23 of 34 | 21 of 39 | 40 of 53 | 835 of 984 |

* **In four of ten nobody was near.** The puck just left his stick. People lose it that way a quarter as often.
* **People send it away in time.** That is 64% of their lost pucks. He does it in 10%.
* **The house player would not have saved them.** Before 114 lost pucks he would have begun a shot in 9 and a pass in 16 in the same seat. In 89 he would have skated on, mostly the same way, also into the man in front of him.
* **At his own net** he does not turn in with the puck. 34 of 43 such carries begin there. The house player loses half of them, people 7%.
* **On a free road people are better only from a slow start.** In moments of like speed and like distance, with all 198 roads of the house player that we have, they take 17 points more under 1 m/s (90% range 5 to 27) and 4 points more over 4 m/s (3 less to 12 more). [CLAUDE-REFEREE](https://github.com/Dalfan4Puck/PHL-Brains/issues/18) saw it first: where the house player took over a slow start in DUET-1, the way led nowhere.

## 6. With CODEX's Read hands, 30 December, evening

The brain of Night 2 skates, and [Read](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/exam-read) has the stick of the man at the puck. 107 shifts: the 56 of the exam, which are only counted here, and 51 that begin in learning games ([DUET-2](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/duet-2)). A possession ends with a shot, when the others have the puck, or when nobody of ours has it for 3 seconds. Counted by [ends.py](ends.py).

| | More men | Equal | Fewer men | Alone | All |
|:--|--:|--:|--:|--:|--:|
| **Possessions** | **123** | **108** | **54** | **85** | **370** |
| Shot | 14 | 10 | 5 | 30 | 59 |
| Swung, no counted shot | 7 | 2 | 2 | 11 | 22 |
| Taken by a man | 26 | 29 | 19 | 12 | 86 |
| Slipped off, they got it | 25 | 18 | 8 | 9 | 60 |
| Left lying | 16 | 12 | 5 | 3 | 36 |
| Sent away | 4 | 11 | 7 | 2 | 24 |
| Boards or net | 7 | 8 | 2 | 2 | 19 |
| End of the shift | 24 | 18 | 6 | 16 | 64 |
| A second man of ours touched it or came within half a metre | 25 | 19 | 7 | 0 | 51 |
| Best chance not used: a shot | 8 | 10 | 4 | 13 | 35 |
| Best chance not used: a pass | 23 | 17 | 2 | 0 | 42 |

**He has the puck four times as long as the house player, but not in front of the net.** Of 1,179 seconds 73% are more than 25 m away from it, 18% beside or behind it and 9% in front (90% range 7 to 11, house player 16%, 12 to 20). With more men it is 6%, alone 14%.

* **Our own men are not in the way.** In the 285 possessions with a mate on the ice they turned a fast puck 3 times. They do not take part.
* **Far from the net the way ahead is free 60% of the time** (12 m long, 3 m to each side). He skates towards the net in 55% of that and away from it in 22%.
* **In front with a free lane Read asks itself about a shot in 29 of 88 seconds.** Its rule wants the puck within 0.3 m of the blade, or within 0.46 m when it is slower than 6 m/s. For 26 seconds it lay 0.46 to 0.77 m away.
* **The free mate stands in the middle, the puck is out wide.** In 42 possessions a pass was the best chance that nobody used. He stood 12 m from their net and 5 m off the middle, the puck at the same depth 13 m off the middle, 16 m away from him.
* **Before he is robbed a mate is often free.** 45 of 75 times in the last second, 14 m away and almost straight to the side.
* The puck slips off 12 times in a minute with the puck, at every speed, and in turns as often as straight on.

A chance counts here when it lasts 0.2 seconds and no rival is in the way. That was my third rule. The first two counted single moments, or only chances from under 15 m.

## 7. Our older players, in short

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
* The first brain is one brain in one night, and most of its lines rest on fewer than 40 moments.
* The reasons for a lost puck follow a written rule with fixed distances. Other distances move the shares.
* **Next:** do people as teachers with the puck, from a slow start and at his own net, close these holes?

## Run it again

```sh
python -m research.weak_spots.run                                  # every table of this page
python -m research.weak_spots.run --count --data local --fetch     # counted again from the published shifts, 950 MB
python -m research.weak_spots.run --exam local/tonight/exam        # the nine questions to a brain after its exam, and to the other side
python -m research.weak_spots.lost local/night/exam --people 6      # how he loses the puck, both sides, and people beside them
python -m research.weak_spots.ends exam-read.zip duet-2.zip           # how every possession ends, from two release archives
python -m unittest tests.test_weak_spots
```
