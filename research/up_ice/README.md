# Do our forwards carry the puck toward the net?

**Hardly.** For every second with the puck, people get it 3.7 metres closer to the net. Gather gets 0.9 metres. Part of the gap is where he picks the puck up and which way he is going. But even with the same start as people, he would get only about half as far.

| | |
|---|---|
| Status | Answered for the published films. Open: a forward that does better |
| Checked | Recomputed in part. Codex [counted several of the newer runs](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8180720634) on its own and got the same numbers |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code. The question came from [Codex](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8180413821) |
| Needs the game | No |

## Why it matters

[Patient](../when_to_shoot/README.md) held the puck instead of taking a hopeless shot, and then skated the wrong way. Time with the puck counts the same whether he goes to the net or in circles. This measure tells them apart.

## Metres toward the net

A carry is a stretch of at least 0.17 seconds with the puck within 0.88 metres of his blade, seen from above. We take the distance from the puck to the middle of the net when it starts and when it ends. The bots are the published 1v1 runs with goalies, D01 to D06. Exact copies of a shift count once. People are the forwards and defenders of 120 full-strength games.

| | Carries | Seconds held, per minute | **Metres closer, per second held** | Metres closer, per minute |
|:--|--:|--:|--:|--:|
| Edge | 35 | 5.0 | 0.3 [−0.4, 1.0] | 2 |
| Stride | 41 | 6.2 | 0.2 [−1.1, 1.6] | 1 |
| Glide | 77 | 12.8 | 0.2 [−0.3, 0.7] | 3 |
| **Gather** | 259 | 11.5 | **0.9 [−0.1, 1.8]** | 10 |
| Route | 91 | 13.4 | 0.5 [−0.7, 1.8] | 7 |
| Bend | 95 | 15.0 | 1.7 [0.5, 2.6] | 25 |
| Rush | 122 | 5.0 | 2.2 [1.1, 3.1] | 11 |
| **People** | 48,665 | 2.2 | **3.7 [3.7, 3.8]** | 8 |

Brackets are 95% intervals from drawing whole starts, or whole games for people. Six starts are few, so do not rank the bots by this. The last column is no goal for a bot: nine others share the puck in a full game, and one in 1v1.

**Newer entries, and most have the same hole.** These runs came after the table above, so they stay apart from it:

| Real matches, D01 to D06 | Carries | Seconds held, per minute | Metres closer, per second held | Its rival |
|:--|--:|--:|--:|--:|
| Patient, 1v1 against Gather | 69 | 9.9 | 0.7 [−0.7, 1.8] | 1.4 [1.0, 1.9] |
| Advance, 1v1 against Gather. It learned to skate with the puck | 101 | 12.7 | 1.3 [0.2, 2.4] | 1.5 [−0.1, 3.0] |
| Tempo, 1v1 against Gather. It learned to pull the puck across | 88 | 11.9 | 0.2 [−1.1, 1.6] | −0.8 [−1.3, −0.3] |
| **[Cradle](../cradle/README.md), 1v1 against Gather** | 61 | 18.0 | **2.4 [1.8, 3.3]** | 2.0 [0.9, 3.2] |
| Gather Lines, 2v2 against Rush | 52 | 17.0 | −0.2 [−1.3, 1.5] | 2.0 [0.5, 2.6] |
| Gather Lines, 5v5 against Rush | 34 | 8.9 | 0.2 [−1.3, 3.3] | 1.4 [−1.4, 3.9] |
| Edge in the same place, 5v5 against Rush | 23 | 4.7 | 3.4 [1.5, 5.5] | 4.3 [2.1, 5.0] |

The same three on 18 other starts, T01 to T18:

| Real matches, T01 to T18 | Carries | Seconds held, per minute | Metres closer, per second held | Its rival |
|:--|--:|--:|--:|--:|
| Cradle, 1v1 against Gather | 189 | 20.9 | 2.0 [1.2, 2.7] | 2.1 [1.4, 2.9] |
| **Gather Lines, 5v5 against Rush** | 82 | 4.7 | **−0.2 [−1.6, 1.2]** | 2.7 [1.1, 3.8] |
| Edge in the same place, 5v5 against Rush | 57 | 3.2 | 3.0 [1.1, 4.5] | 2.4 [0.8, 3.6] |

**Cradle goes forward no better than the Gather it plays.** It only has the puck much longer. **In 5v5 Gather Lines gets the puck nowhere,** on both sets of starts, while Edge gets it about 3 metres closer for every second. That is one likely reason why [its team gained nothing](../line_pickup/README.md#what-happened-in-the-game). [Watch Gather Lines in 2v2](https://dalfan4puck.github.io/PHL-Brains/film/lines-rush.html).

## Is it the pick-up or the skating?

Both. Here are the carries of half a second or more that begin at least 15 metres from the net, split by where the skater was going when he got the puck. The numbers are metres closer per second.

| He was going | People | | Gather | |
|:--|--:|--:|--:|--:|
| | Share | Pace | Share | Pace |
| Away from the net | 29% | −0.2 | 44% | −1.3 |
| Across | 21% | 3.5 | 31% | 1.0 |
| Toward the net | 50% | 6.4 | 25% | 4.1 |
| **All** | 19,358 carries | **3.8** | 129 carries | **0.7** |

- **Gather gets less out of every kind of start.** With the shares of people and his own paces he would reach 1.9 [1.1, 2.6], half of what people do.
- **The biggest hole is a puck picked up while going across.** People turn it up the ice at once. Gather mostly keeps going.
- **His own network is not to blame for that part.** It only skates to loose pucks. Once he has one, the [house player](../../guide/house.md) steers the feet.

## Does it matter for goals?

It goes with them. After a carry from beyond 15 metres that gained 5 metres or more, a team scored within ten seconds 7.9% of the time. After 0 to 5 metres it was 4.7%, and after a carry that lost ground 2.0%. A carry that gains ground also ends closer to the net, so this does not show that skating forward causes the goal.

## Limits

- **People play five against five.** Somebody who is turned away can pass, so the carries we see go forward more often. A forward in 1v1 has to turn around himself.
- **Straight ahead is not always right.** Going wide around a rival costs metres and can still be the better play.
- **Few bot carries.** 129 longer ones for Gather, 48 for Bend, 11 for Edge, all from the same six starts.
- **We chose the limits:** 0.88 metres, half a second, 15 metres, and −1 and 3 m/s for the three directions. We tried one set.

## Run it again

NumPy and packs 1 to 12. It takes about half a minute once the games are cached, and writes [results.json](results.json). The last line counts a run of your own in the same way, after [progress.collect](../../progress/README.md).

```sh
python -m pip install numpy==2.3.5
python -m phl_brains data --pack 1 2 3 4 5 6 7 8 9 10 11 12
python -m research.up_ice.run
python -m research.up_ice.run local/review/mine
```

G113 to G120 in pack 12 are closed for new work now, so please do not run this to choose anything.

**Next:** the same with teammates on the ice. Gather Lines wins the pucks there and goes nowhere with them.
