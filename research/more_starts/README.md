# Which new starts should the match test add?

**Answer.** Add 120 ordinary live moments picked by a fixed rule, and keep another 120 in reserve. Both lists are in [starts.csv](starts.csv). In human play the start explains only about 5% of the gap in puck control over the next 30 seconds. So a longer list helps much more than a cleverer one.

| | |
|---|---|
| Status | The list is ready, and rebuilt starts work in the game. Nobody has played the new ones yet |
| Checked | Recomputed. A reviewer wrote separate code, found some wrong forwards and drew the list again |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code |
| Needs the game | Only to play the starts |

## Why it matters

A forward can look good because the puck bounced his way. A human team [controls the puck](../../HOCKEY.md#measured-at-30-hz-the-same-for-people-and-bots) for about 4 seconds of a 30 second shift, and the gap between the teams is typically about 4.7 seconds, in either direction. For bots it is 4.9 in the published run of the six development starts.

So with 24 starts, each from both sides, luck alone can move the gap between two brains by 1.3 seconds. With 120 starts it is 0.6. The true gap falls inside that range 95 times in 100. If each brain plays a third one instead, the ranges grow to 1.8 and 0.8.

To [confirm](../../BENCHMARK.md#words-for-a-result) a gain on 120 new starts four times in five, a brain must lift its team from 50% to 59% of the control time, or to 66% of the shot attempts. For goals it would take more than 90%.

## Today's 24 starts are quiet moments

We compared them with every second of live play in 62 training games. "Random 24" is where 95% of random sets of 24 moments land. Bold is outside it.

| At the start | Real play | Random 24 | Today's 24 | Bank A | Bank B |
|---|--:|--:|--:|--:|--:|
| A skater controls the puck | 25% | 8 to 42% | **63%** | 24% | 24% |
| Puck faster than 12.5 m/s | 26% | 8 to 46% | **0%** | 25% | 27% |
| Puck to the boards | 7.3 m | 4.8 to 9.9 | **10.5 m** | 7.1 m | 7.1 m |
| Puck to the nearest opponent | 10.3 m | 8.0 to 12.9 | **6.4 m** | 10.4 m | 10.6 m |
| Puck to a team's nearer forward | 14.0 m | 10.9 to 17.2 | **8.5 m** | 13.8 m | 13.6 m |
| First to last skater, along the ice | 40.7 m | 36.9 to 44.8 | **33.4 m** | 40.5 m | 40.8 m |

All 24 are live play and they cover the whole rink. But the puck is usually on a blade and close to everyone. We checked 13 facts, such as puck speed and the distance to the boards. On average both new lists look almost exactly like real play.

## How we chose

- **Live play.** Full strength, 10 seconds or more after the puck drop, nobody down in the last second. The shift goes on for 30 more seconds, or ends in a goal after at least 3.
- **Legal positions.** Nobody overlaps or sits in the boards, and both goalies are within 6 m of their goal.
- **Known forwards.** At the puck drop two skaters of each team stand 3 or 4 m behind the middle line, and two stand 13 m behind it. The first two are the forwards. We skip the 5% of play where this is not clear.
- **Separate games.** Each bank has its own 24 games, drawn by lot, with five starts from each at least a minute apart.
- **The mix of real play.** Held or loose puck, which third, red or blue. Then the most typical of 400 random draws.
- **Build 1692,** which the match test runs on. Build 1572 looks almost the same.

We tried 14 ways to group moments, three rules for the forwards and other numbers of starts per game. We never looked at control, shots or goals after the chosen starts.

## Does the start matter?

Eight facts at the start predict this much of the gap, in 120 games: who has the puck or is nearer, where the puck and the skaters are and where they are going, and stamina. Brackets are 95% intervals from redrawing whole games.

| Seconds after the start | 5 | 10 | 20 | 30 |
|---|--:|--:|--:|--:|
| Control | 33% (32 to 34) | 18% (17 to 19) | 8% (7 to 8) | **5% (5 to 6)** |
| Shot attempts | 16% (15 to 16) | 13% (12 to 14) | 6% (5 to 6) | **4% (3 to 4)** |

Eight facts miss something, so read these as "at least". Two checks agree at 30 seconds. Pack 13, ten other games, gives 5.7% (3.2 to 7.6) and 3.9% (3.2 to 4.5). That was a second look, after the forward rule changed. Moments next to their ten best look-alikes from other games give 4.9% (3.4 to 6.4) and 4.1% (2.7 to 5.5).

**Playing both sides removes this share,** because each brain gets the good side once. But there is little to remove. 240 shifts leave ±0.58 seconds with both sides of 120 starts, and ±0.60 with one side of 240. Keep swapping anyway, because it also cancels any red or blue advantage.

**For bots it is open.** In the published development run 32% of the gap stayed with the start when the sides swapped. With six starts, luck alone does that three times in ten.

## The packs may be enough

[CUTTING.md](CUTTING.md) lists every array to cut from the original recordings. The packs lack only a few of them, and [rebuild.py](rebuild.py) estimates all but the puck's spin. The top of the stick is usually 2 to 3 cm off and at worst 58.

**Rebuilt starts work in the game.** Codex [played D01–D06 in 5v5](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8178543503) from the recorded and from the rebuilt poses. The same player hit the puck first in all 12 shifts, at most 0.05 seconds apart. Then the shifts drift apart. With today's script the puck is usually 1.0 m from where it was after one second, and [7.8 m after two](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8178716321). So let two brains play the same rebuilt starts, and do not expect the human game to come back.

## Limits

- The margins are for brains that play differently. Two that play alike share much of the luck, because [a shift repeats](../one_repeat/README.md) until one of them acts differently.
- The lists are public and come from training games. Reserve means not played yet, not secret. If you train on packs 6–12, leave out the second before and the 30 seconds after each start.
- We read positions from the puck drop. If the recordings name them, check ours.

## Run it

```sh
python -m phl_brains data --pack 1 2 3 4 5 6 7 8 9 10 11 12 13
python -m research.more_starts.run
python -m research.more_starts.run --check
python -m research.more_starts.rebuild --out local/starts.npz
```

G113 to G120 in pack 12 are closed for new work now, so please do not run this to choose anything.

You need `numpy==2.3.5`. The second line makes the list and every number above, the third tests every row with separate code, and the last writes the 240 starts in the layout of `openings.npz`.

**Next:** play bank A with today's baseline, and see how much the bots differ from start to start.
