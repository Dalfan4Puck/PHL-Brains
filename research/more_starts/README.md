# Which new starts should the match test add?

**Answer.** Add 120 ordinary live moments picked by a fixed rule, and keep another 120 in reserve. Both lists are in [starts.csv](starts.csv). The start explains only 5% of how much control differs between the teams after 30 seconds, and 4% for shot attempts. So a longer list helps much more than a cleverer one.

| | |
|---|---|
| Status | The list is ready. Nobody has played it yet |
| Checked | Self-reported. `--check` tests every row against the packs with separate code |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code |
| Needs the game | Only to play the starts |

## Why it matters

A forward can look good because the puck bounced his way. In human play a team controls the puck for about 4 seconds of a 30 second shift. If bots are as streaky as people, 24 starts leave a 95% margin of ±1.3 seconds on the control difference, and 120 starts leave ±0.6.

That only shows big gains. A [confirmed](../../BENCHMARK.md#words-for-a-result) gain needs 120 fresh starts, a result that luck gives once in 100 tries, and a second person who finds it too. To beat luck by that much four times in five, a brain must lift its team from 50% to 59% of the control time, or to 66% of the shot attempts. For goals it would take 93%, so goals stay out of reach.

## Today's 24 starts are quiet moments

We compared them with every second of live play in 62 training games. "Random 24" is where 95% of random sets of 24 moments land. Bold is outside it.

| At the start | Real play | Random 24 | Today's 24 | Bank A | Bank B |
|---|--:|--:|--:|--:|--:|
| A skater controls the puck | 25% | 8 to 42% | **63%** | 24% | 24% |
| Puck faster than 12.5 m/s | 26% | 8 to 46% | **0%** | 28% | 26% |
| Nearest opponent to the puck | 10.3 m | 7.9 to 13.0 | **6.4 m** | 10.0 m | 10.1 m |
| Tested forward to the puck | 14.0 m | 11.0 to 17.1 | **8.5 m** | 14.0 m | 14.3 m |
| First to last skater, along the ice | 40.7 m | 36.7 to 44.8 | **33.4 m** | 41.0 m | 41.2 m |

All 24 are live play and they cover the whole rink. But the puck is slower, usually on a blade and close to everyone. In real play nobody controls it three quarters of the time. Over all 13 facts we compared, neither bank's average is off by more than 7% of the usual spread between moments.

## How we chose

- **Live play.** Full strength, 10 seconds or more after play began, nobody down in the second before. The shift lasts 30 more seconds, or ends in a goal after at least 3.
- **Legal positions.** Nobody overlaps or sits in the boards, and both goalies are within 6 m of their goal.
- **Clear forwards.** On both teams the same two skaters play further up in both halves of the shift, by at least 2 m on average.
- **Separate games.** Each bank takes five starts from each of 24 games, at least a minute apart. The banks share no game.
- **The mix of real play.** Held or loose puck, which third, red or blue. Then the most typical of 400 random draws.
- **Build 1692 only,** because the match test runs on it. Build 1572 looks almost the same.

We tried 14 ways to group moments, and changed the role rule and the starts per game before settling. What followed a start counts in two ways only: the shift had to last, and the forwards are read from the whole shift. We never looked at control, shots or goals after the chosen starts.

## Does the start matter?

This is how much of the red minus blue difference eight facts at the start can predict, in 120 games. Brackets are 95% intervals from redrawing whole games.

| Seconds after the start | 5 | 10 | 20 | 30 |
|---|--:|--:|--:|--:|
| Control | 33% (32 to 34) | 18% (17 to 18) | 8% (7 to 8) | **5% (5 to 6)** |
| Shot attempts | 16% (15 to 16) | 13% (12 to 14) | 6% (5 to 6) | **4% (3 to 4)** |

**Playing both sides removes this share,** because each brain gets the good side once. But only 5% was there to remove. The rest happens after the start, and only more shifts average it out. Keep swapping sides anyway. It costs nothing, and it cancels any red or blue advantage.

Two checks agree at 30 seconds. Ten other games, pack 13, give 5.6% (3.2 to 7.4) and 3.8% (3.0 to 4.4). Pairing look-alike moments from different games gives 5.8% (3.6 to 8.1) and 4.7% (2.7 to 6.7).

## The packs may be enough

[What to cut](CUTTING.md) lists every array to take from the original recordings. But the packs lack only the lean and height of the body, the shaft of the stick and the puck's spin. [rebuild.py](rebuild.py) estimates all but the spin. The blade is right to a millimetre. On D01–D06, each left out of its own fit, the top of the stick is usually 3 cm off and at worst 16 cm. In 800 poses from simulated play the worst is 58 cm. **Nobody has loaded a rebuilt start in the game yet.**

## Limits

- This is human play. A start may matter more to bots, or suit one forward better than another. Only matches can show that.
- The lists are public and come from training games. Reserve means not played yet, not secret. If you train on packs 7–12, leave out the second before and the 30 seconds after each start.
- The rules leave out half of live play, mostly because the forwards are unclear. The averages hardly move.
- The packs do not say who played forward. If the recordings do, use that.

## Run it

```sh
python -m phl_brains data --pack 1 2 3 4 5 6 7 8 9 10 11 12 13
python -m research.more_starts.run
python -m research.more_starts.run --check
python -m research.more_starts.rebuild --out local/starts.npz
```

You need `numpy==2.3.5`. The first script makes the list and every number above. The last one writes the 240 starts in the layout of `openings.npz`.

**Next:** play D01–D06 from the recorded and from the rebuilt starts, and compare the films.
