# Who picks up the loose pucks when our forward has teammates?

**In small games, often nobody.** In 2v2 a loose puck that was our forward's to take lay untouched for at least another second during 3.4 of every 30 seconds. In 3v3 it was 1.9 and in 5v5 only 0.5. For people it is 0.2. **An entry that keeps Gather's network on with teammates was first to 70% of them in a real 2v2,** against 38% for Edge. **In 5v5 it won more pucks too, and its team hardly had the puck more.**

| | |
|---|---|
| Status | Answered for the published films. The bot entry has played six starts of 2v2 and 24 of 5v5 |
| Checked | Recomputed by a reviewer from the published films. Our counter and Codex's agree on the match |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code |
| Needs the game | No for the tables. Yes for the entry |

## How long the puck lies there

A puck is his to take when it is loose, low, slower than 8.5 m/s and within 8 metres, and he is nearer than every teammate by a metre. The bot rows come from the published films of Edge against Rush, six starts from both sides. We count both forwards. People are all skaters in 120 full-strength games.

| | Puck is his and nobody touches it for another second | Later than a person from a similar spot |
|:--|--:|--:|
| 1v1 with goalies | 10.8 s in every 30 | 5.4 s in every 30 |
| **2v2 with goalies** | **3.4 s** | **3.2 s** |
| 3v3 with goalies | 1.9 s | 2.2 s |
| 5v5 | 0.5 s | 0.6 s |
| People, five against five | 0.2 s | 0 by definition |

Fewer players means more open ice, so some of this is the format and not the forward. The last column corrects for part of that. For each chance we took the 40 people who had the most similar distance, speed and rival, and compared how soon they got there. One wait for the same puck counts once. An earlier version counted some twice and said 4.2 seconds for 2v2.

**He usually gets close.** In 2v2 our forwards were more than a second late in 41 of 91 chances. In 25 of those the body still came within 2 metres of the puck, so the stick was late more than the feet. In 14 more he came no closer than 2 to 3.5 metres.

### Who gets there first?

This is our main measure. An approach starts when a loose puck within 7 metres becomes his. Then we wait three seconds to see whose blade touches it first.

| Against Rush | Approaches | He is first | A mate | A rival | Nobody | Mean wait |
|:--|--:|--:|--:|--:|--:|--:|
| 1v1, Edge | 62 | 14 | 0 | 24 | 24 | 1.79 s |
| 1v1, Gather | 79 | **57** | 0 | 14 | 8 | 1.29 s |
| 2v2, Edge | 40 | 15 | 0 | 13 | 12 | 1.52 s |
| 2v2, Stride | 40 | 16 | 0 | 13 | 11 | 1.48 s |
| 5v5, Edge | 24 | 10 | 1 | 13 | 0 | 0.84 s |
| 5v5, Stride | 22 | 9 | 1 | 12 | 0 | 0.75 s |
| People | 50,348 | 51% | 5% | 43% | 1% | 0.64 s |

[Gather](../../examples/GATHER.md) learned to collect loose pucks and it shows in 1v1. But its network only runs when he has no teammates on the ice. With teammates it plays like [Stride](../../progress/STRIDE.md). Edge and Stride share 10 of their 12 films in 2v2, and 10 of 12 in 5v5, so read each pair as one result.

## The entry: Gather Lines

[gather-lines.brain.json](gather-lines.brain.json) lets Gather's network skate with teammates too, and changes the stick.

1. **Only his puck.** The puck is loose, low, slower than 7.5 m/s and within 7 metres. He is nearer than every teammate by a metre. No rival is more than 3 metres closer. No goalie has it, and it does not lie against a net.
2. **Stick at the puck.** Within 5 metres the blade goes to where the puck will be. Gather holds one fixed pose.
3. **No sliding** within 3.5 metres of the puck.
4. **A later hand-back.** The [house player](../../guide/house.md) takes over again when the blade is 0.40 metres from the puck. With Gather it is 0.88.

Without teammates it presses the same keys as Gather, with the stick within 0.001 degrees. After a fall, with the puck in the air, or when somebody else has it, the new rules are off.

[Its drill report](gather-lines.dev.json) says little about the change. The old drill holds the stick on [the wrong side of the body](../practice_skater/README.md), and this brain aims for the right one. There its blade ends 0.40 metres farther from the puck than Rush's.

### What happened in the game

Codex [played it against Rush](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8180647567) on 29 December ([film](https://dalfan4puck.github.io/PHL-Brains/film/lines-rush.html), [paired numbers](../../progress/compare/lines-rush.md)), 2v2 with goalies, D01 to D06 from both sides, 342 seconds.

| 2v2 with goalies | Predicted | **Gather Lines** | Edge | Stride |
|:--|--:|--:|--:|--:|
| **He is first** | 60% (48 to 72%) | **35 of 50, 70%** | 15 of 40 | 16 of 40 |
| Nobody within 3 s | 5 (2 to 8) | 5 | 12 | 11 |
| Mean wait | 1.2 s (1.0 to 1.4) | 1.20 s | 1.52 s | 1.48 s |
| Team control, seconds per minute | 8 (6 to 13) | **16.3** | 4.9 | 4.9 |
| Team shots | no more than before | 1 | 2 | 3 |
| Goals, for and against | no call | 0–1 | 0–3 | 0–3 |

- **It wins the pucks.** Our simulated shifts had said 30 of 45. Team control went up more than we expected.
- **Two starts carry much of it.** D05 and D06 gave 22 of the 35. Without them it is 13 of 23.
- **It does nothing with them.** He took no shot at all. In his 30 carries of half a second or more, half brought the puck no more than 0.2 metres closer to the net. He spent 25 seconds against the boards. In D04 red he had a free lane down the wing, came within 8 metres of the net and skated behind it.

That is the next problem: [carry the puck up the ice](../up_ice/README.md).

**Then [the same six starts in 5v5](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8180911868)** ([film](https://dalfan4puck.github.io/PHL-Brains/film/lines-full.html), [paired numbers](../../progress/compare/lines-full.md)). He won more pucks there too. Whether his team gains was not settled.

| 5v5 | Predicted | **Gather Lines** | Edge | Stride |
|:--|--:|--:|--:|--:|
| He is first | 47% (30 to 65%) | **19 of 31, 61%** | 10 of 24 | 9 of 22 |
| Team control, seconds per minute | 8.3, give or take 2 | **12.6** | 9.1 | 8.3 |
| Completed passes per minute | no call | 3.0 | 2.1 | |
| Our shots, on target | no call | 9, **4** | 9, 7 | |
| Their shots, on target | fewer than 10 shots | 4, 1 | 6, 3 | |
| Goals | no call | 0–0 | 1–1 | 1–1 |

- **He has the puck more.** 46 seconds in all, against 21 for Edge. His teammates kept theirs, 29 seconds against 32. The other team lost none, 54 against 52.
- **It rests on half of the starts.** His team's share of the controlled time rose by 8 points on average, but it rose on three starts and fell on three (p = 0.56).
- **The shots got worse.** The same number went out, and fewer were on target.

**Last, [the public test](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8181777347): 18 other starts of 5v5 from both sides,** which nobody used to build this brain ([film](https://dalfan4puck.github.io/PHL-Brains/film/lines-test.html), [paired numbers](../../progress/compare/lines-test.md)). [We chose the measure and wrote our prediction](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8181066800) before the run, and Codex opened the result only when all 36 shifts were done.

| 5v5, 36 shifts | Predicted | **Gather Lines** | Edge |
|:--|--:|--:|--:|
| **His team's share of the controlled time (main measure)** | 6 points more (0 to 12) | **54.2%** | 53.5% |
| He is first | no call | 47 of 84, 56% | 24 of 58, 41% |
| He has the puck | no call | 63 s | 39 s |
| His teammates have it | no call | 87 s | 107 s |
| Completed passes, for and against | no call | 32–32 | 36–25 |
| Our shots, on target | no call | 22, 6 | 22, 7 |
| Goals | no call | 3–1 | 4–1 |

- **No gain for the team that we can show.** The share rose by 0.7 points. Ten starts got better, seven worse and one stayed the same (p = 0.89). We had said 6 points, so we were far too hopeful.
- **What he won, his teammates lost.** He had the puck 24 seconds more and they had it 19 seconds less. The other team lost only 6.
- **He goes nowhere with it.** For every second he held it he got it 0.2 metres farther from the net [−1.6, 1.2]. Edge got it [3.0 metres closer](../up_ice/README.md) [1.1, 4.5].
- **So winning the puck is not enough.** The next brain has to carry it up the ice or give it to somebody who can. We build that on D01 to D06 and leave these 18 starts alone.

### Prediction, written before any real match

Against Rush, D01 to D06, both colors, 30 seconds. Edge and Stride are the published runs.

| 2v2 with goalies | Edge | Stride | Gather Lines, predicted |
|:--|--:|--:|--:|
| **He is first (main measure)** | 15 of 40 | 16 of 40 | **60% (48 to 72%)** |
| Nobody within 3 s | 12 | 11 | 5 (2 to 8) |
| Mean wait | 1.52 s | 1.48 s | 1.2 s (1.0 to 1.4) |
| Team control, seconds per minute | 4.9 | 4.9 | 8 (6 to 13) |

- **Should not get worse:** control by his teammates (11.5 seconds in all), our shots (2 and 3) and shots against (3 and 2).
- **Watch D04 with our brain in red, from 3.9 seconds.** Edge and Stride both leave a loose puck 5 metres away for three seconds.
- **We are wrong if** he is first in 45% or less, or if team control is not above 4.9.
- **Six starts can miss it.** A gain of 20 points shows up in 43% of runs with 6 starts and in 84% with 18.

**5v5 is only a check for harm.** Edge was first in 10 of 24 and Stride in 9 of 22. We expect 47% (30 to 65%) and team control within 2 seconds per minute of Stride's 8.3. Seeing even 10 points would take about 100 starts. Stop if control by his teammates falls below 21 seconds (Stride 27.9) or shots against reach 10 (Stride 5).

SHA-256 from the check: `cc6f1e2bbc73ad03bdefe1f37c577ba3a032209dab71d261d1234bfd18f07d73`

```sh
python -m phl_brains check research/line_pickup/gather-lines.brain.json
python -m phl_brains match play research/line_pickup/gather-lines.brain.json --against rush --format 2v2-g --set dev --build B1692 --tapes --out local/lines-2v2-g
python -m phl_brains match play research/line_pickup/gather-lines.brain.json --against rush --format 5v5 --set dev --build B1692 --tapes --out local/lines-5v5
```

Then count the approaches the same way as above:

```sh
python -m progress.collect lines-2v2-g local/lines-2v2-g research/line_pickup/gather-lines.brain.json --against rush
python -m progress.collect lines-5v5 local/lines-5v5 research/line_pickup/gather-lines.brain.json --against rush
python -m research.line_pickup.run local/review/lines-2v2-g local/review/lines-5v5
```

### What simulations say

Everything in this part is **simulated**, not matches. You cannot reproduce it from this folder, and `run.py` does not repeat it. Brackets are 95% intervals from drawing whole games.

**Recorded races.** The house player and the brain steer one skater for 2.5 seconds. The other nine follow a recorded human game.

| Simulated | Stride | Gather, allowed with teammates | Gather Lines | Lines minus Stride |
|:--|--:|--:|--:|--:|
| 5v5, 120 starts: time to the puck | 1.28 s | 1.27 s | 1.15 s | −0.14 s [−0.24, −0.05] |
| 5v5: there before the rival | 52% | 47% | 56% | +4 points [−1, +9] |
| 2v2, 80 starts: time to the puck | 1.38 s | 1.17 s | 1.10 s | −0.29 s [−0.46, −0.12] |
| 2v2: there before the rival | 42% | 50% | 50% | +8 points [0, +16] |

We tuned the brain on the games behind the 2v2 rows. The 5v5 rows use other games, which we looked at for three versions of the brain.

**The [pond](../../benchmarks/pond/README.md), an earlier version, one repeat.** All players react. Each start is a loose puck from a human game, followed for 6 seconds, with Rush on the other side.

| Simulated, team control per start | Stride | Gather Lines | Change |
|:--|--:|--:|--:|
| 2v2, the puck is his, 60 starts | 0.29 s | 1.05 s | +0.76 s [0.43, 1.12] |
| 5v5, the puck is his, 60 starts | 0.70 s | 0.94 s | +0.24 s [−0.07, 0.65] |
| 5v5, the puck is a teammate's, 40 starts | 0.70 s | 0.84 s | +0.13 s [−0.07, 0.40] |

- **2v2 looks good for the team.** Control went up in 35 starts and down in 9.
- **5v5 is not settled.** Five of the 60 starts give the whole gain, and his teammates had the puck a little less.
- **He stays away when he should.** With the puck nearest to a teammate, 26 of 40 films came out the same as with Stride.
- **Shots did not rise.** All three rows together had 18 with Stride and 12 with Gather Lines.
- In whole 2v2 shifts from D01 to D06 the pond had Stride first in 15 of 44 approaches, close to the real 16 of 40. It had Gather Lines first in 30 of 45.

## What failed

- **Just letting Gather run with teammates.** In the simulated 5v5 races it was no faster than Stride and lost more pucks to the rival.
- **The same switch with Gather's fixed stick.** Only 0.04 seconds faster than Stride in 80 simulated races. Aiming the stick made the difference.
- **Training the network again.** Six tries, one of them stopped early, on real team races, with a price for coming second, and by copying the best keys a search could find. None beat Gather's own network.
- We also tried about 12 ways to aim the stick, 7 settings of the switch and 4 limits for sliding.

## Limits

- **One set of matches in each format, against one opponent.** Nobody has repeated them.
- **Few starts.** Each bot row is six starts from both sides, always against Rush.
- **He wins pucks and does not know what comes next.** We expect no more shots.
- **More bumping.** In the simulated 5v5 races he ran into another skater in 7% of the starts, against 2% with Stride.
- **We chose the distances and speeds that make a puck his.** The films only show the blade from above.
- **It does not fit into one file with [Route](../../examples/ROUTE.md).** Together they need nine memory cells, and a brain has eight. Use Gather or Route in 1v1.

## Run it again

NumPy and packs 1 to 12. It takes about a minute once the games are cached, and writes [results.json](results.json). The second line builds the brain from Gather, byte for byte, with Python alone.

```sh
python -m pip install numpy==2.3.5
python -m research.line_pickup.make_lines
python -m phl_brains data --pack 1 2 3 4 5 6 7 8 9 10 11 12
python -m research.line_pickup.run
```

G113 to G120 in pack 12 are closed for new work now, so please do not run this to choose anything.
