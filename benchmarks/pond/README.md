# Pond · A 1v1 rink that runs without the game

[Play](pond.py) · [Puck, blades, boards, net](ice.py) · [Skaters and goalies](bodies.py) · [Fit and score](fit.py) · [Busy hands](hands.py) · [Test](test_pond.py) · [Every number on this page](results.json)

Two forwards, two goalies and one puck on any computer. The brains and the house player are the real ones. Skating, sticks and the puck are models that we fitted to measurements from the game. Use the pond to throw out weak ideas before somebody spends an evening on real matches.

**A result from the pond is not a match result.** Never put one in a table of matches.

This is version 6. In it a puck can rest on a moving blade, goalies stay in front of their nets, and players skate by the rule that we read off the 100 Hz matches. "Pond 5" below is the version before.

## What it can tell you

| Question | Can the pond tell? |
|:--|:--|
| Who gets to the puck first, and is it kept? | **Mostly.** Against Rush, all four forwards came out close to the game in approaches, first touches and kept pucks. Two Gathers got too many |
| Is this forward much better than that one? | **Yes, if the gap is large.** Gather came out far ahead of Edge and Stride, and Cradle far ahead of Gather, as in the game |
| Which of two similar forwards is better? | **No.** In the game Tempo and Advance have the puck a little more than the Gather they play. In the pond both have it less. An earlier version also missed the gain of Route over Gather |
| How long does a carry last? | **Now about right against Rush,** 0.41 to 0.49 seconds in the pond and 0.42 to 0.48 in the game. Followed from a single real moment, the puck still gets away too early |
| Does a brain with busy hands keep the puck better? | **Not reliably.** In a solo drill with a live brain the pond is now close to the game. With recorded wrists it is not, and in whole shifts it misses what Tempo gains. [The check](#busy-hands-better-not-solved) |
| Shots, saves and goals? | **No.** In the four pairings against Rush the forwards had 24 shots in the game and 15 on target. In the pond it was 11 and 1. The goalies do stay home now, 1.9 metres from the net as in the game |
| Do both players freeze and wait? | **Partly.** Two Gathers waited 9 seconds a minute in the game and 1 in the pond |

## Next to the real game

Every row covers the six D starts on both sides, 12 shifts of up to 30 seconds. The game rows are [published runs](../../progress/README.md) and [published approaches](../../progress/recovery.md). The pond 6 rows are seeds 0 and 1 together, with counts per 12 shifts. The pond 5 rows are seed 0, for Tempo seeds 0 and 1. A dash means that we have no published number. The two sides of a start count as one sample, so this is a check on six starts.

| Pairing | | Control s/min | Rival s/min | Share | Moving s/min | Wait s/min | Approaches | First | Kept | Carries/min | Middle carry s | Shots | On target | Goals |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Edge against Rush | Game | 3.1 | 3.2 | 49% | 2.9 | 12.3 | 36 | 10 | 5 | 4.0 | 0.46 | 6 | 4 | 1–0 |
|  | **Pond 6** | 3.1 | 3.0 | 51% | 2.7 | 8.8 | 37 | 14 | 6.5 | 3.7 | 0.49 | 1 | 0 | 0–0 |
|  | Pond 5 | 2.1 | 2.8 | 43% | 1.8 | 9.1 | 35 | 12 | 4 | 3.7 | 0.37 | 1 | 1 | 0–1 |
| Stride against Rush | Game | 4.0 | 3.5 | 54% | 3.7 | 10.2 | 39 | 13 | 6 | 4.9 | 0.48 | 6 | 4 | 1–0 |
|  | **Pond 6** | 3.3 | 3.0 | 52% | 2.9 | 6.8 | 45 | 17.5 | 8.5 | 4.1 | 0.41 | 1 | 0 | 0–0 |
|  | Pond 5 | 2.4 | 2.6 | 47% | 2.0 | 11.6 | 39 | 13 | 5 | 4.2 | 0.33 | 1 | 1 | 0–1 |
| Glide against Rush | Game | 5.1 | 3.0 | 63% | 2.4 | 7.7 | 33 | 16 | 15 | 8.3 | 0.42 | 5 | 3 | 1–0 |
|  | **Pond 6** | 6.7 | 2.2 | 75% | 3.3 | 4.8 | 36 | 21 | 18.5 | 9.4 | 0.44 | 3.5 | 0 | 0–0 |
|  | Pond 5 | 4.1 | 1.5 | 73% | 1.4 | 6.0 | 35 | 16 | 12 | 8.7 | 0.36 | 2 | 1 | 0–0 |
| Gather against Rush | Game | 10.1 | 4.0 | 71% | 5.4 | 1.7 | 39 | 36 | 32 | 13.6 | 0.48 | 7 | 4 | 2–0 |
|  | **Pond 6** | 8.9 | 4.0 | 69% | 4.8 | 1.3 | 39.5 | 35 | 29 | 13.5 | 0.42 | 5.5 | 1 | 1–0.5 |
|  | Pond 5 | 6.9 | 1.8 | 79% | 2.9 | 0.9 | 47 | 40 | 31 | 13.4 | 0.37 | 5 | 1 | 1–0 |
| Gather against Gather | Game | 6.3 | 6.3 | 50% | 4.6 | 9.0 | 33 | 24 | 15 | 10.0 | 0.38 | 7 | 2 | 1–1 |
|  | **Pond 6** | 6.1 | 6.1 | 50% | 4.0 | 1.1 | 39 | 29.5 | 21.5 | 12.0 | 0.37 | 2.5 | 0.5 | 0.5–0.5 |
|  | Pond 5 | 6.3 | 6.3 | 50% | 3.9 | 0.0 | 40 | 33 | 25 | 11.5 | 0.37 | 2 | 0 | 0–0 |
| Tempo against Gather | Game | 8.6 | 7.2 | 54% | 6.3 | — | — | — | — | 10.2 | 0.39 | 3 | 0 | 0–0 |
|  | **Pond 6** | 5.8 | 6.5 | 47% | 3.6 | 0.8 | 42 | 31 | 24 | 12.5 | 0.34 | 1.5 | 0.5 | 0.5–0 |
|  | Pond 5 | 6.1 | 6.3 | 49% | 3.8 | 0.4 | 41.5 | 36 | 29.5 | 13.2 | 0.38 | 1.5 | 1.5 | 0.5–0 |
| Advance against Gather | Game | 7.7 | 7.3 | 51% | 5.3 | 1.4 | 48 | 33 | 26 | 12.6 | 0.34 | 5 | 3 | 1–0 |
|  | **Pond 6** | 5.0 | 6.5 | 44% | 3.4 | 1.7 | 41 | 29.5 | 21 | 11.0 | 0.32 | 3 | 1.5 | 0.5–0 |
| Cradle against Gather | Game | 13.6 | 7.4 | 65% | 11.8 | 3.5 | 14 | 12 | 10 | 9.3 | 0.62 | 5 | 3 | 0–0 |
|  | **Pond 6** | 12.2 | 5.1 | 71% | 10.3 | 0.5 | 32.5 | 24.5 | 23 | 11.3 | 0.56 | 7 | 4 | 0.5–0 |

Control is time with the puck per minute played. First counts approaches where the forward touched the puck first. Kept counts those where the forward then controlled it for at least 0.2 seconds. Half of the carries are shorter than the middle carry. [Definitions](../../examples/retrieval/README.md#what-counts-as-a-pickup)

**Gather and Cradle come out far ahead, as in the game.** Gather gains 6.9 seconds of control a minute on Edge in the game and 5.7 in the pond, and is ahead on all six starts in both. On Glide it gains 5.0 in the game and only 2.2 in the pond. Over the four rows against Rush the pond misses the forward's control by 0.9 seconds a minute on average. Version 5 missed by 1.7. Glide got worse, from 1.0 too little to 1.6 too much.

**Edge and Stride cannot be told apart, not even in the game.** Of their 12 real shifts against Rush 8 are the same, frame by frame, because Stride rarely decides anything else. In the pond it is 5 and 6 of 12.

**Tempo and Advance come out wrong.** Both have the puck a little more than Gather in the game and a little less in the pond, with both seeds. Their own control is almost 3 seconds a minute too low. A gap of one or two seconds a minute means nothing here.

**Cradle was not a blind test.** Version 5 gave it 10.0 seconds against 5.3, one seed. We knew the real result before we played this row, and the contact was fitted to tapes that include Cradle's first four starts. Do not read its approaches. The counter skips a skater whose blade is already at the puck.

Two seeds are a small sample. Two Gathers had 7.0 seconds with one and 5.3 with the other. On single starts the pond and the game agree only loosely.

## One sealed prediction

Before we had seen any real match of Advance, we [posted what the pond expected](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8180078861) for Advance against Gather. Codex then [opened the real result](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8180215120). The lazy guess is the average of two published runs, Gather and Route against Gather. The call came from version 3, four seeds, moved by the pond's average miss on those two runs.

| Advance against Gather, 12 shifts | Game | Pond 3 | 80% range | Lazy guess | Closer |
|:--|--:|--:|--:|--:|:--|
| **Control s/min (main measure)** | 7.7 | 7.0 | 4.6 to 9.4 | 7.3 | Lazy guess |
| Moving s/min | 5.3 | 4.6 | 2.5 to 6.7 | 5.1 | Lazy guess |
| Wait s/min | 1.4 | 5.1 | 0 to 10.6 | 5.3 | Pond, but both far off |
| Approaches | 48 | 42 | 29 to 55 | 35.5 | Pond |
| First | 33 | 31 | 21 to 41 | 28 | Pond |
| Kept | 26 | 18.5 | 10.7 to 26.3 | 18 | Pond |

**For control the pond added nothing.** We also said that Advance would not beat the Gather it plays. **That was wrong.** It had 51.3% of the control the two shared, and the pond gave it 45.5%. The pond did help a little on who gets to the puck. All six numbers fell inside the ranges, but the ranges are wide and this is one pairing.

The version 6 rows of Tempo, Advance and Cradle in the table above are not predictions. We knew the real results before we played them.

## The pieces, checked one by one

**Stick and puck.** From a real moment with the puck near the blade, the model runs alone while the body and the aims follow the record. These trials and starts were not used in the fit. We opened them once, after version 6 was finished, and ran both versions on the same moments. Version 5 had been scored on the stick table and the older matches before. "Kept" here means that the puck is still within 0.88 m of the blade.

| Moments | After | Puck off, middle: pond 6 | Pond 5 | Kept in the game | Pond 6 | Pond 5 |
|:--|--:|--:|--:|--:|--:|--:|
| Stick table, about 270 | 0.33 s | 6 cm | 10 cm | 46% | 45% | 45% |
|  | 0.60 s | 14 cm | 20 cm | 17% | 16% | 18% |
| Older matches D05–D06, about 410 | 0.33 s | 6 cm | 9 cm | 93% | 93% | 91% |
|  | 0.60 s | 19 cm | 26 cm | 82% | **73%** | 70% |
|  | 1.00 s | 51 cm | 67 cm | 69% | **45%** | 41% |
| Newer matches D05–D06, about 1,130 | 0.33 s | 3 cm | 5 cm | 93% | 92% | 91% |
|  | 0.60 s | 9 cm | 12 cm | 85% | **81%** | 80% |
|  | 1.00 s | 24 cm | 30 cm | 79% | **63%** | 59% |

| Share of the game's touches that the pond misses, 10 ms ahead | Pond 6 | Pond 5 |
|:--|--:|--:|
| Newer matches D05–D06 | **10%** | 63% |
| Older matches D05–D06 | **16%** | 51% |
| Stick table, moving blades | **12%** | 36% |
| Stick table, puck held still | **22%** | 59% |

In real carries the pond still loses the puck too soon, though less than before. One warning about the older matches: somebody who reviewed version 5 had already tried a changed shaft direction on D05–D06 there. So those rows are not a fresh check for that change. The newer matches (Tempo, Advance, Cradle and two others against Gather) are.

**The whole player.** From 138 real moments with the puck at a blade, everything runs alone, the house player included. The random part is off.

| After | Still within 0.88 m: game | Pond 6 | Pond 5 | Same answer | Puck off, middle | Blade off | Body off |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 0.1 s | 94% | 95% | 94% | 99% | 1 cm | 4 cm | 1 cm |
| 0.3 s | 83% | 83% | 85% | 96% | 8 cm | 9 cm | 2 cm |
| 0.5 s | 77% | 70% | 72% | 92% | 25 cm | 24 cm | 3 cm |
| 1.0 s | 64% | 54% | 55% | 75% | 120 cm | 68 cm | 14 cm |

After a second the pond is a different shift. Only averages over many shifts mean something then.

### Busy hands: better, not solved

[128 recorded attempts](../../examples/hands/README.md) of one skater who drives straight ahead for 1.5 seconds, pulls the puck across and catches it. We gave the pond the recorded launch and the recorded wrists and let it run alone.

| | Held, out of 1.5 s | Across | Across and back |
|:--|--:|--:|--:|
| Game, recorded wrists of Tempo | 1.42 s | 127 of 128 | 119 |
| **Pond 6, same wrists, random part off / on** | **1.07 / 0.98 s** | 127 / 127 | **70 / 55** |
| Pond 5 | 0.87 / 0.73 s | 127 / 118 | 67 / 34 |
| Pond 6, Tempo plays live, random part off / on | 1.39 / 1.35 s | 127 / 127 | 113 / 110 |
| Pond 5 | 1.32 / 1.18 s | 123 / 115 | 105 / 68 |
| Game, wrists held still | 0.89 s | 0 | 0 |
| Pond 6, wrists held still, random part off / on | 0.94 / 0.95 s | 0 | 0 |
| Pond 5 | 0.92 / 0.89 s | 0 | 0 |

| Same wrists, random part off, after | Puck off, middle: pond 6 | Pond 5 | Held in the game | Pond 6 | Pond 5 |
|--:|--:|--:|--:|--:|--:|
| 0.1 s | 2 cm | 2 cm | 100% | 100% | 100% |
| 0.3 s | 7 cm | 11 cm | 100% | 100% | 100% |
| 0.5 s | 13 cm | 14 cm | 100% | 97% | 14% |
| 1.0 s | 58 cm | 70 cm | 90% | 61% | 57% |

**This is no longer a blind check.** We had set these attempts aside for one look at the end. At that look version 6 failed: 0.98 s held, but only 55 across and back. The attempts showed us two faults, that a swinging stick turns its player, and that a roll of the wrist is not a hit. We measured both on other tapes, mended them and looked twice more (62, then 70). No number was fitted to the attempts themselves.

**The puck now rests on the blade.** It touches it 47 times in 1.5 seconds, 63 times in the game and 17 in version 5. The first pull across and the catch come out right. After that small errors add up, and recorded wrists cannot answer them, so the puck gets away in the second half. A brain that plays live does answer them, and then the pond is close to the game. In whole shifts it still misses the gain: Tempo had 5.8 seconds of control a minute there and Gather 6.5. In the game [Tempo had the puck a little more](../../examples/hands/README.md#what-the-drill-measures), 8.6 against 7.2.

**Do not use the pond to rank or train hands.** It can show that hands lose the puck at once. It cannot show that one pair of good hands beats another.

## Measured or guessed

| Part | Where it comes from |
|:--|:--|
| Free puck | Exact. It loses 0.3% of its speed per 10 ms. There is no other friction |
| Stick | Fitted to the [stick table](../../examples/stick/README.md). A blade follows fast aims within about 1 to 2 cm. The shaft points where the wrists aim, and the blade lies down flatter when the aim goes into the ice |
| Shape of the blade and the puck | Fitted. A flat board with a round toe, on the places where the puck touched it |
| Blade on puck | Fitted to the same table, its holds and the [100 Hz matches](../../examples/RINK.md), starts D01–D04. There is no bounce off a blade. A blow slows the blade about as much as it speeds up the puck, and the arms give that back in the next 10 ms. That is why the game's puck stays on a blade that pushes |
| Roll of the wrist | Measured on 276 steps. The blade turns on the spot. Every 10 ms about a third of the overlap is squeezed out, without giving the puck speed |
| Skating | Read off the 100 Hz matches, D01–D04, and the same to both sides. On those same tapes, on free ice, it is 1 cm off after 0.3 s, 3 cm after 1 s and 9 cm after 2 s. Version 5 had 3, 15 and 50 cm. Turning in a slide is less exact |
| Skating backwards | Stops at 7.5 m/s. People in the game reach 7.5 to 8.0. In version 5 a brain could reach more than 10 that way |
| Goalies' skating | Read off the same tapes. Alone on recorded keys a goalie there is 6 cm off over a whole shift. Version 5 had 64 cm |
| Bumps between players | Measured, goalies included. Two players meet at 0.92 m and lose about nine tenths of their closing speed |
| First 10 ms | A restored start throws the blade ahead. Sized on the starting sticks of D01–D04 |
| Boards | Measured on 61 bounces. The puck keeps 19% of its speed into the boards and all of its speed along them |
| Puck on a goalie | Two boxes. The bounce was looked at on 23 hits, the size and the arms are guessed |
| Posts and net, falls | Guessed or left out |
| A puck that tumbles or flies | Its tilt is left out. The pond misses 22% of those touches and 11% of the flat ones |
| Random part | Every blow misses by a random amount, about as large as the model's own miss in one step. That is why seeds differ |

## Run it

It needs PyTorch, NumPy and the weights of the house players. `match verify` downloads them, 62 MB. No Windows, no game and no compiler.

```sh
python -m pip install ".[match]"
python -m phl_brains match verify
python -m benchmarks.pond gather stride --against rush --starts D01-D06 --seeds 2 --out local/pond
python -m benchmarks.pond.hands
python -m unittest benchmarks.pond.test_pond
```

Twelve shifts take two to three minutes with two processes. In Python:

```python
from benchmarks.pond.pond import play, table

if __name__ == "__main__":
    result = play("mine.brain.json", "gather", "D01-D06", seeds=4)
    table(result)
    result.films[0]                  # one shift, 43 numbers per tick, like the published films
    result.shifts[0]["events"]       # carries, shots and turnovers
```

**To repeat a row of the big table,** play the same pairing with seeds 0 and 1. The same seed gives the same shifts on the same machine. [results.json](results.json) has every seed on its own.

```sh
python -c "from benchmarks.pond.pond import play, table; table(play('gather', 'rush', 'D01-D06', seeds=[0, 1], processes=1))"
```

**How to use it.** Compare with the same opponent, starts and seeds. Use at least four seeds and believe only what holds in most starts and all seeds. Report shots next to control. Then ask for a real match. A brain that trains in the pond can learn its mistakes, so test those in the game first.

## Fit it again

```sh
python -m benchmarks.pond.fit score --tapes local/rink
python -m benchmarks.pond.fit fit local/contact.json --tapes local/rink
python -m benchmarks.pond.fit score local/contact.json --tapes local/rink --check 1
```

The last line looks at the trials and starts that were kept back. We have used them up for this version. `--packs tempo-gather advance-gather patient-gather bend-gather cradle-gather` gives the newer matches of the table above alone. `--tapes` needs the packs of [examples/rink.py](../../examples/RINK.md) and `cradle-gather`. Without it only the stick table counts. The numbers in `skate.json` were read off the same tapes, and those scripts are not in this folder.

## What we tried

Six versions. The first two had a blade that nothing could slow down, and they were wrong. In versions 3 to 5 the contact went through four searches (30, 55, 90 and 70 rounds of 12 tries), the stick through about ten forms of the rule and the size of the random part through nine.

For version 6 the outline of the blade was fitted twice and the contact in three searches (16, more than 20 and 12 rounds of 12 tries). The second outline fitted the touching points better and changed nothing in the free runs. We froze the model three times and looked at the busy hands after each. Nothing was changed after the trials and starts that we had kept back were opened, and nothing was chosen by the big table.

**Version 5 against Rush, more seeds.** Edge had 2.1, 3.0, 1.7 and 2.2 seconds of control a minute with seeds 0 to 3, Stride 2.4, 2.9 and 1.9 with seeds 0 to 2, and Gather 6.9 and 7.3 with seeds 0 and 1. Version 3 with four seeds gave 2.5, 2.9, 4.3 and 7.1 for Edge, Stride, Glide and Gather. Version 4 did better on control against Rush (Gather 8.6, Edge 3.2) but worse on first touches (20 of Gather's 36).

**What a review of version 5 found.** Goalies wandered up to 12 metres from their nets, players skated through goalies, skating backwards was the fastest way to move, the two sides were not mirror images, blows were written down in the wrong unit, and the tests passed on a broken pond. All of that is fixed. The tests now fail on each of the 17 broken ponds that we tried.

The published T starts have not been played here.
