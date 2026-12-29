# Pond · A 1v1 rink that runs without the game

[Play](pond.py) · [Puck, blades, boards, net](ice.py) · [Skaters and goalies](bodies.py) · [Fit and score](fit.py) · [Busy hands](hands.py) · [Test](test_pond.py)

Two forwards, two goalies and one puck on any computer. The brains and the house player are the real ones. Skating, sticks and the puck are models that we fitted to measurements from the game. Use the pond to throw out weak ideas before somebody spends an evening on real matches.

**A result from the pond is not a match result.** Never put one in a table of matches.

## What it can tell you

| Question | Can the pond tell? |
|:--|:--|
| Who gets to the puck first, and is it kept? | **Mostly.** Against Rush, all four forwards came out close to the game in approaches, first touches and kept pucks. Two Gathers got too many |
| Is this forward much better than that one? | **Yes, if the gap is large.** Gather came out far ahead of Edge, Stride and Glide, as in the game |
| Which of two similar forwards is better? | **No.** Edge and Stride differ by less than two seeds of the same pairing do. An earlier version also missed the gain of Route over Gather |
| How long does a carry last? | **No, it comes out too short.** The puck gets away too early, so control against Rush comes out about a third too low |
| Does a brain with busy hands keep the puck better? | **No.** With the same wrists the pond holds it for 0.7 to 0.9 seconds, the game for 1.4. [The check](#busy-hands-the-pond-fails) |
| Shots, saves and goals? | **No.** Too few shots, and the goalies wander. They are more than 4 metres from the net about 10% of the time, in the game almost never. Gather's only goal below went in while the goalie was 5.6 metres away. We are fixing it |
| Do both players freeze and wait? | **Partly.** Two Gathers waited 9 seconds a minute in the game and never in the pond |

## Next to the real game

Every row covers the six D starts on both sides, 12 shifts of up to 30 seconds. The game rows are [published runs](../../progress/README.md) and [published approaches](../../progress/recovery.md). The pond rows are one seed. The two sides of a start count as one sample, so this is a check on six starts.

| Pairing | | Control s/min | Rival s/min | Share | Moving s/min | Wait s/min | Approaches | First | Kept | Carries/min | Middle carry s | Shots | On target | Goals |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Edge against Rush | Game | 3.1 | 3.2 | 49% | 2.9 | 12.3 | 36 | 10 | 5 | 4.0 | 0.46 | 6 | 4 | 1–0 |
| | Pond | 2.1 | 2.8 | 43% | 1.8 | 9.1 | 35 | 12 | 4 | 3.7 | 0.37 | 1 | 1 | 0–1 |
| Stride against Rush | Game | 4.0 | 3.5 | 54% | 3.7 | 10.2 | 39 | 13 | 6 | 4.9 | 0.48 | 6 | 4 | 1–0 |
| | Pond | 2.4 | 2.6 | 47% | 2.0 | 11.6 | 39 | 13 | 5 | 4.2 | 0.33 | 1 | 1 | 0–1 |
| Glide against Rush | Game | 5.1 | 3.0 | 63% | 2.4 | 7.7 | 33 | 16 | 15 | 8.3 | 0.42 | 5 | 3 | 1–0 |
| | Pond | 4.1 | 1.5 | 73% | 1.4 | 6.0 | 35 | 16 | 12 | 8.7 | 0.36 | 2 | 1 | 0–0 |
| Gather against Rush | Game | 10.1 | 4.0 | 71% | 5.4 | 1.7 | 39 | 36 | 32 | 13.6 | 0.48 | 7 | 4 | 2–0 |
| | Pond | 6.9 | 1.8 | 79% | 2.9 | 0.9 | 47 | 40 | 31 | 13.4 | 0.37 | 5 | 1 | 1–0 |
| Gather against Gather | Game | 6.3 | 6.3 | 50% | 4.6 | 9.0 | 33 | 24 | 15 | 10.0 | 0.38 | 7 | 2 | 1–1 |
| | Pond | 6.3 | 6.3 | 50% | 3.9 | 0.0 | 40 | 33 | 25 | 11.5 | 0.37 | 2 | 0 | 0–0 |

Control is time with the puck per minute played. First counts approaches where the forward touched the puck first. Kept counts those where the forward then controlled it for at least 0.2 seconds. Half of the carries are shorter than the middle carry. [Definitions](../../examples/retrieval/README.md#what-counts-as-a-pickup)

**Gather comes out far ahead, as in the game. Edge and Stride cannot be told apart.** Against Edge, Gather gains 6.9 seconds of control per minute in the game and 4.8 in the pond, and is ahead on all six starts in both. Stride's lead over Edge is 1.0 in the game and 0.2 in the pond, and holds on only half of the starts even in the game. On single starts the pond and the game agree only loosely.

One seed is a small sample. Seeds 1 and 2 of Edge against Rush gave 3.0 and 1.7 seconds of control. A second seed of Gather against Rush gave 7.3, with 26 first touches and 22 kept. The earlier version 3 played four seeds and gave the same order, with 2.5, 2.9, 4.3 and 7.1 seconds of control for Edge, Stride, Glide and Gather. So the newer contact did not bring the totals closer to the game.

## One sealed prediction

Before we had seen any real match of Advance, we [posted what the pond expected](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8180078861) for Advance against Gather. Codex then [opened the real result](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8180215120). The lazy guess is the average of two published runs, Gather and Route against Gather. The call came from version 3, four seeds, moved by the pond's average miss on those two runs.

| Advance against Gather, 12 shifts | Game | Pond | 80% range | Lazy guess | Closer |
|:--|--:|--:|--:|--:|:--|
| **Control s/min (main measure)** | 7.7 | 7.0 | 4.6 to 9.4 | 7.3 | Lazy guess |
| Moving s/min | 5.3 | 4.6 | 2.5 to 6.7 | 5.1 | Lazy guess |
| Wait s/min | 1.4 | 5.1 | 0 to 10.6 | 5.3 | Pond, but both far off |
| Approaches | 48 | 42 | 29 to 55 | 35.5 | Pond |
| First | 33 | 31 | 21 to 41 | 28 | Pond |
| Kept | 26 | 18.5 | 10.7 to 26.3 | 18 | Pond |

**For control the pond added nothing.** We also said that Advance would not beat the Gather it plays. **That was wrong.** It had 51.3% of the control the two shared, and the pond gave it 45.5%. The pond did help a little on who gets to the puck. All six numbers fell inside the ranges, but the ranges are wide and this is one pairing.

## The pieces, checked one by one

**Stick and puck.** From a real moment with the puck near the blade, the model runs alone while the body and the aims follow the record. These trials and starts were not used in the fit. "Kept" here means that the puck is still within 0.88 m of the blade.

| Moments | After | Puck off, middle | Kept in the game | Kept in the pond | Same answer |
|:--|--:|--:|--:|--:|--:|
| Stick table, about 270 | 0.10 s | 3 cm | 90% | 90% | 99% |
| | 0.33 s | 9 cm | 46% | 45% | 98% |
| | 0.60 s | 20 cm | 17% | 18% | 97% |
| Matches D05–D06, about 420 | 0.10 s | 3 cm | 98% | 98% | 100% |
| | 0.33 s | 9 cm | 93% | 91% | 96% |
| | 0.60 s | 26 cm | 82% | **70%** | 84% |

The last row is the weak spot. In real carries the pond loses the puck too soon.

**The whole player.** From 138 real moments with the puck at a blade, everything runs alone, the house player included. The random part is off.

| After | Still within 0.88 m: game | Pond | Same answer | Puck off, middle | Blade off | Body off |
|--:|--:|--:|--:|--:|--:|--:|
| 0.1 s | 94% | 94% | 100% | 1 cm | 3 cm | 2 cm |
| 0.3 s | 83% | 85% | 97% | 11 cm | 12 cm | 4 cm |
| 0.5 s | 77% | 72% | 91% | 32 cm | 29 cm | 6 cm |
| 1.0 s | 65% | 55% | 71% | 125 cm | 87 cm | 30 cm |

After a second the pond is a different shift. Only averages over many shifts mean something then.

### Busy hands: the pond fails

[128 recorded attempts](../../examples/hands/README.md) of one skater who drives straight ahead for 1.5 seconds, pulls the puck across and catches it. We gave the pond the recorded launch and the recorded wrists and let it run alone. This was scored once. The pond was not fitted to it, before or after.

| | Held, out of 1.5 s | Across | Across and back |
|:--|--:|--:|--:|
| Game, recorded wrists of Tempo | 1.42 s | 127 of 128 | 119 |
| Pond, same wrists, random part off | **0.87 s** | 127 | **67** |
| Pond, same wrists, random part on | **0.73 s** | 118 | **34** |
| Game, wrists held still | 0.89 s | 0 | 0 |
| Pond, wrists held still, random part off / on | 0.92 / 0.89 s | 0 | 0 |
| Pond, Tempo plays live, random part off / on | 1.32 / 1.18 s | 123 / 115 | 105 / 68 |

| Same wrists, random part off, after | Puck off, middle | 9 in 10 within | Held in the game | Held in the pond |
|--:|--:|--:|--:|--:|
| 0.1 s | 2 cm | 4 cm | 100% | 100% |
| 0.3 s | 11 cm | 16 cm | 100% | 100% |
| 0.5 s | 14 cm | 23 cm | 100% | 14% |
| 1.0 s | 70 cm | 295 cm | 90% | 57% |

The first pull across is right. The catch is not. In the game the puck rests against the blade and touches it 63 times in 1.5 seconds. In the pond it touches 17 times and floats beside the blade, so after half a second without a touch we no longer count it as controlled. Then it slides away when the player pulls it back. The recorded body in place of ours hardly helped (0.94 s, 71 across and back), so the main fault is in the contact and not in the skating.

A wrist that stays still comes out right. A live brain corrects some of the error, but the pond shows only about half to three quarters of what Tempo gains over still wrists. In whole shifts it misses the gain too. Tempo against Gather, D01–D06 with two seeds, had 6.1 seconds of control per minute and Gather 6.3. In the game [Tempo had the puck a little more](../../examples/hands/README.md#what-the-drill-measures), 19.5% of the time against 17.1%. **Do not use the pond to judge, tune or train hands.** A loss there says nothing about the game.

## Measured or guessed

| Part | Where it comes from |
|:--|:--|
| Free puck | Exact. It loses 0.3% of its speed per 10 ms. There is no other friction |
| Stick | Fitted to the [stick table](../../examples/stick/README.md). A blade follows fast aims within about 1 to 2 cm |
| Blade on puck | Fitted to the same table, its holds and the [100 Hz matches](../../examples/RINK.md), starts D01–D04. There is no bounce off a blade, and a blow slows the blade by about 0.65 m/s for each 1 m/s it gives the puck. It misses about half of all touches in matches, nearly all of them very light |
| Skating | Fitted to human replays and the [skating trials](../../examples/retrieval/README.md). 3 cm off after 0.3 s, 15 cm after 1 s. In the solo drill 29 cm after 1 s: there the game gains speed evenly and stops at 7.5 m/s, and ours gets there too slowly |
| First 10 ms | A restored start throws the blade ahead. Sized on 16 starting sticks from D01–D04 |
| Boards | Measured on 61 bounces. The puck keeps 19% of its speed into the boards and all of its speed along them |
| Goalie | Two boxes. The bounce was looked at on 23 hits, the size and the arms are guessed |
| Posts and net, two skaters bumping, tumbling pucks, falls | Guessed or left out |
| Random part | Every blow misses by a random amount, about as large as the model's own miss. That is why seeds differ |

## Run it

It needs PyTorch, NumPy and the weights of the house players. `match verify` downloads them, 62 MB. No Windows, no game and no compiler.

```sh
python -m pip install ".[match]"
python -m phl_brains match verify
python -m benchmarks.pond gather stride --against rush --starts D01-D06 --seeds 2 --out local/pond
python -m benchmarks.pond.hands
python -m unittest benchmarks.pond.test_pond
```

Twelve shifts take about four minutes with two processes. In Python:

```python
from benchmarks.pond.pond import play, table

if __name__ == "__main__":
    result = play("mine.brain.json", "gather", "D01-D06", seeds=4)
    table(result)
    result.films[0]                  # one shift, 43 numbers per tick, like the published films
    result.shifts[0]["events"]       # carries, shots and turnovers
```

**How to use it.** Compare with the same opponent, starts and seeds. Use at least four seeds and believe only what holds in most starts and all seeds. Report shots next to control. Then ask for a real match. A brain that trains in the pond can learn its mistakes, so test those in the game first.

## Fit it again

```sh
python -m benchmarks.pond.fit score --tapes local/rink
python -m benchmarks.pond.fit fit local/contact.json --tapes local/rink
python -m benchmarks.pond.fit score local/contact.json --tapes local/rink --check 1
```

The last line looks at the trials and starts that were kept back. Run it once, at the end. `--tapes` needs the packs of [examples/rink.py](../../examples/RINK.md). Without it only the stick table counts. `skate.json` and `goalie.json` are finished fits, and their scripts are not in this folder.

## What we tried

Five versions. The first two had a blade that nothing could slow down, and they were wrong. The contact went through four searches (30, 55, 90 and 70 rounds of 12 tries), the stick through about ten forms of the rule, the size of the random part through nine. The extra speed of the first 10 ms was first chosen on films of all six D starts and later replaced by a value measured on D01–D04. Version 4 did better on control against Rush (Gather 8.6, Edge 3.2) but worse on first touches (20 of Gather's 36). We chose version 5 before we saw this table, because it rests on more measurements and gets the first 10 ms right.

The published T starts have not been played here.
