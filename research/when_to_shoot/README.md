# From how far out is it better to keep the puck than to shoot?

**From about 20 to 32 metres.** In 120 human games a team scored within six seconds after 4.3% of the hard shots from there, and after 7.1% of the moments when the skater kept the puck. That is 2.7 points less for the shot [0.9, 4.5]. Inside 20 metres the shot came out ahead, but how far depends on what counts as keeping.

| | |
|---|---|
| Status | Answered for human play. The bot entry has played one set of matches |
| Checked | Recomputed by two reviewers with their own code. The matches of Patient are self-reported |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code |
| Needs the game | No for the tables. Yes for the entry |

## Keep or shoot, by distance

We took all 3,953 hard shots in 120 training games: pucks that left a blade toward the net at 14 m/s or more, by the [match report's rule](../../phl_brains/ctu/tracking.py). The replays do not mark goals, so we count shifts that end with the puck entering a net. For comparison we took one moment a second while a skater had the puck on his stick and did not shoot within the next second. That gives 23,900 moments. Then we asked: did his team score in the next six seconds?

| Puck to net | Moments kept | Hard shots | Goal after keeping | Goal after shooting | Shot minus kept, points | Went straight in |
|:--|--:|--:|--:|--:|--:|--:|
| 0 to 8 m | 118 | 541 | 14.4% | 27.0% | +12.6 [+4.4, +20.4] | 21.8% |
| 8 to 12 m | 270 | 745 | 10.0% | 18.7% | +8.7 [+4.3, +12.9] | 14.4% |
| 12 to 16 m | 652 | 711 | 9.0% | 17.2% | +8.1 [+4.8, +11.6] | 12.2% |
| 16 to 20 m | 1,109 | 482 | 7.9% | 11.2% | +3.3 [+0.1, +6.5] | 8.3% |
| **20 to 25 m** | 2,347 | 357 | **7.8%** | 5.0% | **−2.8 [−5.4, 0.0]** | 2.0% |
| **25 to 32 m** | 2,886 | 293 | **6.4%** | 3.4% | **−3.0 [−5.1, −0.7]** | 1.0% |
| Beyond 32 m | 16,518 | 824 | 1.8% | 2.9% | +1.1 [0.0, +2.3] | 0.2% |

Brackets are 95% intervals from drawing whole games. "Went straight in" counts only the shot itself. The goal columns also count rebounds and everything else that happens in the six seconds.

**The table is kind to the shot close in.** It drops a kept moment when the same skater shoots within the next second. Those are often the best ones, and nobody knows at that moment that a shot is coming. If every moment with the puck counts, the gain from shooting shrinks near the net and stays the same far out:

| Puck to net | Shot minus kept, table above | Every moment counts |
|:--|--:|--:|
| 0 to 8 m | +12.6 [+4.4, +20.4] | +6.3 [−0.8, +13.4] |
| 8 to 12 m | +8.7 [+4.3, +12.9] | +3.5 [0.0, +6.8] |
| 12 to 16 m | +8.1 [+4.8, +11.6] | +2.5 [−0.4, +5.4] |
| 16 to 20 m | +3.3 [+0.1, +6.5] | +1.5 [−1.5, +4.6] |
| **20 to 32 m** | **−2.7 [−4.5, −0.9]** | **−2.8 [−4.5, −1.1]** |

The other way round, count only moments with no shot of his own for three seconds. Then the gap from 20 to 32 metres is gone (+0.3 [−1.5, +2.2]). So keeping the puck out there pays when it leads to a shot soon after, not by itself.

- **The change comes at about 20 metres.** The first band beyond it just touches zero. The two bands together do not.
- **Shots from a wide angle also did better than keeping the puck.** From 8 to 20 metres and more than 45 degrees off the middle, a goal followed 9.5% of the shots and 4.8% of the kept pucks, a gap of 4.7 points [1.7, 8.0]. If every moment counts it is 2.9 [0.3, 5.8].
- **Beyond 32 metres we cannot tell.** Goals are rare both ways.
- **A second count agrees.** With separate code and a stricter idea of a shot (18 m/s or more), a goal followed 4.1% of 740 shots from 20 to 32 metres and 7.2% of the kept pucks. `run.py` does not repeat this count.

## What the bots do

Every published 1v1 run with both goalies on the D starts: ladder-1v1-g, team-1v1-g, stride-1v1, glide-1v1, gather-1v1, pickup-duel, route-gather, route-duel and bend-gather. They hold 98 shifts. 27 are exact copies of another shift, which leaves 71. Runs also share openings, so we count a shot that appears twice once. That leaves 34 shots.

| Puck to net | Shots | On target | Went straight in | Goal within 6 s |
|:--|--:|--:|--:|--:|
| 0 to 8 m | 5 | 5 | 2 | 4 |
| 8 to 20 m | 12 | 5 | 0 | 3 |
| Beyond 20 m | 17 | 7 | 1 | 1 |

Two of the three in the middle row led to the same goal, on a rebound in D02. This is far too little to compare finishing with people. 17 of 34 are from beyond 20 metres, against 37% for people. With 34 shots that gap can be luck.

## The entry: Patient

[patient.brain.json](patient.brain.json) is [Gather](../../examples/GATHER.md) plus one rule. When our skater is alone with the puck on his stick, there is a goalie in the net and he is more than 22 metres from it, the stick may turn 4 degrees per decision and no more. The puck is about 2 metres in front of him, so that is 20 metres for the puck.

That is enough to handle the puck and too slow to shoot it. Closer in, or with an empty net, the [house player](../../guide/house.md) shoots when it likes. The feet are never touched. The rule is off with a teammate on the ice, after a fall and when the puck is in the air.

Why 4 degrees? On the [100 Hz recordings](../../examples/RINK.md) of D01 to D04 the aim jumped at least 9 degrees in one decision shortly before each of the 27 different hard hits. In ordinary carrying it moves more than 4 degrees in 15% of decisions. On D05 and D06, checked once with the rule fixed, the smallest jump before 10 hits was 10 degrees. `run.py` does not repeat this check.

[Its drill report](patient.dev.json) says nothing about this rule: the drill ends when the blade reaches the puck.

### What happened in the game

Codex [played Patient against Gather](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8180413821) on 29 December ([film](https://dalfan4puck.github.io/PHL-Brains/film/patient-gather.html), [paired numbers](../../progress/compare/patient-gather.md)), D01 to D06 from both sides, 336 seconds.

| | Predicted | Patient | The Gather it played | Gather against Gather |
|:--|--:|--:|--:|--:|
| **Control, seconds per minute** | 6.5 to 8.5 | **6.8** | 6.2 | 6.3 |
| Control while moving | – | 4.1 | – | 4.6 |
| Shots | 2 to 5 | 3 | 9 | 7 |
| On target | 0 to 3 | 1 | 3 | 2 |
| Goals | no call | **0** | **3** | 1 each |

- **The prediction held, and the gain is small.** Half a second of control per minute over six starts can be luck. Counted from the 30 Hz replay, its opponent had the puck a hair more.
- **It is not a better forward.** It gave up far shots and got nothing better for them. It lost 0 to 3.
- **D05 shows why.** Patient still had the puck at 5.56 seconds, as we said. But it had skated the wrong way and was 77 metres from the net. Gather had shot from 42. Holding a bad shot only helps a player who then [carries the puck toward the net](../up_ice/README.md).

### Prediction, written before any real match

Patient against Gather, D01 to D06, both colors, 30 seconds.

| | Gather against Gather, published | Patient, predicted |
|:--|--:|--:|
| **Control, seconds per minute (main measure)** | 6.3 | **6.5 to 8.5** |
| Shots | 7 | 2 to 5 |
| On target | 2 | 0 to 3 |

- **We expect more control, not more goals.** Patient gives up shots for time with the puck.
- **Should not get worse:** first touches, waiting, and shots from inside 20 metres.
- **Watch D05 with Patient in red, from 5 seconds.** Gather shot from 41 metres there at 5.56. Patient should still have the puck.
- **We are wrong if** control is below 6.3, or not above the Gather it plays. The rule itself is broken if Patient hits the puck hard from beyond 22 metres with the puck on its stick.

SHA-256 from the check: `624176e8c34e23b0563d2b5853a3a50926e9e477c8b8eef87b5c828e3deed051`

```sh
python -m phl_brains check research/when_to_shoot/patient.brain.json
python -m phl_brains match play research/when_to_shoot/patient.brain.json --against examples/gather.brain.json --format 1v1-g --set dev --build B1692 --tapes --out local/patient-gather
```

### What a simulation says

These numbers are **simulated**, not matches. They come from an early version of [the pond](../../benchmarks/pond/README.md). That version is not in the repository, so you cannot repeat them.

| | Gather | Patient | Change |
|:--|--:|--:|--:|
| Control in 6 s, 80 carries taken from human games, only a goalie | 0.81 s | 1.00 s | +0.19 s [0.03, 0.35] |
| Hard hits from beyond 22 m, per carry | 0.41 | 0.04 | −0.38 [−0.49, −0.26] |
| Carries that got close enough for a good shot | 21% | 21% | 0 points [−11, +11] |
| Control against each other, D starts, two repeats | 5.3 s/min | 7.3 s/min | +1.9 s/min [−0.1, +4.0] |

The last row includes zero, and D06 gives nearly half of it.

## What failed

- **No better chances.** Patient reached the net no more often than Gather. In the 12 published development shifts against Rush, Gather carried the puck 73 times. It came within 15 metres of the net in 19 of them, but in only 4 was it in front of the goal line. That comes first, before any work on aim.
- **Skating at the slot.** Gather with feet that head for a point in front of the net got no more chances. We tried it only in two early simulations that we no longer trust.
- **Holding wide shots too.** Our first rule held every shot that saw little of the net, even from 16 metres. People score from there, so we dropped it.
- **A brain that keeps the puck longer.** In the simulation an unfinished brain of ours had 83% of the control against Gather, and took one shot in 11 minutes. Four ways of steering it to the net or shooting earlier brought no more shots.

## Limits

- **People chose when to shoot.** They may shoot when it looks good and keep the puck when it does not. The table compares what they did. It does not prove what would have happened.
- **These are five-on-five games.** A skater who keeps the puck can pass, and a teammate can take the rebound. In 1v1 both are worth less.
- **Bots lose the puck sooner than people,** so keeping it may be worth less to them than the table says.
- **We chose the cut after looking.** We split the same games by how much of the net the puck sees, by distance, by angle and by room, and looked six and ten seconds ahead. We have not checked new games. Ten of them would hold about 55 shots from 20 to 32 metres, too few to settle it.
- **Patient would have stopped a goal.** The only bot shot from beyond 20 metres that went in was Edge's from 25 metres in D01.

## Run it again

NumPy and packs 1 to 12. It takes about a minute once the games are cached, and writes [results.json](results.json).

```sh
python -m pip install numpy==2.3.5
python -m phl_brains data --pack 1 2 3 4 5 6 7 8 9 10 11 12
python -m research.when_to_shoot.run
```

G113 to G120 in pack 12 are closed for new work now, so please do not run this to choose anything.
