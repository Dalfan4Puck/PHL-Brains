# Winning possession after a turnover

Try a better read of possession on players that can both defend and carry. Then test whether adding the learned skating and wrist choices helps. A player must keep reacting after a successful check, with no restart, role assignment, or oracle. See [the reading exercise](OWNERSHIP.md), [the skating lesson](APPROACH.md), [the answer from the carrier](COUNTER.md) and [the late wrist](LASTCHANCE.md).

## Plan before the first game

Use new starting positions from the same 41 development games as the old draw. Reserve at least 285 source frames around every earlier draw and between new starts in each game. Pick three starts per game with seed 784500 and rotate the entire play for the opposite seat. This gives 246 nine-second shifts. Goals end the shift. The 82 trailing, 82 close and 82 head-on shifts include two related orientations of each position. Count uncertainty across source games. No test games.

For the first comparison, my prediction is that seeing the turnover sooner will give a skater more time on the puck relative to its opponent over a whole shift. Keep both players' wrists, feet, goaltenders and forecasts the same. Start from the earlier two-way skater Switch. Change the possession reader only on the side starting **without** the puck, then instead only on the side starting **with** it. Look at each seat and the sum of these two paired changes, counting both seats equally. Cite the raw seconds, pairing by source game. Include uncovered ice, clean takeaways, clearing the puck when beaten, half-second and sustained holds, escape under pressure, recognizable stickhandling, wall jams, shots and goals. A read that produces more pokes but returns the puck immediately is of limited value.

Keep positions, duration and players frozen for these comparisons. Run a separate integration comparison with the other lessons if warranted by the short practice screens. Also show a mirror of two equally equipped skaters as an illustration. Do not treat a mirror as proof the new player wins. Recheck any physical divergence before the first changed command in both arms. Retain the full results even when the repeat looks better. These are research games and no default changes here.

| Recording | First carrier | Defender |
| --- | --- | --- |
| exchangeA | Switch | Switch |
| exchangeB | Switch | Switch + new reader |
| exchangeC | Switch + new reader | Switch |

The SHA-256 of the opening schedule is `583a57e05ddfc415d1803e9fa7d3fe54d01296b81dc0d47f2aeef966b79d4297`. The Switch player starts with `f695e369`. The new reader player starts with `2b2d8a9b`.

## What happened

No single player won both jobs. The change in the possession reader helped the side starting on the puck on average. The same change on defense exposed the goal. The best new skating line reached more plays, though it gave some of the puck straight back. These are comparisons against a frozen partner, with 246 shifts per row. The first carrier remains the carrier column after a turnover. The goalies are active.

| Tape | First carrier | Defender | Disruptions | Clean takeaways | Emergency plays | Breakaway seconds | Defender control, s | Goals for / against |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | Switch | Switch | 107 | 34 | 16 | 270.69 | 447.77 | 1 / 4 |
| B | Switch | New reader | 106 | 33 | 14 | 305.08 | 430.41 | 0 / 10 |
| C | New reader | Switch | 104 | 37 | 18 | 283.75 | 410.78 | 1 / 5 |
| D | Switch | Reader + skating | 122 | 36 | 13 | 271.64 | 433.72 | 2 / 7 |
| E | Switch | Reader + short stroke | 104 | 34 | 16 | 296.40 | 409.95 | 1 / 7 |
| F | Reader + short stroke | Switch | 94 | 33 | 10 | 277.53 | 407.61 | 1 / 2 |

The last six columns describe the starting defender. Count a shift at most once in each of the first three measures. A disruption requires an eight-tick opposing carry, our impact at its end with no barrier, and at least 15 ticks without a return. On a clean takeaway our player has 50 uninterrupted ticks of control in the following second before the rival gets it back. An emergency play means a qualifying recovery or clearance from behind. A breakaway here requires an opponent in control, 65 cm ahead along the line to our goal, skating toward that goal faster than 2.7 m/s with the puck within 25 m. [Definitions](review.py)

### Who gained possession?

Change only [the reader](OWNERSHIP.md). Per shift the gap between our control and their control changed by −0.244 s on defense (95% interval −0.652 to +0.172) and +0.300 s as the first carrier (−0.043 to +0.662). Weight the two equally and the average change was **+0.028 s** (−0.222 to +0.284). We resampled the 41 games, keeping both colours and all the starts of each game together. The gain from more accurate contact recognition did not reliably carry over to control. The separate [skating comparison](CONTAIN.md) reduced the exposure of B by 33.44 s.

| First carrier | Control, s | Moving outside long pushes, s | Under pressure in that time, s | Pushing at speed, s | Escapes | Full moves | Fast reversals | Shots / on target | Goals for / against |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 850.35 | 657.99 | 272.95 | 129.49 | 66 | 204 | 272 | 4 / 2 | 4 / 1 |
| C | 887.08 | 678.81 | 279.67 | 135.75 | 65 | 227 | 296 | 7 / 3 | 5 / 1 |
| F | 843.53 | 639.49 | 253.75 | 137.87 | 64 | 211 | 363 | 8 / 2 | 2 / 1 |

The shot detector requires a release. A carry over the goal line can score without meeting that test. The low number of on-target shots leaves an important weakness open.

### What about a desperate check?

Keep the original definitions above and ask one more question. Was the opposing skater actually driving a controlled breakaway on the sample **before** the loss? Of the 14 emergency plays in B only one was a recovery under that threat. In D it was four of 13. All three clearances without recovery in E came outside this situation. The other 13 emergency plays in E were recoveries, two under threat. See [the danger audit](danger.py).

- In E 0025-red Blue gets a poke at 6.80 s. The puck is already moving away from the goal. In 0113-blue the late check is behind the net. A third poke in 0082-blue gives the puck back after 0.60 s.
- In C 0036-red Blue has a genuine stop at 3.10 s. Red never gets it back. Blue controls 41 ticks, loses control for 11 ticks, then controls 44. The play earns credit as a clearance even though no uninterrupted half-second starts in that first second.
- In D 0034-red the defender has control for the last 52 ticks before a goal against. Time on the puck can reward carrying it into the wrong goal.

### What failed on the wrist?

Against the [short practice predictions](GESTURE.md), the unchanged players proved difficult to beat. Comparing E to B gives one extra clean recovery (change +0.4 percentage points, interval −4.9 to +5.3), 20.46 s less control and 70 more abrupt reversals. Comparing F to C loses 25.92 s of moving possession under pressure (−0.105 s per shift, interval −0.195 to −0.018). It also costs 16 full moves and adds 67 abrupt reversals. Leave the short strokes out.

A through D matched until the first changed command. E 0006-blue and F 0027-red each differed from their respective controls before the first changed request. In the cold repeat the first pair still diverged early. The second matched before the commands changed, then produced different scores. The tables retain every original. Removing the two affected pairs from their comparisons gives +79 reversals for E and −26.17 s under pressure for F. Substituting both sides of each cold repeat gives +94 and −26.05 s respectively. The repeat is a sensitivity check, never a new official result.

[Run these comparisons](REPEAT.md) · [Check stroke height](PITCH.md) · [Learn a reply](TIGHT.md) · [Defend the net](SAFE.md)

## Did the poke last?

The half-second possession rule can miss a useful play. In exchangeC, 0036-red, Blue caught a rush at 3.10 seconds, controlled the puck for 0.41 s, lost control for 0.11 s and recovered for another 0.44 s. Red never regained it. Blue stopped the rush, though the first second has no uninterrupted takeaway.

Run this **additional** check on the original records. The main comparison above stays unchanged.

```sh
python -m research.duel.follow local/new local/after.json exchangeA exchangeB exchangeC exchangeD exchangeE exchangeF
```

Count the defender's direct interruptions at the end of a carry. Several can happen in one shift. Include ties and failures to separate. Track control until the first instant the opponent reclaims it, or for 100 physics ticks. Exclude a check in the final incomplete second from this breakdown, even if a goal ended the play. Always read the goal totals above as well.

| Tape | Full second available | Attacker came back | Denied for a second | Of those, 0.5 s continuous control | Of those, 0.5 s total only | Under 0.5 s total | Shortened |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 143 | 77 | 66 | 28 | 11 | 27 | 9 |
| B | 134 | 75 | 59 | 33 | 6 | 20 | 15 |
| C | 146 | 80 | 66 | 30 | 7 | 29 | 9 |
| D | 158 | 85 | 73 | 32 | 10 | 31 | 16 |
| E | 138 | 75 | 63 | 32 | 8 | 23 | 10 |
| F | 124 | 68 | 56 | 30 | 3 | 23 | 13 |

D got more opportunities than B, with 73 lasting interruptions against 59. When already behind, D denied the attacker on only 17 of 43 eligible pokes. B had 18 of 44 and A had 27 of 48. These are counts after contact, conditional on a different set of opportunities each time. A loose puck, a goalie touch and a controlled exit are distinct outcomes. A second without a return can still end in a shot or goal. See the separate [goal-line study](SAFE.md).
