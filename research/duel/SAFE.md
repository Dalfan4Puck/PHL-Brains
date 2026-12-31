# A dangerous recovery

In exchangeD, 0034-red, the defender has control for the final 52 ticks and concedes a goal. The puck runs through the crease and goes in beside the keeper. In 0056-red, the last 12 ticks are in the defender's control as well. A half-second hold is a useful statistic but a poor reward on either play.

**Prediction.** A choice trained on what happens near the defending goal will concede fewer goals on the 76 new slot approaches in both directions than the original Switch skater. The first measure is goals against on these 152 starts, not the number of pokes, a practice reward or possession near the goal line. Report dangerous recoveries, controlled exits, clean takeaways, losses of pressure, clears, wall jams and the scoring tradeoff. Compare only with the opponent, starts, seeds, duration and goalies fixed. Do not use the development examples for fitting. The number of independent source games is small. These are development comparisons.

## Practice

Sample low pucks in front of goal with a nearby defender and an attacker within 10 m. Either skater may have the puck or it can be loose. The attacking label means the team attacking that goal. Use no future contact or goal to select the positions. Keep the 231 training positions from human games separate from the 76 development positions and from past comparisons. Generate additional practice by moving 1,000 training battles and the puck as a unit to the slot. No changes to relative velocity, stick geometry, hand, speed or either goalie. Those artificial starts cannot enter the test.

Run both house goalies and both independent skaters in practice. Compare each candidate decision to two runs of the unchanged controls. Reward keeping a goal out, breaking control and getting the puck out of danger. A carry or a knock into our own crease can cost more than the gain from controlling it. Allow both a timed wrist sweep and a change of direction. The player must be able to decline both. All scoring is retrospective. The player sees only its own ordinary observations and its past inputs.

```sh
python -m research.duel.slot arrays learn slot40.npz
python -m research.duel.slot arrays angle slot41.npz --exclude .
python -m research.duel.relocate tight38.npz move40.npz
```

## What happened with the two attackers

Four schedules of 152 six-second shifts each. Matched seed, rink, sides,
attacker and goalies within each pair. A and B face Switch, C and D
face the [shooter](RELEASE.md). Only B and D use Safety. Every start
counts. A and C use the original Switch defence.

| Defender measurement | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Goals against | 3 | 3 | 6 | 3 |
| Goals for | 0 | 0 | 0 | 0 |
| Opposing shots on target | 0 | 0 | 4 | 2 |
| Clean strips | 12 | 13 | 11 | 9 |
| Interruptions from behind | 14 | 13 | 16 | 15 |
| Shifts exposed to a fast carrier ahead inside 25 m | 29 | 24 | 22 | 20 |
| Seconds exposed | 13.54 | 12.45 | 8.22 | 7.72 |
| Checks interrupting that danger | 0 | 0 | 0 | 0 |
| Shifts with possession within five metres | 50 | 50 | 43 | 44 |
| Puck to safety after that possession | 29 | 30 | 26 | 25 |
| Carries into danger | 7 | 6 | 6 | 4 |
| Moving control in seconds | 240.26 | 240.72 | 226.58 | 232.24 |
| Wall time in seconds | 6.18 | 5.73 | 5.27 | 4.66 |
| Rapid reversals | 263 | 242 | 294 | 295 |

To count an exit the puck must stay in space for a quarter second
within 1.5 s of that possession, before the carrier regains it. The
defender may have chipped it away. A goal against disqualifies the exit.

**The primary comparison tied.** Two of the three goals were the same
plays and one changed each way. Against the shooter, three goals went
away and three remained. The game-cluster interval for goals allowed
per shift against the shooter runs from −0.041 to zero. The unchanged
defence sometimes loses a play it could have prevented earlier.

- **0066-blue.** At 0.07 s the new defender brakes with the same wrist
  request. Both reach the puck at 0.09 s. Safety keeps control for all
  591 remaining ticks, taking the puck 33.17 m from goal. The original
  defender loses it and eventually gives up a placed goal.
- **0018-red.** Blue changes stride at 0.47 s. The first 17 ticks of
  control are the same. Safety gets back to the puck at 1.14 s and is
  still in control when the other play produces a shot at 1.28 s.
- **0044-red.** Blue brakes and changes the wrist together. It controls
  for 19 ticks, then Red touches the puck and the Blue goalie is also in
  contact on ticks 74–76. The puck goes 37.02 m away. Credit the team
  stop. This is not evidence of a solo clearance.
- **0075-red.** The original defender gets a clean strip. Safety recovers
  a loose puck on the changed route and controls for 3.94 s in total.
  Both avoid a goal. This is why a strip count alone can reward the
  wrong habit.

Prefix checks flag eight pairs in A–B and three in C–D. None accounts
for a goal difference. In C–D, counting only ticks through the shorter
leg of each pair, defending control still rises from 268.96 to 272.75 s
and moving control from 226.58 to 229.45 s. Keep testing Safety on
other positions. It has not yet proved a general reduction in goals or
a fix for last-second checks.

```sh
python -m research.duel.danger local/raw local/recount local/net.json slotA slotB slotC slotD
```

## Fresh starts near the net

We ran 49 fresh legs, including both sides of every flagged
comparison and a few extra references. The [sensitivity check](sensitivity.py)
substitutes only the flagged pairs. Repeats are an additional observation.
They do not replace the original play.

| Comparison | Flagged | Still flagged in repeat | Goals by carrier, original and replayed | Shots on target, both draws |
| --- | ---: | ---: | --- | --- |
| Switch against the new defender | 8 | 2 | 3 → 3 | 0 → 0 |
| Shooter against the original defender | 7 | 3 | 3 → 6 | 0 → 4 |
| Shooter against the new defender | 5 | 0 | 3 → 3 | 0 → 2 |
| Change only the defender against the shooter | 3 | 0 | 6 → 3 | 4 → 2 |

In the last comparison the three repeats agreed before the first
different command. Defensive control goes from 268.96 to 276.43 s
after substitution. Removing those starts instead also leaves the
same shot and goal counts. Clean takeaways go from 11 to 10 with
the repeats, compared with 11 to 9 originally. This supports taking
away a shot lane in these starts. The ordinary carrier still beats
the new defender three times.

In the first comparison the change in defender control goes from
−1.25 s to +2.34 s after substitution. The two remaining mismatches
are 0016-blue and 0070-blue. In the second they are 0008-red,
0045-red and 0070-blue. Draw no conclusion about a smaller change
than this sensitivity would support.

```sh
python -m research.duel.sensitivity local/raw local/recount local/raw/coldslot114 local/slot-repeats --slot
```
