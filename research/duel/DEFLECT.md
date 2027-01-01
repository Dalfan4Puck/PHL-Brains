# Where does this touch send the puck?

The [wrist model](motion.py) predicts how each hand request moves our
blade. Its puck prediction is shared by all the alternatives. This helps
with timing a reach. It cannot predict the difference between knocking
the puck into a rival's path and knocking it back toward our skates.
The contact classifiers can prefer one outcome but have no target for
the direction or length of the deflection.

## Prediction before collection

On fresh practice ice, repeat the ordinary wrist twice. Try smooth
three-decision changes from the same approach. The other player and all
skating use recorded requests in every branch. No extra body movement
or player reaction can be credited to our wrist. Physics can still
change both bodies and both sticks. Reset spin is unknown. Score each
change **against the ordinary reset**. Report the disagreement between
the two ordinary runs first.

Use the 7,417 contested positions from contact20. Both seats and both
hands. Fit only on the existing practice split, games 1–40 excluding
multiples of eight and seven. Use the five eligible multiples of seven
for a separate practice check. No exchange matches. Reject the entire
position on initial drift over 0.01, over 0.03 m ordinary puck
disagreement at a tenth of a second, over 0.12 m at a fifth of a
second or a difference in whether the shift ended in a goal.

**First question.** Can we predict the horizontal change of puck position
caused by a wrist request better than always predicting zero? Count
the mean Euclidean error across all alternatives at +0.10 s and +0.20 s.
Report it separately on true displacements over 0.10 m and the remaining
attempts. Include orientation and speed. Require improvement at both
times overall and on the large changes. Confirm that the result survives
comparison with the other ordinary repeat. A forecast needs to generalize
to games it did not train on before trying it as a player.

**Second question.** Can the player prefer a touch it can recover,
keep possession as the other blade approaches, and choose a clearance
when beaten? Compare selected actions against the unmodified player,
counting every approach. Require better possession margin on each
role activated, no more incoming goals or threats, and inspect the
number of rapid wrist reversals. No claim about playing a shift from
a recorded reply. A successful player still needs to hold up against
a reacting opponent on new ice.

## Which of those choices could this skater actually make?

The initial choice comparison assumes the right role and a free
wrist. Both can be wrong. Rejoin the preceding two hand requests
from the same practice by matching the skater, step, puck, view,
current and preceding requests. Check the previous velocity, hand
limits, beginning of the shift and the original possession estimate.
Switch has the same reader used in making these examples. Nobody
gets to see the actual current owner to choose a move.

Count missed chances in three steps. First, which starts had time
and a strong enough read? Second, how many of the suggested motions
would have violated the incoming wrist velocity or acceleration?
Third, what happened on the entire set with those requests left
unchanged? Compare time with control and the difference in control
between skaters, moving control, safety and goals versus both ordinary
repeats. Also count sharp changes of direction including the return to
the original path. A plan does not earn credit if its first three
requests merely postpone a reversal.

For a separate measure of headroom, use the recorded outcomes only
*after* freezing the decisions. How often could one of the smooth
motions have bought 0.10 s of control advantage over **both** ordinary
repeats without allowing extra danger? This number overstates what a
player can do from its own delayed read. A visibility check on a
recorded approach can still miss the effects of earlier moves, the
pause between strokes, a different parent and an opponent responding
to the change. A reacting match is still necessary.

## What changed on the ice

7,417 approaches with two ordinary runs and 15 wrist alternatives
each gave 126,089 short resets. Forty approaches failed the ordinary
repeat check. The ordinary resets differed in puck position by a mean
0.06 cm at a tenth of a second and 0.17 cm at a fifth. The recorded
source and its reset can differ by much more. Each target measures
the **difference between reset actions**, relative to ordinary play
on the reset. A forecast of zero means expecting no change.

There were 936 reserved approaches, hence 14,040 alternative moves.
Mean horizontal errors in centimetres below. Large means the wrist
actually changed the puck position by more than 10 cm.

| Time | Alternatives | Zero | Forecast | Large only, zero | Large only, forecast | Small, zero | Small, forecast |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.10 s | 14,040 | 7.45 | 3.96 | 22.74 | 9.45 | 1.94 | 1.97 |
| 0.20 s | 14,040 | 18.41 | 12.04 | 39.09 | 22.68 | 2.03 | 3.60 |

Both overall and large moves also beat zero on the second repeat.
The small deflections got worse. Good average accuracy still leaves
a substantial error near the edge of the blade.

**From proposal to action.** On 562 carries the model proposed
76 changes. With the player's own read, opening time and movement
limits, it could use 58. On 374 defending plays, the same numbers
were 29 and 16. The first two stages below use the same network.
No goals on any selected series or either baseline.

| Role and stage | Control margin change vs ordinary / second | Moving control change | Incoming danger change | Sharp reversals |
| --- | ---: | ---: | ---: | ---: |
| Carrier, proposed | +3.50 / +3.86 s | +2.07 s | −0.32 s | |
| Carrier, available | +2.79 / +3.15 s | +1.70 s | −0.22 s | 11 → 43 |
| Defender, proposed | +0.05 / +0.17 s | −0.55 s | −0.05 s | |
| Defender, available | −0.42 / −0.30 s | −0.53 s | +0.02 s | 17 → 33 |

The 58 changes on actual carries include plays read as defensive.
Gating only on what the skater believes will yield a different set.
Thirty-nine of 43 carrier reversals and 28 of 33 defender reversals
came on the forced return. Keep both proposed roles out of games.
Test [a smoother return](FOLLOW.md) and check the
[second model with history](CROSSING.md) separately.

```sh
python -m research.duel.deflect contact20.npz travel
python -m research.duel.trajectory contact20.npz travel response29.npz travel.json travel.npz --device cuda
python -m research.duel.available prepare contact20.npz switch22.npz read1.npz history.npz rigs reach17
python -m research.duel.strikepath switch22.npz travel.npz response29.npz placed.npz
python -m research.duel.available report contact20.npz travel history.npz available.json --player placed.npz
```
