# Earn the first half second of possession

In the [two-way player](LINE.md), 53 of 58 first aligned changes
after adding a carrying skill arrived in the first second of a
hold. The attacking network learned to move, make space and escape.
It did not directly learn whether a turn would break the *current*
hold. Since the reward allowed reacquiring the puck later, this
choice could start another puck race immediately after a win.

Training already measured that outcome. Of 1,162 stable fitting
plays, 663 continued the same hold through the next 50 ticks against
Pursuit. With hindsight at least one option did it on 872 plays.
On 500 of those original 663 there was also a way to lose it early.
Only 56 fitting decisions came after the opening eight reads. These
are moving holds, not a large collection of actual steals.

## Prediction before fitting

Reuse the same ice, features, 7 options, time limits, 9 networks
and training length as [Evade](EARLY.md). Compare two paired fits
using the same initialization. Each compares a stride with the two
ordinary runs within each defensive reply. Fit to the average
benefit against the old and new defender, with a quarter of the
weight instead on the worse of the two benefits. The first fit
omits the cost of losing the original hold. The second adds that
cost to the same targets. Reward preserving an unbroken half
second and charge twice as much for breaking one the current
player would have kept. Continue to count control, attacks,
replies by the other skater, goals, pushes, escapes, wall time
and progress. The player cannot see either future reply.

The main prediction is that against Pursuit the second fit keeps
more of those original holds on the 194 separate practice positions.
Compare with unchanged controls and with the first fit. Require
at least ten interventions, more preserved holds against Pursuit,
more control margin, no less moving control outside pushes, no
more clean steals conceded and no deterioration in goal difference.
Check both ordinary attempts and both defenders. Against the old
defender require no loss of holds. If it passes, play the new
skater on nine-second starts with both active goalies. Compare its
performance beginning with and without the puck. Include an
unchanged defender, the original escape skill, the role changes
and shots on goal. Do not pick a parameter from practice checks.

Using the same development games again limits what this test can
establish. A better first half second in these exercises does not
prove better protection following a turnover.

## A better margin hid more interruptions

The prediction failed. There were 194 aligned practice positions
from five separate games. Both ordinary attempts preserved the
same number of opening holds against each defender. The two
fits started from the same seed. Neither qualified for play.

| Opponent | Lesson | Changed | First 0.50 s intact | Control | Rival | Moving outside pushes | Clean losses | Escapes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | None | 0 | 117 | 172.70 s | 18.91 s | 148.94 s | 7 | 18 |
| Original | Repeat | 0 | 117 | 172.75 s | 18.57 s | 152.08 s | 6 | 20 |
| Original | Paired | 61 | 113 | 178.20 s | 18.59 s | 151.94 s | 7 | 18 |
| Original | Retain | 66 | 113 | 176.59 s | 17.40 s | 151.07 s | 6 | 18 |
| Pursuit | None | 0 | 118 | 173.21 s | 19.58 s | 152.13 s | 5 | 20 |
| Pursuit | Repeat | 0 | 118 | 173.37 s | 19.86 s | 150.50 s | 6 | 18 |
| Pursuit | Paired | 61 | 113 | 174.97 s | 19.80 s | 154.55 s | 5 | 17 |
| Pursuit | Retain | 66 | 112 | 175.32 s | 18.69 s | 153.18 s | 4 | 20 |

Every row ended 0–1. Against Pursuit the retention lesson gained
five early holds over the first ordinary run and broke eleven.
It still gained 3.00 s of total margin. A paired 95% interval
from resampling the five games runs from −3.31 to +6.47 ticks
per start. This is weak evidence even for the margin gain.
Increasing the penalty alone did not tell the skater how to
coordinate the next stride with the blade.

```sh
python -m research.duel.sustain wideplay56 stride15.npz retain193.npz retain193.json --device cuda
```
