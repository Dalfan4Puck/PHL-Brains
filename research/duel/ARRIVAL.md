# How to carry the blade into a recovery

[Most sharp turns](CALM.md) come on the way to the puck. The
skater's blade also changes roll more often than a human's while
moving slowly relative to the body. Reversals in the inputs,
actual blade speed and roll changes are different measurements.
Can a skater bring the stick down early and stay in motion without
starting a new roll on every step?

## Prediction before learning

Compare a learned human approach with [Window](CALM.md) using
the same two estimates of whether contact is imminent. Expect
more natural blade speed on a chase and fewer changes back to the
previous roll, without losing checks, moving control or a safe
last-ditch intervention. Compare to Switch as well. The main
hockey measure is own time in control less time allowed to the
opponent. Use the full [exchange](EXCHANGE.md) as starting
defender against Switch. Keep the goalies, opponents, both colours,
starts, duration and scoring fixed. Check every goal, shot, escape,
clean takeaway, last resort and full move.

Use games 1–40 excluding multiples of eight. Use the multiples
of seven only for practice checks. Learn from both the nearest
pursuer of a carrier and the nearest skater moving toward a
separated puck. Use the current and past body-relative blade,
puck positions, velocities and roll. Reconstruct the wrist needed
to reproduce the *next* body-relative pose with a neural inverse
fitted on earlier practice moves, then learn how the blade changes
position and angle as the skater moves in. The reference is an
estimate of the wrist, since replays record poses and roll.

Require a better prediction of the next blade position than
leaving the blade where it is. Require a better prediction of
calibrated angles than holding the estimated current angles.
Check both the loose puck and the pursuit separately on all five
separate games. Report roll prediction against keeping the same
roll, including examples of real changes. Only take the player
to the ice if position and angle improve in both situations.
The approach ends when a touch looks possible. A player already
in range retains the normal learned contact wrist.

The physical comparison uses current league game recordings at
matched skating speeds and distances. Even a successful match
on those two variables cannot recreate 5v5 tactics in a 1v1.

## Predictions on recorded approaches

Fit 403,461 human positions. The calibration learned on 252,297
CTU positions and was checked on 44,771 other positions. The mean
absolute calibration errors were 0.96° for pitch and 1.29° for yaw.
Each human target averages the position of the blade three through
five decisions ahead in the skater's own frame. Distances below
are mean Euclidean errors. The last two columns compare predictions
with the estimated future command using the same calibration.

| Separate games | Positions | Fixed tip | Predicted tip | Fixed angles | Predicted angles |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pressing an opponent | 33,064 | 44.38 cm | 26.70 cm | 12.11° | 7.35° |
| Chasing a separated puck | 35,175 | 39.67 cm | 23.87 cm | 10.39° | 6.29° |

**Roll prediction failed.** On the 3,876 pursuit frames with an
actual change the most likely roll matched 15 times. On the 5,208
pickup frames with a change it matched 50 times. The model introduced
148 and 192 unnecessary changes respectively. Leaving the roll alone
gave higher accuracy in both sets. Leave roll to Window on the ice.
Compare just the continuous approach of the blade.

```sh
python -m research.duel.arrival local/arrays paired.npz reach172.json reach172.npz --device cuda
```

## Deploying the approach

On recorded inputs the controller reproduced the unmodified skater
up to the first change in each of three starts. The first change
affected just pitch and yaw in the three inputs. The grip still
uses the existing estimate for reversing roll. The movement predictor updates the pitch
and yaw toward the estimated approach pose, using 36% of the
remaining angular distance and the previous wrist velocity on each
decision. It hands control back to the contact wrist as soon as a
reach looks possible. The approach applies to a low puck from
2.8–16 m away and a skater upright and moving at 3–13.5 m/s.
The recorded decisions include an explicit flag for this wrist.

```sh
python -m research.duel.address calm170.npz reach172.npz bring172.npz
python -m research.duel.run exchange.npz exchange NIGHT3.npz renewal-6.npz exchangeAF --both --defender bring172.npz --carrier switch22.npz --seconds 9
```

## A faster blade on loose pucks, a worse score

On 2,452 reads of a loose puck at a distance, blade speed relative
to the skater improved from 1.13 m/s to 2.43 m/s. The human
reference matched to AF was 3.08 m/s. Average blade height fell
from 44.5 to 28.4 cm, near 29.5 cm for people. Roll reversals fell
from 0.38% to 0.24%, still much higher than 0.02% for people.
Pursuing an opponent with control was different. The height
fell from 32.7 to 23.1 cm while speed stayed at 2.36 m/s versus
a human 3.27 m/s. Pooling these approaches hides the difference.

| Defender against Switch | Switch | Window | Approach |
| --- | ---: | ---: | ---: |
| Interruptions, by shift | 107 | 102 | 120 |
| Direct half-second takeaways | 34 | 31 | 38 |
| Wins or clears from behind | 16 | 13 | 22 |
| One-second direct carries | 14 | 13 | 18 |
| Control | 447.77 s | 455.88 s | 413.40 s |
| Opponent control | 850.35 s | 866.52 s | 908.14 s |
| Moving outside pushes | 297.81 s | 307.44 s | 273.10 s |
| Danger | 270.69 s | 273.44 s | 307.61 s |
| Full stickhandling moves | 91 | 93 | 86 |
| Abrupt pitch or yaw reversals | 684 | 136 | 185 |
| Shots on target by defender | 0 | 0 | 0 |
| Goals for and against | 1–4 | 0–5 | 0–9 |

Both comparisons used all 246 starts. Neither had an early
discrepancy. Against Window, adding Approach cost 84.10 s of
possession margin. The game interval was −0.770 to +0.095 s
per shift. Only one opposing goal came from the same opening
in both, 0008-red. Four went away and eight appeared. A more
natural approach can still leave the player in danger.
Do not replace Window or Switch.

```sh
python -m research.duel.quietcheck local/raw local/recount qAF.json --matchup approachgrip
python -m research.duel.quietcheck local/raw local/recount q2AF.json --matchup pickupstance
python -m research.duel.pace local/arrays paceLooseAF.json local/raw/exchangeA local/raw/exchangeAC local/raw/exchangeAF --current --seat defender --loose
python -m research.duel.pace local/arrays paceBackAF.json local/raw/exchangeA local/raw/exchangeAC local/raw/exchangeAF --current --seat defender
```
