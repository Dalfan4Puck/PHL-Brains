# Keep speed through a stick check

In the recorded training subset of the [long check](SECOND.md)
the alternatives made 58 large reversals in 210 attempts. All
58 were **inside** the six requests of the checking movement.
None happened on the next two requests. Twenty-two reversals
occurred on the second request, ten on the third and twelve on
the fourth. The ordinary wrist made two in 70 attempts. This
is a count of input changes. A player cannot see the other
skater's mouse movements.

## The question before fitting

Can a neural model of how people change direction keep the speed
of a hard reach without abruptly flipping the grip? Use the same
[calibration](ARRIVAL.md) for estimating wrist angles from body
and blade positions. In each PHL game take the nearest pursuer
of a visible carrier when the puck is 1–6 m away. See how the
wrist got from one position to another two frames later.
Include two previous rates, the present position and the intended
movement in the same handed frame. Infer the first step. Predict
a reach and a change of mind using the same model.

Use games 1–40 excluding multiples of eight for the calibration
and interpolation lessons. Never fit on games divisible by seven.
Require less average error in degrees on the next movement than
linear interpolation across the two frames, both overall and
when either axis needs to turn against the current rate.
Also compare speed, reversals, independent pitch and yaw errors.
A smoothed replay and inverse produce approximate commands. This
exercise cannot establish how a person moved their mouse.

## Use on the ice

Keep the [long-practice](SECOND.md) neural choice of whether and how
to check. On an intervention, treat the player's current request as
a direction to skate the blade for two decisions. On a reversal
bring that destination closer. Reconsider it on every observation.
Interpolate in the skater's own frame, never reaching past the
player's maximum permitted rate. Keep roll, skating, the forecast
and the regular player's other inputs intact. Stop immediately
after the ordinary intervention. No clock or game data from
another player enters the decision.

Use the original as well as the conditioned stroke in one
paired practice. The primary motion comparison is the number
of abrupt reversals per check with a changed command. Also
measure jerk, actual blade travel, direct interruptions, clean
recoveries, safe clearances, a second of denial from behind,
own and rival control, the second race, danger, and goals.
Playing the same choice on ice with different hands can
change all those outcomes. A reduction in reversals means
little if the player no longer has a way to win the puck.

## What the calibrated movements show

On the 15,782 held samples, mean error on the first step
was 0.71° against 1.23° if we split the distance equally.
On the 1,820 changes of direction it was 2.16° against 3.48°.
A three-frame average went into each calibrated angle. The
adjacent samples overlap. These are interpolation errors on
a smooth path, with both endpoints known in the exercise.

| All held samples | Estimated motion | Linear | Learned |
| --- | ---: | ---: | ---: |
| Abrupt reversals | 90 | 212 | 91 |
| Mean step | 4.38° | 3.95° | 3.94° |
| 90th percentile step | 12.96° | 12.89° | 12.80° |

On the changes of direction the model still undershoots
the estimated step (7.90° versus 9.57°). The real control
uses the player's own planned movement to set a destination.
It cannot know what the next command will be.

## Test on the long challenge

Collect the 1,143 starts again including two ordinary runs and
all six moves. Compare the individual alternatives on fitting
examples where both the original and new runs passed stability.
Keep the inspection and selection games out of that comparison.
Compare reversals per attempted check, both actual and unchanged.
Record the shape of the motion two decisions beyond handoff.

Learn again with the same [four-second scoring](SECOND.md).
To qualify for full shifts require that the number of reversals
per active check falls on the paired movement comparison, that
the player passes the four-second checks against **both**
ordinary controls and that it keeps at least as much moving
control as either. Report every check including the emergencies
with no subsequent win. Never use a second test as an excuse to
discard a bad first run.

```sh
python -m research.duel.curve local/arrays paired.npz arc205.json arc205.npz --device cuda
```

## Repeat the movement and game checks

For each practice shard from 0 through 39, use a separate
index after `--shard`. Supply the paired practice files from the
[longer clock](SECOND.md). The steering request and the original
seven available choices are unchanged.

```sh
python -m research.duel.arcplay NIGHT3.npz renewal-6.npz route41.npz evade56.npz response29.npz back108.npz arc205.npz arc206 --record 2 --parts 40 --shard 0
python -m research.duel.arcgrade rematch120 arc206 arc205.npz arc207.json arc207.npz --device cuda
```

The first command is a practice exercise. The second learns
on fitting games only. A preview with `--preview` saves no
playable weights. If the check passes, include the same motion
model to test the new player.

```sh
python -m research.duel.denial equip route41.npz response29.npz arc207.npz curve207.npz
```

## Can the defender stop the rush and recover?

The 1,143 approaches yielded 478 usable fitting decisions and
69 separate checks after the repeat and exclusion rules. For
the comparison of *motion*, 334 fitting starts were common to
the curved and earlier strokes. The starting observation, time
of the choice and ordinary repeats agreed on 305. Each has
six forced alternatives. These 1,830 comparisons are correlated.
They are a comparison of the motions on offer.

| In those 1,830 forced attempts | Straight follow-through | Calibrated curve |
| --- | ---: | ---: |
| Sharp reversals | 514 | 274 |
| Mean jerk | 5.37 | 4.81 |
| Mean blade travel | 1.52 | 1.62 |
| Direct interruptions | 458 | 468 |
| Denials lasting a full second | 132 | 156 |
| With control / separate clearance | 13 / 12 | 10 / 16 |
| Clean takeaways at any point | 79 | 60 |
| Own control | 671.59 s | 660.04 s |
| Time moving with the puck | 575.07 s | 552.30 s |
| Recoveries after an early check | 53 | 43 |
| Goals for and against | 0–48 | 0–41 |

The curve reduces sharp reversals by 47%. More denials and fewer
clean takeaways are a real tradeoff here. The **learned** skater
then had to choose movements without the answer. It changed
54 of 69 opportunities held out of this fit.

| Separate check | Ordinary | Neural choice | Ordinary repeat |
| --- | ---: | ---: | ---: |
| Direct interruptions | 12 | 19 | 13 |
| Full denials | 2 | 12 | 2 |
| With control / separate clearance | 0 / 1 | 0 / 1 | 0 / 1 |
| Clean takeaways | 0 | 0 | 0 |
| Stops on 18 already dangerous starts | 2 | 6 | 2 |
| Time facing a breakaway | 41.57 s | 27.53 s | 44.24 s |
| Time moving in control | 20.84 s | 14.74 s | 22.40 s |
| Own control after 1.4 s | 15.87 s | 12.44 s | 16.35 s |
| Sharp reversals | 3 | 9 | 3 |
| Goals for and against | 0–1 | 0–1 | 0–1 |

The increase in control margin of 31.90 / 32.61 seconds came
from **denying possession**. The skater lost over five seconds
of its own control and exceeded the allowance for reversals.
No player was exported. Next let the skater [choose either
movement](RECOVERYCHOICE.md) and protect its next possession.
