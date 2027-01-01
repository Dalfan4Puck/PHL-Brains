# What does a winning route look like?

In the [two-way film](LONGSHIFT.md), both skaters kept pursuing
the puck up the wall in shift five at 12.22 seconds. Either could
reach it. Neither had control. Across these first six 24-second
shifts there were seven clean wins, two while beaten, one shot
directly off a win and no controlled exits with two metres of
progress. These six shifts are illustrations and never fitting data.

## Prediction before training

A useful route to a loose puck can pass to either side. It can also
require slowing down and turning. Rewarding straight closing speed
can miss both. Instead learn how the **path of the body** through
the next 0.6 seconds differs between an ordinary play and a play
that secures the puck. Then ask which change of stride actually
takes the skater in that direction. I expect this to improve the
skater's own time in possession and its margin over the other
skater in a loose race.

Use [recorded random strides](CATCHUP.md). Fit on updates 19–272,
check on 273–320 from the same games. Games divisible by seven in
the learning pool are still reserved for fresh simulations. Follow
a low puck 2.7–10 m away with a loose read above 62%. Recoveries
count at 100 Hz in the next 0.75 seconds. In the first fitting
part, 23,869 such decisions above 2.7 m including those between 10
and 10.5 averaged just 0.03 seconds of our control and 0.13 of the
opponent's. Multiple decisions can describe the same chase.

Use a neural motion forecast and two additional predictions from
the player's view. Predict ordinary displacement and displacement
weighted by control and contact in the next 75 ticks. Learn the
difference for this particular scene. The only actions available
are a change of lateral key, a change of speed keys or leaving
the controller alone. Use the same independent wrist and release
on recognition of possession as in sparring. No scripted response
to boards, no reading the other player's inputs, no velocity or
grip labels at play time.

Compare predicted trajectories with actual positions on later
observations. Report the recorded-probability comparison used for
[catching up](CATCHUP.md) including uncertainty grouped by source
game. Split off reads near the wall by player
distance to the boards at the read. The primary check uses all
eligible races. Require at least 250 supported changes, improved
own control and possession margin, no increase in loose time and
no loss on the original practice reward. Require better prediction
of actual movement when the model sees the stride too. A pass
qualifies only for the usual paired practices in both starting
roles. Require more control, positive margin change, no loss of
clean wins and no extra goals against there before full shifts.

This comparison is a hypothesis about movements. A favorable
trajectory can also come from a bad opposing play. A fresh
simulation is necessary before claiming any improvement on ice.

## Practice commands

Create both training files and the later check file as in [Catching up](CATCHUP.md). The preview switch never produces a player.

```sh
python -m research.duel.arrivalpath part1.npz part2.npz later.npz arrive.json arrive.npz --device cuda
python -m research.duel.spar switch22.npz arrive.npz pickup.npz --mode feet
```

## No change of stride

Four pairs of networks learned ordinary and successful approaches,
each in 1,450 updates. The pickup weight was 0.04 on every row plus
0.08 for contact and up to 0.40 seconds in our possession. Each
model predicted both courses from the same inputs. We compared
the resulting shift of the course to the predicted displacement
caused by each action. The ordinary action makes zero change.

On the later check, 10,461 decisions qualified, including 2,116 with
the skater less than four metres from the wall. The mean error in
predicting the skater's position at 0.60 s fell from 84.6 cm at
constant velocity to 39.6 without the choice of stride and 31.4
with it. The selector **never requested a different action**.
It could not improve the ordinary player. With no differences to
check, there is no estimate for control time or goals. There was
no new match. We need to ask [what part of a different route the
skater can actually cause](VALUE.md).
