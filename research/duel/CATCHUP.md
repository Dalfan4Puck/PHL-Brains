# Catch up before reaching for the puck

On the [chase clock](CHASE.md), 99 of the 107 wide misses by
the starting checker never brought the defender's body within
2.7 m of the puck. Can we learn where a different stride would
actually put the skater? The wrist can still respond to what it
sees. When level, or on reading a turnover, keep the ordinary play.

## Prediction before extracting the trajectories

Estimate the **positions** of the player, opponent and puck after
20, 40 and 60 physics ticks. Learn how the skater's displacement
changes with a different stride. The opposing player's future
location and the puck's future track are separate forecasts. The
planner cannot assume that the foe will slow down because a new
check was chosen. Predict a player who can get closer after
being beaten and concede fewer high-speed unchecked carries
without costing actual control time.

Use the [randomized practice](SPAR.md) through update 272,
starting with recorded samples at update 19. Check on later
decisions at updates 273–320. Keep the original update numbers
and both seats. These later decisions share games with training.
They test prediction and the effect of changing a single action
in sampled play. They cannot establish the result of a new match.
None of games 7, 14, 21, 28 or 35 enter either part. As usual,
leave every eighth game out as well.

Use the original 117 numbers in the skater's mirrored view,
including the delayed opponent pose, the puck and blade motion
and the estimated state of possession. These determine both the
choice and the timing. Neither a future position nor a true
possession label enters the player. The alternative may change
one part of the skating request, either the lateral key or
drive, for up to six commands. Let the ordinary player keep
running on every decision. Keep the stick and roll free throughout.

Check a pursuit only on a low puck between 2.1 and 10 m away
when the player thinks the other skater has it, is more than
65 cm ahead and is advancing toward goal at over 2.7 m/s.
There is no need to move a player's feet when the stick already
has the opportunity. Prefer a stride that is predicted to bring
the body close enough to contest the puck while reducing how
far behind the skater will be. Compare the position forecasts
against coasting and a model blind to the change of stride.

## Checks before new shifts

For each proposed change compare it with the unchanged request
on the same axis. Use the recorded probabilities to correct the
comparison where the experiment tried either choice. Leave the
other randomized controls as drawn. Show the number of supported
changes, the corrected difference, the uncorrected estimate
and the interval across games. A 75-tick window includes the time
after the first stride. A goal can end it early. Count every
tick of control and loose time. Report proximity, a fast rival
carry while behind, ownership, score and the original practice
reward separately.

Require improvement in the predicted location of the skater
using the actual stride over ignoring it. Require at least 250
supported changes, less exposure to an advancing carrier, better
control margin and no loss on the original practice reward in the
corrected comparison. Only then try the skater in the reserved
practice against a fixed player with both seats. A gain there in
defensive margin without extra goals against, fewer clean steals
or more time beaten would justify a new full exchange.

## How the skater chooses a stride

Record the actual displacement in the skater's original right
and forward directions. Fit four networks, each on a resampling
of the 30 source games. Use a different part of the model to
predict how much our skater moves, where the puck and rival
go and what happened in the first 0.75 s. Include the previous
request and current estimate when predicting the trajectory. The
rival and puck prediction stays the same for every proposed stride.
Our movement predictor sees the new choice. Compare a separate
prediction that never sees the choice. All prediction errors
use the actual action selected in the practice.

For each forecast position measure our distance beyond 2.35 m
from the predicted puck, plus 35% of the deficit on the way to
goal. Add the distance by which our body would come within
1.4 m of the other skater. Average across the three horizons with
weights 1, 2 and 2. Select a single change of direction or drive
only if the estimated gain over ordinary movement exceeds 0.075 m
after subtracting 0.60 times the spread across fits. No wrist
override. Four fits, 2,500 updates each. This is an experimental
way to use a motion forecast. It cannot tell the bot who
actually owns the puck.

For the independent outcome check, the predictor sees the other
randomized choices held fixed. Compare the recorded payoff to
the prediction for the action actually chosen. Add that error
weighted by the difference of inverse probabilities for the
proposed and original actions, requiring both probabilities at
least 3%. The choices were independent given the logged state
and policy. This estimates a single change under randomized
practice. Intervals resample games, counting all decisions from a
given game together. These estimates still need a fresh defender
on the ice. No sensors, task flags or rink settings change.

```sh
python -m research.duel.stridepath rally63 18 144 part1.npz
python -m research.duel.stridepath rally63 144 272 part2.npz
python -m research.duel.stridepath rally63 272 320 later.npz
python -m research.duel.catchup part1.npz part2.npz later.npz pursuit.json pursuit.npz --device cuda
python -m research.duel.spar switch22.npz pursuit.npz checkstep.npz --mode feet
```

## Good prediction, too few comparable strides

Across 14,995 stored training shifts the four models used
203,016 eligible observations. There were 27,890 chase situations.
The first part lacks tapes for 1,878 seat histories and there is
one failed rollout in the update log. Exclude them throughout.
The last part contains 3,072 recorded shifts. Of 41,461 observations,
5,571 met the definition of a chase. All choices agreed after
moving the predictor from CUDA to CPU.

| Mean horizontal error in metres | 0.20 s | 0.40 s | 0.60 s |
| --- | ---: | ---: | ---: |
| Keep our current velocity | .108 | .390 | .820 |
| Forecast without the selected stride | .071 | .233 | .487 |
| Forecast with it | .028 | .120 | .312 |
| Opponent, keep velocity | .169 | .460 | .858 |
| Opponent, forecast | .120 | .315 | .569 |
| Puck, keep velocity | .289 | .899 | 1.577 |
| Puck, forecast | .229 | .680 | 1.181 |

The selector wanted 439 changes. Only 97 across 27 games had
enough probability on both actions. That missed the requirement
of 250. In 23 of the 97 the suggested action was tried, in 52
the unmodified action was tried, and in the rest another action
was tried on this axis. The weighted differences in goals for and against were both zero
in the 0.75 s windows. Here are estimates per supported change.

| Outcome | Forecast | Weighted observations | Corrected | 95% game interval |
| --- | ---: | ---: | ---: | ---: |
| Possession margin, s | −.006 | +.235 | +.049 | −.265 to +.426 |
| Own, s | −.005 | −.044 | −.029 | −.065 to +.005 |
| Rival, s | +.003 | −.279 | −.079 | −.433 to +.223 |
| Loose, s | +.003 | −.022 | +.104 | −.180 to +.443 |
| Time beaten, s | +.007 | −.278 | −.100 | −.431 to +.229 |
| Within reach, s | −.003 | −.010 | −.028 | −.099 to +.030 |
| Probability of touch | +.004 | −.243 | −.222 | −.571 to +.004 |
| Original reward | −.020 | +.234 | −.050 | −.661 to +.574 |

Each outcome is estimated separately. Totals can differ slightly.
Predicting the skater's displacement helped. It still left over a
metre of puck error at 0.60 s. The estimates give little reason to
rely on this course to take possession. No new skater goes forward.
The [loose puck study](ARRIVE.md) uses the same trajectories for a
different question.
