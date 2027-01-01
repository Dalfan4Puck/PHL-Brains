# Read the pressure before committing to a turn

A checker that actually moves its blade gives the other skater
a reason to protect the puck. Does **anticipating a human pair's
next movement** help predict which way to step or pull against
a reacting checker? [The controlled practice](SHOULDER.md) has
nine attempts at each decision. The same step seldom has the same
effect from different positions.

## Prediction before opening the five check games

Learn the future movement of the stick, puck and both bodies
from the [human situations](SEPARATION.md) on the attacking
side. Keep observations in the frame of the skater at decision
time. Measure the player's change in speed, the stick movement
relative to the body, the separation of skates and the movement
of the puck and opposing stick over short and long intervals.
Reward the forecast for accuracy. Do not copy a recorded puck
or blade into a game. Future positions are labels only. No
scoring rule here treats proximity in a human game as a verified
possession.

Use only G001–G040 in the learning pool, excluding multiples of
eight. Keep multiples of seven out of all fitting and prediction
normalization, including pretraining. Compare two controllers.
One uses the original cues plus the **predicted** movement.
The other uses just the original cues. Fit on the same real
interventions against both [Pursuit and Seize](RECOVER.md).
The decision and its rehearsal are identical for the two fits.
Forecasting sees no branch results or CTU interventions. The
skater gets its own observations and no ID, opponent choice,
recording event or indication of which opponent it faces.

Predict the first fit will reduce the loss of controlled time to
a check, compared with the second. Main measure is length of the
original hold up to one second, totalled across both opponents.
Report the original current possession, moving time outside
pushes, control margin, sharp reversals, early giveaways, half
second holds, shots where measured and goals. Require more total
original control than the paired alternative, no extra early
giveaways against either unchanged repeat for either opponent and
all [pressure criteria](SHOULDER.md) on each opponent separately.
Use a fixed fit and caution level for each, with no choice after
seeing the five reserved games. A qualifying player must still
face both defenders in free play. These reserved games have also
been used to evaluate other lessons. They cannot establish a
production benefit.

## Human pressure forecasts and the actual holds

Pretrained on 162,643 attacking frames from 30 fitting games.
At 4, 8 and 14 samples ahead, predict 16 quantities at each
horizon, including the side the human carries the blade on. The
network gets the first 125 common features. Append the 48
predictions, with training scaling, to the original 159 cues.
Compare to the same seven-network lesson with the original
cues alone. Both use 320 fitting steps and the same caution.

| Opponent | Features | Changes | Original hold | Control margin | Moving free | Half-second holds | Giveaways | Reversals | Goals |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seize | Original | 53 | 72.46 s | 99.16 s | 109.37 s | 57 | 27 | 30 | 6–0 |
| Seize | With forecast | 49 | 72.40 s | 100.92 s | 109.61 s | 55 | 26 | 26 | 6–1 |
| Pursuit | Original | 53 | 82.55 s | 108.73 s | 121.21 s | 66 | 22 | 36 | 7–0 |
| Pursuit | With forecast | 49 | 81.04 s | 105.87 s | 119.07 s | 61 | 23 | 37 | 7–1 |

In total the main hold fell from 155.01 s to 153.44 s, below
the [ordinary trials](SHOULDER.md#the-extra-pull-lost-the-first-hold)
at 159.64 s in each repeat. There were 174 Seize decisions and
181 Pursuit decisions in the separate check. Neither fit earns a
match. These practice continuations record goals but do not
measure shots on target.

```sh
python -m research.duel.rushview local/arrays local/human-pairs.npz
python -m research.duel.anticipation pretrain local/human-pairs.npz local/forecast.npz --device cuda
python -m research.duel.anticipation train local/forecast.npz step212 old212 local/anticipation.json local/choice.npz --device cuda
```
