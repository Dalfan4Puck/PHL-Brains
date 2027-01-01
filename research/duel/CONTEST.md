# What would a human do with the blade under pressure?

The [general opportunity check](RECOVER.md) has enough lead on
many more opposing carries than the late reach. That still leaves
two separate decisions. Can we predict how a person would move
their blade relative to the puck as the two players close? And
can either skater use that prediction to do better in the
[three-by-three exercise](ENCOUNTER.md)?

## Prediction before fitting

Predict blade position relative to the puck at each of the
next three decisions in the skater's starting body frame.
Use a common view of the two skaters and a 0.10 s delay on the
opponent, with the same histories as on the ice. At training
time use the visible carrier estimate from [the skating study](SEPARATION.md).
On ice, the existing neural readers must decide whether to check
or protect. Supply neither human input labels nor actual contact
states. Measure geometry from game recordings. Replay frames
are correlated and give no exact reconstruction of a mouse input.

Train the motion model on games 1 through 40 excluding multiples
of eight and of seven. Measure error on the five excluded multiples
of seven. Use the [same definition of a contest](separation.py),
a visible opponent within 6 m, a low puck and a blade within
3 m of the puck. Compare motion with holding the current offset
and with continuing relative velocity. Require lower average error
for each role against both references at 0.10 s. The same games
remain excluded from all fits of the action selector.

## On ice

Give the native action selector the predicted path and deviations
from it for each of the three actions. Use the existing trained
physical model to predict the response to a request. No new reward
for resembling a person. Fit with the same seeds, lengths, training
games, opponent prediction and measures as the three initial
policies. Compare against those as well as both unchanged repeats.
Require the original promotion criteria and a higher possession
margin than the matching policy without the human estimate. Count
all variants, including ones that get worse. Any accepted role
still needs a live comparison against reacting players and goalies.

## At the next three decisions

With seed 424892 and 4,500 updates, 111,906 carrier and 36,145
checker examples were available for the fit. Sample each role
equally. On the five other games the mean three-dimensional
distance error in centimetres was

| Role | Frames | 1 step | 2 steps | 3 steps | Hold offset, 3 steps | Continue velocity, 3 steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Carrier | 19,738 | 3.95 | 10.00 | 18.20 | 34.94 | 33.76 |
| Checker | 5,970 | 8.82 | 22.59 | 41.13 | 94.02 | 60.65 |

As the opponent closes, even a 41 cm error can miss the puck.
Represent every action by its forecast deviation in metres at
all three times, the three distance errors and the change in
those errors against the existing stroke. Keep the original
42 features too. The skater can still prefer a different motion.
In a direct comparison against the matching learned alternative
use an identical opposing response, including for the carrier.
Require no increase in sharp reversals over that alternative.
Check for ten actual changes of command before accepting a role.

```sh
python -m research.duel.matchpath local/arrays hand218.json hand218.npz --device cuda
python -m research.duel.duelnet matrix181 fit181.json fit181.npz --device cuda --resist shared195.json shared195.npz --human hand218.npz PHL219.json PHL219.npz
```

A preview with `--preview` only tests the training pipeline. It
neither scores the held games nor saves a skater.

## The human path as an input to the actual choice

For the same [179 paired opportunities](ENCOUNTER.md), rerun
each fit with the human path available to the neural selector.
Change one player against the same opposing decision. For Protect
use the new checker for both carrier versions.

| Role | New edits | Margin before / after, s | Original carry, s | Clean wins | Sharp reversals |
| --- | ---: | ---: | ---: | ---: | ---: |
| Check | 100 | 17.68 / 17.54 | 68.07 / 68.07 | 21 / 21 | 103 / 101 |
| Straight | 46 | −1.66 / −4.19 | 67.31 / 66.46 | 13 / 14 | 83 / 89 |
| Protect | 40 | −14.44 / −10.20 | 61.97 / 61.65 | 15 / 17 | 87 / 84 |

Each comparison was scoreless. The carrier practising against
the new defender gained 4.24 s of margin over the matching model
without the human estimate, but still gave up 2.78 s moving
outside pushes against the unchanged carrier facing that same
defender. That carrier kept 61.55 s of the original hold. This
was an improvement of only 0.10 s. The new checker made 83
disruptions and 21 clean wins against the ordinary skater to
65 and 15 for the original. It made 12 more abrupt reversals
than ordinary play and had less moving control than the ordinary
repeat. No role passed. The estimate of human blade travel has
predictive value on the separate tapes above. These results
do not establish a better player.
