# Intercepting a free puck before it gets to the blade

The [last two wrist commands](RECEIVE.md) could create a new
sustained pickup at only 13 of 228 held approaches. That lesson
also let the ordinary wrist see a different puck from the one its
actions assumed. Take the decision earlier, let the wrist respond
to the new line and play against a skater learning to win the
puck back.

## Prediction before selecting the starts

Compared with [Two-way](LONGSHIFT.md), a skater that learns
when to change its approach should **get to a sustained pickup
first more often**. Look for a run of at least 0.25 s of control
in the first 1.20 s, without any earlier rival possession. A
contested touch is insufficient. Count a return after a rival
possession separately. Report half-second wins as well.
Each approach counts once, regardless of repeated contacts.

Choose up to 48 natural starts per learning game, separated
by at least 45 human frames, from the regular once-a-second
sampling of replay moments. Use the two closest opposing
skaters, a low free puck out of reach of both sticks and at
least one skater within six metres. Try to include both
approaches along the boards and races in open ice. No need
to look at the replay outcome or inferred human ownership to
select a play. Keep the original orientations. Both goals
must be well away from the opening play. Keep all of games 7,
14, 21, 28 and 35 out of fitting and normalization. Exclude
games divisible by eight. No league or test data.

## Play each choice against an active opponent

Both players run the same two-way neural policy. Only one
skater gets a change of stride on the first qualifying read.
Look for confidence above 62% in a free puck, 2.35 to 7 m
from the body, close enough to the ice and away from the
goalies. Allow a choice only after two decisions. Keep the
ordinary controls and the seven legal combinations from
[entry.py](entry.py). Give the alternative up to eight
decisions, stopping on a change of possession estimate, fall
or nearby blade. No automatic brake or sprint, fixed wrist,
playbook driven by a future contact, or use of a rival's keys.
No forecast receives a label at play time.

Practice on CTU ice with **both players responding every
decision**, both goalies holding their poses and the ordinary
hand, grip, protection, check and shot models intact. Reconstruct
the approach up to the choice, including both memories. Reject
misaligned prefixes. Run an extra unchanged attempt, in random
order with the alternatives. Keep both in the report. Reject
unstable comparisons if the score is different on the two
ordinary attempts, if the own or opposing control time differs
by more than 0.10 s or if the sustained pickup outcome flips.
Count every skipped and attempted start.

Teach the neural choice the effects of the skater's action on
the body, the following blade and the first hold. Require at
least 25 changed starts and 100 aligned check examples. Require
more sustained pickups, higher control margin and more moving
control than both ordinary repeats, no loss of half-second
wins, no extra sharp reversals or goals against and no worse
goal difference. Report board approaches separately, including
stalls and wins. Check turns in both directions. If the new
choice qualifies it still needs free play against reacting
skaters and goalies, including defending after losing a race.

## Choosing a stride without visiting the five reserved games

The 1,673 starts include 592 by the boards, 409 close races
in open ice and 672 other races. On a close play either skater
can be selected. On a more uneven one, teach the closer skater
to get on the puck. Red gets 834 turns, Blue 839. There are 240
starts from the five games left out of the fit. The term "free"
at the opening refers to observed distances. A past control label
can still be active at decision time. Count those cases in the
denominator and give them no new pickup. Require identical
initial status on all nine trials.

Before fitting, compare two representations on the learning
games. Both use the same small networks, rewards and original
player. The first uses the full legal view used in sparring,
the projected distances to the puck and the legal buttons.
The second keeps a smaller view of the race and exposes the
relationships between movement direction and the projected
gaps to both blades. The projections continue measured velocity
for a short time. They cannot see the actual future bounce.
Both train on measured motion and outcomes.

Use five folds by game among the fitting games only. Try a
short and a longer fit and three degrees of caution about
uncertain choices. That makes twelve candidates. Pick one on
all of those out-of-fold predictions, then fit it on all
available training games. The five reserved games are used
only to check that one result. Do not weaken any of the
requirements above. Even a successful practice result cannot
substitute for reactive play with both goalies.

## Replay the race

Build the practice starts from the training replay arrays. Use the
[Two-way weights](REPEAT.md) and a Windows CTU host for the
physical attempts. Use fresh output directories and keep the same
source file and part count on every worker.

```sh
python -m research.duel.freecourse local/arrays local/learnmoments local/free290.npz
python -m research.duel.freeice local/models/night-3-brain.npz local/models/renewal-6.npz local/models/twoway263.npz local/free290.npz local/free291 --parts 32 --shard 0
```

Run the second command for each shard from 0 through 31. The total
includes attempts that never reached the decision and repetitions
excluded for instability. To check the fitting pipeline during
collection, add `--preview` to the command below. That mode
leaves out the reserved games and cannot write a player.

```sh
python -m research.duel.freefit local/free290.npz local/free291 local/races.json local/stride.npz --device cuda
```
