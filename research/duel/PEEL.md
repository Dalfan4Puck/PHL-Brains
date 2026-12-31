# Turn out with the puck

The [half-second after a recovery](AFTER.md) is often played within
reach of the opposing blade. The carrier already learns a line before
the check. Once the other stick stays close, can the carrier turn or
accelerate in the direction that keeps possession?

**Prediction before collection.** Let the player that learned both
[Pursuit and Evade](TOGETHER.md) face another copy independently.
At the first nearby carry, learning another stride should raise
control while skating. The main measure is **total seconds of moving
control** after the decision on reserved practice games. Count both
starting seats. The new player must also gain total control margin
and reduce the time that the rival ends up controlling the puck.
Report goals, lost possessions, rapid reversals, long pushes,
half-second recoveries and spills, and all trials without an opportunity.
This is a comparison to the ordinary two-way player throughout.

Use exactly the 3,400 attempted starts of the close-contact practice.
Randomly assign one skater to get a single choice. Sometimes it must
win the puck before it has any choice. Both skaters always use
their own observation. When the player believes the puck is its own,
the blade is close and the opponent is still within reach, try the
usual movement twice and six other strides. Each alternative is a
request for a direction and sprint or pivot. Allow up to nine
decisions, cancelling early on a likely loss of possession. The
existing wrist reacts throughout. Measure both skaters for two
seconds after the decision. Goalie commands are held. A goal can end
the shift early.

Check the approach before the first different choice. Reject a
comparison if the two ordinary copies disagree on goals or more
than eight percentage points of either skater's control, or inputs
differ by more than 0.01 before the new choice. Fit on the usual
35 training games excluding multiples of seven. Check on those
multiples. Keep all repeat changes visible. Normalized observations,
forecasts and the legal controls are inputs. True possession, opponent
actions and the eventual outcome are unavailable during play.

Use the stride model already stored in the Evade player. Let the learner
compare all options before changing a command. Reward skating while
keeping control, avoiding immediate losses, escaping pressure, and
retaining the puck during an actual move away from the rival blade.
Only count the growth in space attributable to skating and puck handling
while still in control. Give no extra credit for the opponent withdrawing
its stick. Include rushed decisions that lose a goal. Require at least
ten interventions, a positive objective, no extra goals against and at
most one extra quick reversal per ten interventions. Keep the
unchanged player if any check fails. If it passes, change only the
initial carrier and then only the initial defender against a fixed
opponent on fresh ice. No change enters the house player on a practice
result.

## Repeat the exercise

Use the earlier practice positions and skaters with their original
digests. The first command is one of 40 shards. Repeat with each
shard number from 0 to 39. Hold games divisible by seven out of all
updates, even when checking a short run with `--preview`.

```sh
python -m research.duel.continuation NIGHT3.npz renewal-6.npz combined109.npz combined109.npz carve121 tight38.npz close17.npz learn.npz wide55.npz --peel --seed 841912 --record 1 --parts 40 --shard 0
python -m research.duel.peelfit carve121 combined109.npz turn121.json turn121.npz --device cuda
```
