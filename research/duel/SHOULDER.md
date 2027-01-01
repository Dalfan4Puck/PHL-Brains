# Can the carrier put the body between the other stick and the puck?

The [turn alone](KEEP.md) can keep the puck moving but give away
the current hold. The [longer swing](STRIDE.md) loses contact
even without an interception. Teach one skater **when to step
and where to take the puck at the same time**. Watch its next
touch. An extra loose-puck race can disguise a failed carry.

## Prediction before collection

A neural choice of step and pull together can keep the current
possession longer than either movement alone. In particular the
player trained against [a defender that tries to win it back](RECOVER.md)
should lose less time to those checks than the one trained
only against Pursuit. Seize is experimental. We do not assume
its check is stronger on every rush.

Use Evade as the carrier in both arms. The two defending players
differ only by the learned stick response. Start with the 2,520
[training openings](ANGLES.md) for each, matching seeds. Keep
multiples of seven out of all fitting and normalization. No
exchange fixtures. Opponents play out each continuation live.
A player's entire history is restored after scouting. It never
sees whether the trial came from an opening where a check worked.

## Choices on the ice

The carrier uses the visible motion of both sticks, its own prior
inputs, a second estimate of control, and the predicted position
of the opposing blade over the next 0.2 seconds. At the first
predicted check on a carry, cross three options for the skates
(unchanged or either lateral direction) with three for the wrist
(unchanged or either curved pull). Keep the forward, pivot, stop
and sprint inputs with the underlying player. Recalculate the
pull as the blade, opponent and skater move. A predicted turnover
ends the step. No script holds the player in a lost battle.

Play all nine choices and a second ordinary attempt in shuffled
order. Follow through for 1.5 seconds or until a goal. Repeated
ordinary attempts must agree on the goal, the original hold to
within 0.08 s, and each player's control fraction to within 0.08.
Report discarded rows. Only the labeler can use true possession,
the other player's requested motion, actual contacts or the score.

Evaluate the trained choices against **both** ordinary attempts.
Also limit the same fitted choice to just steps and just pulls
for comparison. Require at least ten changed decisions, gains
in original hold time up to one second and overall control margin,
no loss in moving control outside pushes, no extra sharp reversals,
no extra goals against and no drop in goal difference. Count early
giveaways, pressure, escapes, changes of stick face while controlling
and roll flips. Keep all mistaken reads in that comparison. If it
qualifies, check it against both opponents on the 246-start draw.

## How to grade the combination

The original hold and the net possession margin are separate
outcomes. The next 1.5 s include the first 0.40 s and the final
0.30 s. Charge for turning the puck loose early, letting the
opponent win it, getting crowded against an obstacle or repeatedly
shoving the puck. Count controlled changes of side, skating
outside long pushing contacts, progress and goals. Do not give
points for the mere choice to step or for a missed poke. Goalies
hold their controls in this exercise. They react on the later
six-second checks and nine-second comparisons.

Fit two identical ensembles of six networks, 480 updates each,
one per checking opponent. Compare each against the other on the
same plays. Use the mean change of utility over the unchanged
request, less half a standard deviation across heads. Require
a gain above 0.035 to change. Keep the identity of the opponent
and which move it actually made out of the features. Also log
which changes were real. A request to take the same step as the
underlying player can make no difference.

In a pilot to verify the training data, the first three decisions
came from fitting games 34, 1 and 9. Pull A could change the
original hold from 0.11 s to 0.84 s in the third, but also
from at least one second to 0.51 s in the first. The fourth
opening gave no decision. Do not include a second copy of these
examples. Compare the third and first examples on fresh engines
with live goalies. Full-shift outcomes can disagree with which
pull looks better at the first touch.

## A six-second check with both goalies reacting

Open a fresh native rink for each branch. The initial states
and histories matched before the first input that changed.
Both ordinary repeats gave the exact same control and scores.
All twelve shifts ended scoreless. These are training examples,
chosen after the pilot to show two different outcomes.

| Opening and choice | First hold after the decision | Total control for Red |
| --- | ---: | ---: |
| 0545, unchanged | 0.11 s | 3.72 s |
| Pull A | 0.84 s | 0.89 s |
| Pull B | 0.09 s | 0.68 s |
| Pull A and step A | 0.84 s | 0.89 s |
| Pull A and step B | 0.12 s | 0.56 s |
| 2119, unchanged | ≥1.00 s | 4.73 s |
| Pull A | 0.53 s | 2.88 s |
| Pull B | 0.11 s | 0.81 s |
| Pull A and step A | 0.17 s | 1.62 s |
| Pull A and step B | 0.50 s | 1.59 s |

In 0545 the new command came at 0.13 s. Pull A avoided the
opposing blade. The puck then came loose at 0.97 s. Blue
gained control at 2.44 s, past the end of the short practice
window. Step A was already the underlying player's choice for
the entire turn. Forcing the same step made no difference.
Changing to step B did. In 2119 the decision was at 1.77 s.
All four active choices lost the puck earlier. A neural player
needs the option to do nothing extra.

```sh
python -m research.duel.protectfilm NIGHT3.npz renewal-6.npz seize204.npz evade56.npz response29.npz tip130.npz eye27.npz angles188.npz physical215 --index 545 2119 --moves 1 2 4 7
python -m research.duel.stepplay NIGHT3.npz renewal-6.npz evade56.npz seize204.npz response29.npz tip130.npz eye27.npz angles188.npz step212 --record 2 --parts 40 --shard 0
```

Repeat the latter command for shards 0–39. For the old checker
change `seize204.npz` to `route41.npz`, supply `--ordinary` and
use a separate directory. On a partial collection `--preview`
excludes the five held games and writes no player.

```sh
python -m research.duel.shoulderfit train step212 old212 step216.json step216.npz --device cuda
```

## The extra pull lost the first hold

Seize reached the decision in 1,677 of 2,520 attempts. Of those,
1,329 were stable and 174 came from the five reserved games.
Pursuit reached 1,690, with 1,340 stable and 181 reserved. Rows
can come from the same opening. Neither neural fit qualified.

| Opponent | Trained against | Changed / both | Original hold | Control margin | Moving free | Early giveaways | Sharp turns | Goals |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seize | Ordinary, first | 0 | 74.71 s | 103.36 s | 110.00 s | 26 | 35 | 6–1 |
| Seize | Seize | 64 / 14 | 69.72 s | 97.19 s | 106.96 s | 28 | 27 | 5–0 |
| Seize | Pursuit | 74 / 25 | 72.16 s | 100.91 s | 114.63 s | 26 | 33 | 3–0 |
| Seize | Ordinary, repeat | 0 | 74.67 s | 103.54 s | 111.19 s | 27 | 37 | 6–1 |
| Pursuit | Ordinary, first | 0 | 84.93 s | 108.44 s | 119.44 s | 23 | 39 | 6–1 |
| Pursuit | Seize | 69 / 15 | 80.26 s | 104.14 s | 114.99 s | 26 | 35 | 8–0 |
| Pursuit | Pursuit | 79 / 27 | 82.27 s | 108.89 s | 125.49 s | 23 | 39 | 6–0 |
| Pursuit | Ordinary, repeat | 0 | 84.97 s | 107.84 s | 119.16 s | 24 | 37 | 6–1 |

The new player in the Seize matchup lost 2.44 s of its original
hold relative to the one trained on Pursuit. Restricting that
same choice to steps alone yielded 72.54 s. Pulls alone gave
71.87 s. The joint choice lost to both. Against Pursuit the
Seize-trained carrier scored eight times while losing time both
in possession and while moving. Practising against a reactive
check did not automatically produce a better carrier.
