# What happens a second after the wrist lets go?

On the [first return to full shifts](FOLLOW.md), the predicted
short gain hid extra races over the next two seconds. The proposed
skill cannot learn from what happens after the practice reset ends.
Can we estimate the next second from three snapshots at the end of
practice, then use that estimate to teach the touch?

## Prediction before the new fit

Use only the puck position and velocity and the positions of both
blades at 0.20, 0.30 and 0.40 s. A small network should estimate each
skater's share of control in the following second more accurately than
assuming that possession over the last tenth persists. Measure the
mean absolute error on possession margin on fitting-pool games
divisible by seven. Compare also to predicting an even contest.
Include both starting roles and count only full one-second futures.
Test against actual stored play on those games. The [other value
model](future.py) needs both skaters' bodies and assumes the player
is chasing. These short wrist recordings give only the puck and the
two blades, with the player in either role.

Also test whether this forecast can rank *changes* in possession
on complete reacting shifts. Use no development shifts in training.
At the first aligned wrist change in Y and Z, predict both outcomes
at 0.40 s after the decision. Compare to the actual paired margin
in the next second. Count correct directions outside a five-tick
difference, ties, misses and early endings. These comparisons
contain the motivating examples. This diagnostic cannot establish
match success. The baseline projects the difference in margin
over the final observed 0.10 s. Keep all the earlier plays even
if the network estimates no difference.

## Teaching the next touch

Use the same paired touch recordings as [the history comparison](CONTINUITY.md).
Keep all the same physical targets and limits, adding estimates of
future control for the two skaters. One snapshot sequence per wrist
choice. Fit the extra targets with whole-game cross-validation inside
the fitting games. Never use that game's own outcomes to generate its
targets. Hold all five check games out of training. During play only
the skater's existing player view and proposed movement go to the
wrist network. Both blades in this study are *teaching labels*.

To continue, demand the forecasting test above, a majority of correct
directions among material changes in the pooled check on Y and Z, a
gain in estimated future margin, and the [short physical criteria](CONTINUITY.md).
A model is not a result on the ice. To verify any new choices, play
through the next second on the real physics host with responding
players and compare possession, moving control, loose play, pressure,
checks, danger, reversals, shots and goals. Compare the original
player twice. Full shifts are needed before adopting a player.

## What the teacher actually learned

The fit used 37,778 windows. On 5,702 windows in withheld
practice games, average absolute error on control margin in
the following second was 0.187 s. Repeating the last tenth
missed by 0.274 s. Calling every play even missed by 0.545 s.
The error on an individual skater's control was 0.103 s,
against 0.142 s for the recent-control estimate.

Of 266 aligned changes on the two full draws, 242 had the
required follow-up. In 166 the observed change exceeded 0.05 s.
These are differences between two plays. A positive prediction
means the alternative should gain control relative to its rival.

| Draw | Correct sign | Wrong | Tied | Error across all available pairs |
| --- | ---: | ---: | ---: | ---: |
| Y, forecast | 71 | 31 | 0 | 0.301 s |
| Y, last tenth | 39 | 19 | 44 | 0.451 s |
| Z, forecast | 44 | 20 | 0 | 0.372 s |
| Z, last tenth | 24 | 11 | 29 | 0.468 s |

That is 115 correct signs in 166 material changes. The forecast
still missed the size of each draw's loss. It predicted −0.05 s
on Y and −7.15 s on Z. The actual changes were −8.75 s and
−2.04 s. The two draws share initial conditions. These checks
support trying the lesson and looking for actual gains on ice.

Run from the project root with the local work directory under
`local/duel`, using the same training material as the other
[time study](CONTINUITY.md).

```sh
python -m research.duel.horizon local/duel local/duel/outlook197.json local/duel/outlook197.npz local/duel/rigs local/duel/reach17 --device cuda
python -m research.duel.outlook local/duel/outlook197.json local/duel/outlook197.npz local/duel/fold198.npz local/duel/rigs local/duel/reach17 --device cuda
python -m research.duel.aftertouch local/duel/contact20.npz local/duel/replay167 local/duel/history146.npz local/duel/age165.npz local/duel/response29.npz local/duel/tip130.npz local/duel/fold198.npz local/duel/outlook197.json local/duel/next199.json local/duel/next199.npz --choices local/duel/picks199.npz --device cuda
```

The second command refits the forecast for five separate groups
of source games. Each training row uses an estimate fitted without
its group. Only the scoring rows use the full fit. No future
events, source game or contact record are fed to the player.

## The resulting wrist still fell short

The carrier intervened in 20 of 558 plays. Its predicted total
margin over the following second slipped to 181.37 s against
182.14 and 182.00 s with no change. Its measured margin on the
last 0.10 s was 21.46 s against 21.87 and 21.78. Moving control
dropped to 143.30 s and race ticks increased to 1,232.

The defender changed ten of 378 plays. Estimated next margin
rose to −66.42 s against −66.70 and −66.71. Actual margin in
the last 0.10 s rose from −10.07 and −10.15 s to −9.73 s.
But actual moving control fell from 23.87 and 24.06 s to 23.78.
Danger rose to 562 ticks from 557 and 554. There were still
five clears while beaten and 20 abrupt reversals. Both roles
remained scoreless. No weights were exported. A better forecast
of the outcome did not reliably improve the *choice* between
these competing motions.
