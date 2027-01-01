# The price of giving up a recovery

In the [full Seize comparison](RECOVER.md), the checking wrist
forced the opponent to let go for longer and conceded two fewer
goals. Yet it lost nine clean wins. On 0097-blue the defender kept
the carrier off the puck for a second in both attempts. On one
play it also got the puck back for 1.30 seconds. On the other
it made an immediate clear, controlled only briefly and then
had to chase.

## Prediction before fitting

Can the player **learn when a clear is worth giving up possession**?
The regular pursuer sometimes has a clean takeaway coming without
any special move. Charge the new move for spoiling a half-second
recovery on that same opening. Give extra credit for a clearance
when a beaten defender would otherwise be facing a continuing
rush. Both labels need the ordinary and modified continuations
during training. A player has neither label when it makes a choice.
It can still use all six learned directions and the ordinary stroke.
Do not forbid a forehand, backhand or hard follow-through.

Fit on the original [short](RELIEF.md) and [long](SECOND.md)
counterfactuals. Retain both halves of an opening in the same
source game. Use the existing agreement checks and leave out
the same inspected play. Give each opening one unit of training
weight across the two durations. Use the first 1.4 seconds for
the common targets. When the full four seconds are available,
include the second race, danger, goals, later possession and
recovery before the rival. An action never earns credit for
merely touching or waving the stick. A simultaneous body collision
cannot earn emergency credit.

Use the same corrections to either ordinary repeat and average
their relative labels. Train eight game-resampled neural models
for 490 updates. Choose the highest predicted gain, reduced by
0.70 times the spread, over 0.06. Fit a second lesson with
the two conditional terms removed. This is a comparison, not
a second player to select. Keep the held practice games divisible
by seven out of all fits. These practice games have already been
used to screen earlier players, so report that dependency.

The new lesson should win at least as many clean takeaways and
recoveries or clears from behind as the ordinary reach. Require
a strict gain in at least one of those two counts, positive
possession margin change, at least as much own and moving control,
no more than one added reversal per ten actual changes, no extra
goals against and ten changes. Require both repeats to agree on
this decision. Report what the other player did, including time
in the later race. Do not send a player to the exchange schedule
if it misses the test. A fresh trial there has to keep both the
clearance and recovery counts in view with reactive goalies.

## More recoveries later, fewer immediate wins

The short and long fitting sets contained 818 and 471 examples.
Reused checks on 119 short and 72 long examples give different
answers. The four-second totals against the first ordinary
continuation follow. Each new choice changed 39 commands at
the decision level. Both players used the same training games.

| Four seconds | Own s | Moving s | Opponent s | Own s after 1.4 | Direct | Clean | Late stops | Reversals | GF / GA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 21.16 | 20.00 | 118.68 | 13.86 | 14 | 0 | 1 | 2 | 0 / 2 |
| Without the two terms | 23.36 | 19.71 | 102.27 | 14.76 | 21 | 1 | 3 | 12 | 0 / 2 |
| Cost for giving up a recovery | 27.02 | 23.50 | 105.03 | 18.09 | 19 | 0 | 3 | 16 | 0 / 1 |

The extra terms gained 19.51 s of margin against the first
ordinary run and 20.37 s against the repeat. But all three
late stops were delays and neither controlled wins nor lasting
clears improved. Fourteen more reversals for 39 changes is
well over the limit. On the short exercises the player gained
eight direct disruptions and a separate clear but lost 3.01 s
of moving control with no extra clean win. No weights qualify.
Rewarding what the checker might sacrifice still leaves a
mechanics question. Can a different blade path deliver a puck
the skater can reach again? See [curved strokes](CURVE.md).

```sh
python -m research.duel.recost follow112 rematch120 lesson246.json lesson246.npz --device cuda
```
