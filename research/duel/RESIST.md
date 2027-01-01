# If the other player changes direction

A checker cannot know what the carrier will try. We can still see
what the *same* check did against different replies in training.
In the first 335 attempted [paired challenges](ENCOUNTER.md)
inspected during collection, 123 tables came from aligned fitting
games. In 113 decisions the player read a rival carry correctly.
For 49 the defender was already behind when making that read.
Changing the move could gain a late recovery or a clear against
at least one answer in ten of those 49. It could gain one against
all three answers in only one. These are opportunities found with
hindsight, relative to the ordinary move facing the same reply.

There were also 119 correct reads of an existing own hold. In 42,
the *same* proposed move gained over 0.04 s of control margin against
one reply and lost over 0.04 s against another. Looking only at the
original hold and the same tolerance, this happened just five times.
An early protection decision should include the original possession
and the risk of an unfavourable reply.

## Prediction made during collection

Add one paired lesson to the three earlier fits. Both roles share
weights, features and an action rating. The player has to read which
role applies for itself. The defender will gain more direct controlled
recoveries plus separate late clears than the ordinary skater,
and end more time on the original enemy carry. The carrier facing
that trained defence should keep more of its own original hold than
the unchanged skater or the single-opponent lesson. No other skater's
view, role, planned move or true control enters the network.

Score each side's own result, then subtract half the rival's gain
from holding the original puck, a recovery or moving with control.
Give the defender additional credit for ending the rival hold
*when already beaten*, with a separate reward for an emergency win
or a safe clear. There is no reward for just waving the stick.
Measure changes relative to taking no action against the **same**
reply. Average the two original repeats before comparison.
Half the decision target is the average across all three replies,
one quarter the ordinary reply and one quarter the worst change.
Other outputs predict average changes. A move that changes no
command earns no training credit against that reply. Show actual
measured differences regardless of any changes at evaluation.

Use the same training games, five networks, training length,
cost, seeds and check games as the [other lesson](ENCOUNTER.md).
Use its original practice criteria for each role. Additionally
require ten actual interventions, no extra breakaway time and
no increase in the opposing original hold for a checker. Require
an increase in the sum of clean recoveries and non-recovery
late clears (one per play), without losing a late stop. Require
more original carry time against the new checker than the
single-opponent lesson and unchanged player, and improvement
over the unchanged carrier when facing the original defender.
Record both directions of play even if the lesson fails. Keep
the two other learned replies in the comparison. Examine the
paired change per game. No claim about match performance on
this practice set.

The two roles can run separately for evaluation or together in
one player if both qualify. The same skater can be the attacker
and become a defender, or win the puck and be challenged again.
Full shifts must pass the same [two-way comparison](LINE.md).

## One network with different reactions

The [179 practice comparisons](ENCOUNTER.md) yielded 70 actual
checking changes against ordinary play. The original opposing
carry fell from 67.77 to 60.44 s, including 29.72 to 27.17 s
when the player was already beaten. Breakaway time fell from
21.98 to 19.81 s. Direct disruptions went from 65 to 76,
clean wins from 15 to 18 and the union of clean wins and late
clears from 16 to 21. On decisions starting behind, the
defender made 16 direct late hits instead of 12, two emergency
recoveries either way and three clears instead of one.

Possession margin rose by 11.49 s. Own time fell 1.22 s and
moving time outside pushes fell 1.29 s. Sharp reversals rose
from 89 to 106. The 19 new attacking changes against the
shared checker raised the original hold from 60.44 to 61.29 s
against 60.57 s for Straight. They lost 0.58 s of overall margin
and 2.09 s moving outside pushes. Against the ordinary checker
the hold grew by 0.96 s but margin fell by 0.90 s. No goals for
or against in any of these comparisons. Keep neither role.
