# The move after the check

The [two-player exercise](ENCOUNTER.md) found a checker that
won six more clean takeaways but made 14 more sudden reversals.
Where did the reversals enter? Look first at the recorded
fitting examples. Each table tries an ordinary reach and two
alternatives against an ordinary reply. Use every stable example
saved by the recording limit on each shard. Split by the player's
estimate of its role. The input still arrives 30 times a second.
Check the first twelve requests after a choice, the next three
and the remaining play. A change in possession can shorten the
move. It cannot lengthen the twelve-request window.

## Before teaching a reply to a reply

Do the new carriers protect the puck when a checker trained
on outcomes has a reason to leave it on their stick? And can
a checker **practise against that response** without losing the
ability to run down the original player?

Use four learned decisions from one training plan.

1. Teach a checker against the ordinary carrier.
2. Teach a carrier against the ordinary checker as a comparison.
3. Teach a second carrier against a mix of the first checker
   and ordinary play.
4. Teach a second checker against a mix of that second carrier
   and ordinary play.

Each response to a learned opponent gives its replies 75% weight
and ordinary play 25%. To predict the other player's choice on a
training example, hold out its entire group of games. For the final
checker, the opponent is a carrier trained on the remaining games.
Its own teachers must also omit everything in the held group.
Apply that rule recursively. No result from the example can affect
its label through the opponent model. The only place that sees
both choices is the table of actual native outcomes. Each player
still uses its own view and decides who has the puck.

Use three groups of ten fitting games. Keep the same five
[practice games](ENCOUNTER.md) completely outside the fits.
They have been used in earlier comparisons. Use the existing
training data, without another physics reset, and collect fresh
nine-second development shifts only after the practice checks.

## Predicting a better trade

Give more weight to **moving possession** and an unbroken hold.
Credit a direct interruption through what it achieved. A held
steal counts, a late check that clears to safety counts, and
ending an opponent's carry when already behind is valuable.
A turn that pushes the puck out of reach can cost more than those
rewards. Charge the full change in sharp reversals over the rest of
the measured play and give no bonus just for reaching through a
stick. Fit six neural estimates per decision with 380 updates
each. Keep the ordinary request unless the estimated difference
minus 0.60 of the spread exceeds 0.035.

For each checker, require at least ten actual changes and positive
margin against ordinary play, over both repeats. Require at least
as much own control, moving control outside pushes, clean wins and
late recoveries or safe clears. Require a strict gain in at least
one of the last two counts. Allow no more sharp reversals or
goals against, and no drop in goal difference. For the second
checker repeat the comparison against the second carrier and
require higher margin against that carrier than the first checker.
Compare the controlled wins with actual clearances and report
the cost to the opponent's original carry.

For the carrier trained against the checker, require ten actual
changes and improvement in the original carry over both the
ordinary player and the carrier trained on ordinary play against
the same first checker. Require a better possession margin, no
loss in moving control outside pushes, no extra sharp reversals
or goals against and no lower goal difference against ordinary
play facing that checker. Also report the response of the second
checker. Do not deploy the control carrier. Test every eligible
player in both directions against a fixed opponent before any
general claim.

## Where the motion changes

In the recorded fitting examples the changed wrist never made a
sharp reversal through the first twelve requests. The rest of
the shift mattered. The fourth column below starts on the
thirteenth request, when the original player can choose a new
direction. All the checked counts using hundredth-degree commands
in the films agreed with the original full-precision reversal
totals for each skater and option.

| Choice made against ordinary play | Opportunities | First 12 requests | Following 3 | Later | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Checker, ordinary | 95 | 3 | 1 | 31 | 35 |
| Draw in | 95 | 0 | 8 | 37 | 45 |
| Clear | 95 | 0 | 2 | 25 | 27 |
| Carrier, ordinary | 101 | 2 | 1 | 13 | 16 |
| First pull | 101 | 0 | 3 | 17 | 20 |
| Second pull | 101 | 0 | 1 | 19 | 20 |

These are the first recorded cases that passed the repeat checks
on fitting games, up to three recorded cases per shard. Here
**every option is tried**, without selecting a preferred outcome.
The frequency of later changes also depends on where the puck
ends up. This distribution cannot explain individual reversals
from a held comparison.

```sh
python -m research.duel.followclock matrix181 phase255.json
python -m research.duel.answerback matrix181 counter255 --device cuda
```

## The defender stops more rushes than it starts

Each line uses the same 179 stable openings and both seats,
358 short trials. The last two counts separate recoveries after
being beaten from emergency clears. Time is in seconds. The
ordinary repeat won 14 clean, recovered three late and cleared
once. Neither side scored in any comparison.

| Player | Opponent | Changed | Original carry | Own | Moving outside pushes | Margin | Sharp reversals | Clean | Late | Clear |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | Ordinary | 0 | 67.77 | 168.95 | 141.12 | 0 | 89 | 15 | 4 | 1 |
| Checker | Ordinary | 88 | 67.77 | 170.02 | 139.79 | +12.67 | 86 | 21 | 6 | 3 |
| Ordinary | Checker | 0 | 64.60 | 157.35 | 130.92 | −12.67 | 87 | 14 | 3 | 1 |
| Ordinary practice carrier | Checker | 34 | 63.80 | 156.36 | 128.73 | −13.18 | 79 | 12 | 2 | 1 |
| Response carrier | Checker | 37 | 64.83 | 157.50 | 130.59 | −9.95 | 84 | 16 | 5 | 1 |
| Checker | Response carrier | 88 | 67.79 | 167.45 | 138.13 | +9.95 | 89 | 21 | 7 | 3 |
| Second checker | Ordinary | 77 | 67.77 | 169.90 | 139.72 | +11.90 | 85 | 19 | 4 | 2 |
| Second checker | Response carrier | 77 | 67.79 | 167.28 | 136.21 | +8.94 | 90 | 20 | 5 | 2 |

The first checker directly interrupted 78 carries against 65.
The opponent gave up 11.60 seconds. The defender gained only
1.07 of them and loose time grew by 10.53. It made fewer sharp
reversals than ordinary play but lost 1.33 seconds of moving
control. The response carrier recovered just 0.23 seconds of
original carry and dropped 0.33 seconds of moving control against
that checker. The second checker did worse against this carrier.

The interval across the five games for checker margin per seat
runs from −0.001 to +0.060 seconds. For the response carrier the
initial carry difference per carrying opportunity runs from
−0.008 to +0.011 seconds. Both include zero. None passed. Keep
the existing players. The next opening to study is the free puck
just after the reach. Can a player take its first stride towards
the puck that it has actually displaced?
