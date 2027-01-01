# When both sticks are reaching

**Before fitting.** In a partial pass over 3,443 training examples
there were 809 approaches with a physically plausible wrist change
worth at least 0.10 s of control margin over both resets. In 110 the
read of either skater was below 48%. On 68 more it would have activated
the wrong role. These are training examples with hindsight. They
suggest a problem with waiting until ownership is clear.

Teach the [same puck forecast](DEFLECT.md) to see a contested play.
It receives the three probabilities of possession, the current blade
path predicted from the last three observations of the other skater,
both estimated gaps over the next fifth of a second and the incoming
velocity of the wrist. Use the learned read of puck travel and the
[opposing stick model](ANTICIPATE.md). The extra inputs are all
computed from the same observations available to a player. Fit both
skaters from the same approaches as before, without a role label.

The policy can act during an uncertain read if either stick may
control the puck, our blade is close and the other blade is expected
to contest it. Skip a confidently loose puck, range violations and
the initial three requests. Remove strokes that reverse too sharply
*before* selecting a favourite. Use the same three requests and
subsequent pauses as the original version with continued checking
of reach. No privileged cue that a hit is about to occur.

**Prediction.** Better possession margin than either ordinary repeat
in each role after applying the activation and momentum limits.
Use one model for both roles or neither. Keep the same learning
and practice split, architecture width, fitting time, forecast
requirements at both horizons, minimum gain and uncertainty penalty.
Require ten changed choices per role, no extra goals against
or danger, no loss of time moving with control, and no more than
one additional abrupt reversal per ten changes. Compare against
the earlier policy on the same recorded inputs when available.
Report the subset behind the carrier, changes on uncertain
approaches and goals. Holding up to a live reply and both sides
of a longer shift remain separate questions.

## The full practice check

The same 7,377 matched resets as [the first network](DEFLECT.md).
On the 936 reserved approaches a zero-effect forecast missed by
7.45 cm and 18.41 cm at 0.10 and 0.20 s. The new predictions
missed by 3.98 and 12.01 cm. Large changes alone gave 9.50
and 22.69 cm compared to 22.74 and 39.09 cm. Both repeats passed.
Small changes at 0.20 s got worse, 2.03 to 3.54 cm.

| Actual role | Changes | Margin vs ordinary / second | Moving control vs ordinary | Clearances gained | Reversals | After the third request |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Carrier | 87/562 | +4.23 / +4.59 s | +2.20 s | 0 | 11 → 58 | 5 → 53 |
| Defender | 34/374 | −0.16 / −0.04 s | −0.38 s | 3 | 17 → 49 | 12 → 44 |
| Defender already behind | 16/225 | +0.02 / +0.13 s | −0.40 s | 3 | 11 → 22 | 6 → 17 |

There were no goals either way among either ordinary run or the
choices. Fifteen of 93 uncertain approaches changed, gaining 0.69 s
of margin against both repeats. The trailing row is included in
defenders. **Neither role passed.** The extra clearance from behind
comes with less time skating in control, and both roles have too many
abrupt changes in wrist direction. The artifact contains a forecast
with no eligible player roles. The delivery problem continues in
[the return experiment](FOLLOW.md).
