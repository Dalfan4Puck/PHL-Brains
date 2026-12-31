# How early can we see a second stick?

On the Q schedule (Evade attacking Pursuit), 144 of the defender's
152 direct interruptions have a full second left. In 127 the defender
had control before the attacker's first return. Only 38 completed the
clean half-second win. Eight shorter windows are excluded here only.

For those 89 failures after gaining control, apply the [first break
classification](second.py) through 1.30 s after the interruption.
There are 41 simultaneous stick contacts, 14 opposing touches alone,
12 reach losses, 11 high relative speeds, ten expired touch clocks and
one still held at the end of that longer window. These are events,
not distinct shifts. On 33 of the 41 simultaneous contacts the original
attacker regained control within the first second. The median time the
checker first held it before that simultaneous contact was **0.09 s**.
The opponent is observed **0.10 s late**. Waiting to see a countercheck
before trying to separate the blades can be too late.

## Forecast before choosing a stroke

Predict the other blade's horizontal position now and 0.10 and 0.20 s
ahead in our current frame. Compare with taking the delayed observation
and moving it at the reported skating velocity. Also report keeping
the old position. Estimate the risk that the other blade lies within
0.48 m horizontally and 0.32 m vertically of the puck at each time.
This is geometry, not a contact label. Check squared probability error
against the rate in fitting games.

Use the earlier paired practice data, both skaters. No live matches
or exchange shifts enter this fit. Only games 1–40 excluding multiples
of eight are eligible. Withhold multiples of seven throughout fitting.
Require smaller mean horizontal error than translation at all three
horizons for the nearby contest (our blade within 1.25 m and the
opposing body within 5.3 m, low puck), plus lower probability error
than using a constant rate there. Report error near actual threats
separately. A successful forecast may supply options to the skater.
It cannot promote a player.

The skater sees only its own present and earlier observations. The
other player's view supplies coordinates during training and can be
checked against the three-step delay and both players' readings of the
same puck. No stored play, opponent command or contact flag enters
inference. Check that the same action can be replayed one decision
at a time with the normal information delay.

## The other blade in a fixed frame

The old [recurrent reader](anticipate.py) already predicts the
other stick relative to the puck now and a tenth of a second ahead.
Here [a separate network](tipcast.py) predicts coordinates in the
skater's initial frame at three times, plus the probability of a blade
being near the puck. The simple comparison below moves a delayed stick
at skating velocity. This is a forecast comparison. It does not
measure the effect of replacing any full controller.

On five withheld practice games there are 40,146 close frames in
both directions. These are correlated moments. Error is mean horizontal
distance in metres. The last two columns are Brier scores. Lower is
better throughout.

| Horizon | Old position | Skating estimate | Learned | Estimate when close to puck | Learned when close to puck | Constant risk | Learned risk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Now | 0.705 | 0.327 | 0.132 | 0.368 | 0.106 | 0.160 | 0.031 |
| +0.10 s | 1.356 | 0.616 | 0.259 | 0.719 | 0.200 | 0.157 | 0.051 |
| +0.20 s | 1.969 | 0.886 | 0.371 | 1.034 | 0.315 | 0.154 | 0.065 |

One fit, 5,400 updates and 502,647 training frames. Broader held
approaches numbered 83,029. Both players see the other stick with a
three-request delay, which is verified against the other player's own
recorded view for every sample.

```sh
python -m research.duel.tipcast tip130.npz tip130.json battles29.npz paired.npz duals.npz --device cuda
```

## Does starting the pull early matter?

**Before collecting.** Try the ordinary hand twice and six candidate
wrist motions on the same pressure approach, against an active skater.
Use the [combined player](TOGETHER.md) in both seats. Try only the
initial defender's hand. Let a request start on the approach to a
threatening blade. Keep updating both forecasts and the puck for up
to six decisions even across a suspected change of possession.
The skater can also leave the ordinary wrist in control. No access to
the current rival pose or actual contact. Keep roll, yaw and pitch
within the existing limits and limit changes of wrist speed when
reaching. Play for 1.6 seconds with held goalie commands.

**Prediction.** More direct interruptions completed with half a second
of control, without losing overall time margin. Inspect early shared
contacts and the original carrier's return within a second. Charge a
return even if the defender touched first. Check moving control, fast
threats, wrist reversals and goals. These are practice choices on the
same 3,400 attempted starts as [the close turns](PEEL.md). Fit and
choose on the ordinary training split. Judge the frozen choice on
practice games divisible by seven. Require at least ten changes there,
a net gain in clean wins, positive time margin change, no extra goals
against, no increase in time facing a fast breakaway and at most one
extra abrupt reversal per ten changes. Repeat checks omit drift over
0.01 and conflicting ordinary outcomes. Keep results for a forced
stroke distinct from results for a learned decision. A full paired
game remains necessary before replacing a skater.

## Does the forecast travel to a different opponent?

[Compare the two estimates](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/mentor-transitions/see-the-stick.html) · [Run the check](REPEAT.md#see-the-other-stick)

Run the frozen network on **both** views of all 246 Evade vs Pursuit
shifts. Both panels in the film show the same unmodified play. A purple
ring marks the prediction. The teal point marks where the opposing
blade actually arrived. For the longer horizons the film shows the
prediction made earlier, aligned with the instant it is trying to read.
The first example favours the network and the fourth favours skating.

There were 43,301 nearby samples with all three time targets. The
second and third columns are mean horizontal error in centimetres.
The last pair of errors uses only times when the opposing blade
was within the defined distance of the puck at that horizon.

| Target time | Skating | Forecast | Nearby threats | Skating on threats | Forecast on threats |
| --- | ---: | ---: | ---: | ---: | ---: |
| Now | 34.34 | 14.55 | 9,087 | 37.59 | 10.35 |
| +0.10 s | 66.24 | 31.30 | 9,017 | 74.38 | 20.06 |
| +0.20 s | 96.18 | 45.95 | 8,898 | 106.94 | 32.00 |

The probability errors were 0.033, 0.055 and 0.070. The best constant
after seeing these particular targets gave 0.166, 0.165 and 0.163.
The first shift also reproduced 491 individual predictions including
the wider approaches. Those decisions use only the skater's three
observation times. Future samples supply the labels for evaluation.
None of the shifts in this table used the new forecast to choose an
action. Repeated frames in the same possession are correlated.
