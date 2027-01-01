# The quiet interval after a takeaway

In the [breakout films](BREAKOUT.md) we saw the new carrier get
it right, then let the puck escape before a second opposing check.
Of the 38 clean wins which never became breakouts against Evade,
26 ended with the blade too far away or the last touch too long
ago. Watch 0018-blue. Red is already clear of the other skater.
Seven ticks without control interrupt the rush.

## A lesson from the next contact

A recurrent wrist has already learned from Link. A skater can still
make two different wrist requests from almost the same situation.
What would a player do here **if the next touch were a good one**?
Try learning that difference. Keep the original player and add
a small change in the direction its successful plays differ from
its ordinary ones. Predict the need for that change from the
skater's own observations. No reset, source ID, game clock,
opponent input, observed contact or referee signal goes into a player.

Use paired three-second practices and both skaters, from training
games 1–40 with every eighth left out. Games divisible by seven
are for the practice check only. The pupil, earlier opponents
and Link made the recorded motions. A wrist can only receive credit
for requests actually made. Use the same mirrored current and
previous views, the last wrist command, recent velocity, the
current skating request and the other skater's delayed position
and blade. Never supply the next wrist request as an input.

Teach one network to predict the ordinary pitch and yaw change,
and, using only successful instances, the change that accompanied
another touch and nine more reads of uninterrupted possession.
Teach both the next command and average motion through the next
three commands to preserve its direction. Separately predict
ownership and loss over that interval. Roll stays with the
original player. Use the same representations for both hands.

**Prediction before fitting.** On held practice games the successful
prediction should better estimate the direction and size of the next
three requests during such carries than the ordinary one. The
probability of losing it should beat a constant fitted on the
training games. Compare with the measured rate of a loose puck
and an actual change of control. This imitation comparison says
nothing yet about whether changing an action can save possession.

## Before changing an action

Apply only the learned difference between the two wrists.
Compare its effect in fresh play. Both players react throughout.
Use a small correction with a reversal limit when the player sees
current control and a risk of losing it. The current opponent's
movements are visible in the ordinary observation. Do not interrupt
an active shot or make the wrist reverse sharply.

The goal is **more moving control outside long pushes and more
control time minus opposing time**. Report both directions of
play against the same opponent, true takeaways, carries after a
check, clearances, full moves, costs in loose time, abrupt changes,
shots and goals. Keep one-second recoveries in view even with low
breakout counts. Use a practice comparison before any full match
and leave the league player as it is.

## The motion difference is small

On the five separate practice games the mean squared probability
error for losing the current hold was 0.1012 against 0.2007 for
the fitted constant. The forecast has a signal. On 16,023 renewed
carries, the error in average motion over three requests went from
0.683° to 0.673°. Of 12,551 movements of at least a degree per
request the successful model got the direction right just four
more times. Among all 24,301 eligible wrist movements it was less
accurate, 0.859° versus 0.839°. Do not replace the ordinary wrist.

On the previously played [exchange Q](BREAKOUT.md) the starting
checker had 6,341 controller samples where the forecast risk was
below 20% during a hold. In 5.0% of these it did lose the puck in
the next nine decisions. Of 1,701 samples at or above 80%, 89.5%
lost the puck. The carrier figures are 6.4% and 90.1%. Samples in
one hold overlap. The correction averaged 0.059° in low risk
and 0.447° at high risk on the checking side.

## Six seconds from the same opening

Use the 30 positions from the approach games 8, 16, 24, 32
and 40. Play both orientations, giving 60 shifts per version.
These old development positions were left out of this fit.
Both goalies and the opponent react to the new situation.
Evade attacks and Pursuit defends. Play the originals twice,
then put the new wrist on only one skater at a time. Keep
the full shift after every change of possession. Use the same
sources, seeds, command rates, CTU and players in each comparison.

Apply the average difference in immediate and planned motion,
scaled by three and ramped from zero at 0.20 risk to full at
0.8. Require two own reads, agreement on control, a low nearby
puck and an upright player. Cap the correction at 1.5° pitch
and 2.4° yaw. Smooth out an old correction only while the
read and the range still apply. Avoid adding sharp reversals.
The player may still choose either face, speed or turn.

Require gains against both repeats on moving control outside pushes
and possession margin. Report all differences before any legitimate
input change. Require no extra goal against, no drop in one-second
direct recoveries and no increase in abrupt changes. Consider each
starting role separately. If there is a gain in one role only, it
must still face a full exchange in both roles before a recommendation.
No additional changes in this comparison.

## Repeat the comparison

Start with the [practice files and exchange Q](REPEAT.md).
Use the published skaters to reproduce the exact comparison.
A new fit can give different weight bytes even when it makes
much the same decisions. A new player needs its own report.

```sh
python -m research.duel.nexttouch keep231.json keep231.npz paired.npz duals.npz --device cuda
python -m research.duel.nextforecast local/raw local/recount keep231.npz verify236.json --tag exchangeQ
python -m research.duel.keepclose evade56.npz keep231.npz step233.npz
python -m research.duel.keepclose route41.npz keep231.npz rush233.npz
```

Run the following in PowerShell on the practice installation. Use
the file locations from your [game kit](../../SANDBOX.md).
The first command selects the held practice starts before a game
is played.

```powershell
$starts = (python -m research.duel.nextpractice angle.npz) -split ' '
python -m research.duel.run angle.npz angle NIGHT3.npz renewal-6.npz keep234/entry --both --carrier evade56.npz --defender route41.npz --seconds 6 --only $starts
python -m research.duel.run angle.npz angle NIGHT3.npz renewal-6.npz keep234/again --both --carrier evade56.npz --defender route41.npz --seconds 6 --only $starts
python -m research.duel.run angle.npz angle NIGHT3.npz renewal-6.npz keep234/step --both --carrier step233.npz --defender route41.npz --seconds 6 --only $starts
python -m research.duel.run angle.npz angle NIGHT3.npz renewal-6.npz keep234/rush --both --carrier evade56.npz --defender rush233.npz --seconds 6 --only $starts
python -m research.duel.nextpractice keep234 tally234.json
```

## Forecast the loss, leave the wrist alone

Across 60 six-second openings each, both ordinary runs agreed
throughout. The carrier actually changed the command in 55
matched situations. One further pair diverged before any change
could have affected the puck. The checker changed 40 with no
early differences. No skater scored or took a credited shot.
Each player used the same opponent as its own reference.

| Measurement | Evade | With wrist | Pursuit | With wrist |
| --- | ---: | ---: | ---: | ---: |
| Own possession | 132.44 s | 123.47 s | 67.91 s | 72.30 s |
| Opposing possession | 67.91 s | 70.26 s | 132.44 s | 138.53 s |
| Neither in control | 159.65 s | 166.27 s | 159.65 s | 149.17 s |
| Moving, outside long pushes | 106.29 s | 102.99 s | 46.22 s | 50.04 s |
| Clean takeaways | 5 | 3 | 5 | 6 |
| Uninterrupted one-second win | 3 | 1 | 5 | 3 |
| Breakout | 3 | 1 | 2 | 1 |
| Late win / separate clear | 3 / 1 | 2 / 0 | 0 / 0 | 2 / 0 |
| Full moves / sharp reversals | 36 / 67 | 31 / 45 | 9 / 122 | 16 / 125 |

The player with the puck lost 11.32 s of margin. Omitting the
mismatched 0124-blue loses 13.58 s. The checker kept the puck
for longer and made seven more moves, but conceded 6.09 s of
control, a net loss of 1.70 s. Neither wrist advances.
A good forecast of trouble does not identify the right correction.
[Try using the prediction to time a stride instead](READY.md).

## Is it loose, or did the other player take it?

The same neural player forecasts two different events. Over
the next nine decisions the current holder can let go and
the rival can take possession. An open-ice stickhandling
error often gives the first result alone. On 246 recorded Q
shifts both players have their own estimates. Keep samples with
two successive reads of actual control and nine future reads.
Check the physics ticks between the reads separately.

| Player and warning | Readings | Lost | Interrupted between or at reads | Other player took it |
| --- | ---: | ---: | ---: | ---: |
| Initial defender, loss ≥ 80% | 1,701 | 89.5% | 90.0% | 15.9% |
| Initial carrier, loss ≥ 80% | 3,410 | 90.1% | 90.8% | 16.2% |
| Initial defender, rival ≥ 50% | 408 | 76.2% | 76.2% | 43.1% |
| Initial carrier, rival ≥ 50% | 835 | 80.2% | 81.0% | 51.7% |
| Initial defender, rival < 5% | 8,600 | 19.7% | 20.5% | 0.4% |
| Initial carrier, rival < 5% | 20,205 | 20.0% | 21.2% | 0.4% |

The strongest rival warnings overpredict takeovers. They average
66.3% for the initial defender and 67.5% for the initial carrier.
These are overlapping reads. A single battle can appear many times
within a group or in several different groups. This is evidence
that a model can see the difference, without showing an advantage
for any particular response.

```sh
python -m research.duel.riskclock local/raw local/recount keep231.npz risk248Q.json exchangeQ
```
