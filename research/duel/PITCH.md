# When the poke passes over the puck

In the first Switch exchange, 72 opposing control spells had an approach within 38 cm in the horizontal plane and no qualifying defending contact. At the closest approach the centre of the defending blade was higher than 22 cm in 48 of them. On the skating revision those counts were 60 and 36. The puck can bounce and the blade can be lifted by a rival. A height difference alone does not tell us whether a defender could have reached the puck.

**Question.** Can the defender choose an earlier change in pitch that actually breaks a carry? Keep skating, roll and yaw in the hands of the existing player. A steep pitch brings the blade down and can also shorten reach.

**Prediction and measure.** Comparing the same defender to Switch on all 246 nine-second shifts with Switch starting on the puck, a learned pitch correction will increase the number of shifts with a clean takeaway. Use the same first 15 ticks of separation and half-second control in the next second as before. Report disruptions that leave a dangerous puck, time exposed to the rush, clears from behind, goals, total control on both sides, late losses and sharp reversals too. The development films led to this question. There is no claim of fresh test data.

## Teaching

Use separate games of practice, G001–040 except multiples of eight. Pick frames as the rival controls a low puck within range, including the approach to a possible contact. Use at most four per skater per opening and at least four decisions between samples. Keep games divisible by seven aside for a diagnostic. Do not select samples on whether the puck will be touched, released or lost later.

At the same instant let the defender keep its earlier controls, or lower the blade toward one of six pitch settings over five decisions. In all cases respect the speed limit and return to the original control as soon as it is legal. Only pitch changes. Shuffle each set and repeat the original action. Exclude mismatched starts and divergent neutral controls. Run the full 40 ticks with ordinary physical contacts unless someone scores. Players follow the recorded continuation for this short check. Later they react freely on both sides. Practice does not measure the half-second hold.

Fit a neural model on the value of the change compared to doing nothing. Require an increase in direct disruptions and in the margin of controlled time on the separate practice games to continue. Check the approaches from behind separately. Only a favorable screen earns a longer comparison. The player sees its own normal observation, previous wrist and current request. The contact, remaining time, seat, opponent commands and replay data stay off the ice.

## Full nine-second shifts

Across all 246 openings an early change in blade pitch **did not win
more clean takeaways**. Each player won 34. The change gained a win
on 11 starts and lost one on 11 others. The game-level interval
is −2.85 to +2.85 percentage points for the difference.

| Defender | Direct | Clean | From behind | Control (s) | Rival (s) | Moving without pushes (s) | Full moves | Reversals | Rush danger (s) | Goals for / against |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Switch | 107 | 34 | 23 | 447.77 | 850.35 | 297.81 | 91 | 684 | 270.69 | 1 / 4 |
| Pitch | 114 | 34 | 18 | 411.19 | 884.55 | 264.77 | 76 | 734 | 293.96 | 1 / 2 |

The new defender gave up two fewer goals. A low approach can also
shorten the available reach. Goal counts alone would hide a loss of
70.78 s of possession margin. The ordinary skater remains the reference.

- At 0.86 s of 0092-red, Blue has the blade centre 53 cm from
  the ice against a 9 cm puck. With the intervention it is 23 cm
  high. Both sticks touch at 0.87. Blue begins an uninterrupted
  2.04 s carry at 0.94 s and has 6.78 s in total.
- On 0070-blue both versions of Red interrupt at 0.76. By 1.04
  the ordinary backhand is 17 cm from the puck. The changed grip
  is 43 cm away. Red loses 5.59 s of control.
- In 0015-red both defenders have the puck at the goal line.
  The ordinary player has control on the scoring tick and still
  concedes. In 0008-red the change also avoids a goal despite
  letting the attacker control it longer.

```sh
python -m research.duel.run exchange.npz exchange NIGHT3.npz renewal-6.npz exchangeJ --both --defender drop44.npz --carrier switch22.npz --seconds 9
```

## Repeating the four early differences

Removing all four pairs leaves the same number of clean takeaways
and two fewer goals against the lower blade. Replaying both skaters
on fresh ice also leaves both differences unchanged. The defender
lost 70.78 seconds of control margin originally, 70.21 with the four
pairs omitted and 69.50 after substitution. Two repeat pairs still
diverged early, 0033-red and 0110-blue. These results cannot attribute
a change within either of those individual plays to the grip.

```sh
python -m research.duel.sensitivity local/raw local/recount local/raw/coldpitch121 local/pitch-repeats --exchange --only pitch
```
