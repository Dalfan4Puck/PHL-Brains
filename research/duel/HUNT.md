# Go after the loose puck

**Observed failure.** In the first twenty held defending practices after update 40, the new skater controlled the puck for 0.66 seconds across all shifts versus 7.50 for Switch. In 0000-blue the new player improved control margin by 2.23 seconds without actually getting it. At 1.85 s its blade was 12.97 m from the puck. In 0007-blue the first check was a little earlier but the attacker got it back and the backchecker skated out of the play. The original player won a longer carry. These observations prompted the study. Use all 80 positions for a check.

**Prediction before training.** If each skater pays for losing the play even when its rival loses track too, the defender will spend less time far from a loose puck and have a better control margin. Compare with the [completion clock](FINISH.md). Warm start at update 40. Use the same resets, rivals, seeds, observation, wrist limits, and 96 updates with 48 shifts apiece. First check on the same held practice games at 48 and 96. Include both roles. Count the seconds more than eight metres **horizontally from the puck while neither skater controls it**, for the body centre. This number cannot prove takeaways or imply shot quality.

## One change

Keep the shared possession score and completion bonuses. Add a small individual running cost while neither skater has controlled the puck recently. Increase the cost smoothly with separation beyond 3 m. Include loss of ground to a puck that is already far away and a smaller cost for standing still at distance. Let the skater brake and turn near the puck. Leave a grace interval after real touches and ongoing control. A desperate clearance off a beaten attacker's stick can cost distance. Protect that clearance on the same clock as the recovery bonus. No cost on a shot already made or on an airborne puck. The cost uses physics only **after** practice. It cannot pick a command or enter the observations.

Take a greedy player to the full 246 development starts only if the defending practice score reduces time far from a loose puck and improves control margin against both the completion-clock skater and Switch, with no more goals against. Check the same player starting as the carrier. Report all controlled time, breakaways, recoveries, time moving with the puck, emergency checks, full moves, flicks, goals and repeatability. The other skater may respond throughout the shift.

## What the first course did at distance

Across [all 80 defensive practices](SPAR.md), each time here is summed over the full schedule. The last two columns give the skater's velocity component toward the puck when the gap exceeds three metres, weighted by time in that situation. They do not subtract the speed of the puck. Measure this after play. Skating across the puck can be useful, so check control margin too.

| Starting defender | Average gap, m | Loose time, s | Loose and over 8 m, s | Toward loose puck, m/s | Toward opposing carry, m/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Switch | 5.87 | 85.51 | 32.17 | 4.48 | 5.68 |
| Update 40 | 8.17 | 98.52 | 51.41 | 2.01 | 2.52 |
| Contrast 24 | 7.08 | 89.46 | 43.20 | 3.76 | 4.09 |

The skater at update 40 still averaged 4.35 m/s in the loose chase, versus Switch at 5.30. The bigger difference was the direction of that speed. When starting as carrier, time far from the loose puck also increased from 12.23 s to 17.21 s. Contrast 24 recorded 14.13 s.

```sh
python -m research.duel.hunt local/duel/test040D
python -m research.duel.hunt local/duel/test040D --closing
```

## Does the distance cost fix it?

No. On the [96-update practices](FINISH.md#after-96-updates), Hunt
spent **more** time far from a loose puck than Finish or Switch.
The cost did not make the skater point its speed toward the puck.

| Starting defender | Average gap, m | Loose time, s | Loose over 8 m, s | Toward loose puck, m/s | Toward opposing carry, m/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Switch | 5.87 | 85.51 | 32.17 | 4.48 | 5.68 |
| Poke 96 | 6.54 | 84.00 | 33.37 | 3.91 | 4.42 |
| Finish 96 | 6.26 | 89.43 | 38.72 | 4.38 | 4.80 |
| Hunt 96 | 6.80 | 86.34 | 44.05 | 3.80 | 4.03 |

Even when Hunt skated at 5.41 m/s on loose chases, 4.9% of its
measured chase frames were going the wrong way, versus 0.1% for Switch
and Finish. The full course used one seed. This result rules out
relying on this trained player for pursuit.
