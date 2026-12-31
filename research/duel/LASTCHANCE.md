# Last chance to get the puck off the blade

On the 276-start reference (pressA), there were 219 shifts where the carrier at some point got over 65 cm ahead. The defender played a direct interruption from behind on 25 shifts. Ten shifts had a recovery after such a check, zero a verified emergency clear without recovery. Could a single well timed wrist action change that?

**Prediction.** A defender trained to dislodge the puck in a losing race will get more [emergency recoveries or clears](DRAW.md) on all 276 starts. Count a successful recovery only once. Report the two outcomes separately, including clearances followed by a full second without an opposing hold. Show changes to clean takeaways, opponent time and goals, simultaneous hits, fast reversals of the wrist, and possession. Breaking one hold only to give the puck straight back is a poor result. The strict clear rule is unchanged, even when a forward deflection out to the side looks useful.

## Lesson

The older wrist trials started from reconstructed contacts and replayed the other inputs. They ran for 40 physics ticks. A clearance requiring 30 more ticks after contact leaves only ten ticks to change the outcome. In these new trials, play both sides to a challenge with the ordinary neural players, then run 27 more decisions (90 ticks). Let the defender consider one legal change of pitch, yaw or roll while losing a race. Give both players their own memories back at the branch and let them respond to the actual outcome on every later decision. Do not force follow-through or feed future positions to either skater. Include the exact unchanged action twice.

Use only practice games G001–040 excluding multiples of eight. Keep diagnostic games separate from the fitted weights. Both skaters use the same view as the ordinary player. Rewards can see true control and traffic for learning. No live decisions use the true possession or touch label. Keep the earlier decisions intact, including after successful turnovers. Do not prescribe a swipe just because the skater is behind.

## Comparison

For an exploratory screen use pressA and change just the defensive wrist against the same carrier on every start. The training pool excludes these games. We have seen the reference results, so this is development work. Keep the original and report any physics drift before the first change. A later confirmation needs new positions and frozen players. The longer term goal is one player that can win a race, get the puck clear when a recovery is impossible and play through a change of possession.

The first complete fit is frozen as `learned25.npz` (SHA-256 `6c9c0049a251e065fa10106c7990902ee514ce8d36b630c6cd61704ea2a401a7`) for `pressE` against `pressA`.

## What happened

2,662 openings produced 702 candidate moments. 65 failed the repeat check, leaving 548 for fitting and 89 for a practice check. On that check the fitted choice improved 11, hurt 16 and had mean utility −0.132 against the unchanged controls. We ran one exploratory game comparison to see whether longer play reversed that loss.

The same 276 starts produced no disagreement before either player changed an input. There were 61 changed requests in 52 shifts. Only 49 of those 61 came when the opponent was actually controlling the puck. The other 12 came on loose pucks.

| Starting defender | Earlier | Last reach |
|---|---:|---:|
| Disruptions | 83 | 79 |
| Clean takeaways | 28 | 25 |
| Emergency recoveries | 10 | 9 |
| Emergency clears without recovery | 0 | 0 |
| Holds of at least half a second | 94 | 95 |
| Established control, seconds | 259.67 | 260.35 |
| Time facing breakaways, seconds | 213.35 | 205.47 |
| Full moves | 60 | 60 |
| Fast reversals | 586 | 581 |
| Goals for / against | 0 / 4 | 0 / 5 |

One clean takeaway gained and four lost. The 95% source-game interval for the difference is −2.54 to +0.36 percentage points. In 0060-red the new reach leads to a lasting hold. In 0014-blue it costs a strip. At blade distances over a metre, none of eleven changes led to a disruption within a quarter-second. Keep the original wrist. Separate positioning before the challenge from the decision once both blades are near the puck.

```sh
python -m research.duel.lifeline prepare contact20.npz arms20 warm25.npz --device cuda --report setup25.json
python -m research.duel.scrimmage night-3-brain.npz renewal-6.npz carry20.npz poised21.npz chart25 learn.npz close17.npz --last --seed 713350
python -m research.duel.lifeline learn warm25.npz chart25 value25.npz --device cuda --report fit25.json
python -m research.duel.lifeline equip poised21.npz value25.npz learned25.npz
```

The recording used three collection workers with `--parts 3 --shard k` once for each k from 0 to 2. See [the analysis](EXCHANGE.md) for the second set of positions.
