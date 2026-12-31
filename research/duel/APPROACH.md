# Can a different approach turn a stick check into a takeaway?

On the first 96-position practice screen with Pressure, 12 of 41 direct checks led to a recovery. The puck was an average of 2.28 m from the defender's body just before the successful checks and 2.51 m on misses. On 14 of the 29 failures both players struck it together. Only two successes came from a simultaneous hit. The groups have different speeds and situations. We don't know if changing the skating line would help.

**Prediction.** Teaching the defender from the consequences of different skating choices while the opponent can respond increases the fraction of starts with a clean takeaway. Test against a fixed attacking skater. Count [all scheduled starts](DRAW.md), both orientations. Report emergency clears separately, holds, direct disruptions, breakaway exposure, skating, shots and goals against. A change that only buys time in a scrum may be a loss. No minimum effect specified.

## Lesson

On training starts, play to the point where the defender reads a nearby carrier. Let the defender try a short change of skating inputs. Both players continue reading the live puck and reacting with their own wrists, feet and possession estimates on every step. Use a control and repeat that control. Compare the consequences for both skaters. The alternatives are for a decision during a contest, never a rule to chase along a fixed path. A skater who wins the puck can abandon the move on the very next decision. Predict the value of each choice only from the defender's view at the decision. Try to distinguish winning the puck, making an emergency clear, giving up a chance, and just getting close.

Fit on G001–040 excluding multiples of eight. Use both unaltered training situations and constructed pursuit drills there. A learner can train on a practice run with a reused host and fixed goalies. It cannot claim match results from that run. Select settings on the training diagnostics and the original 96-position development probe. Reserve a different set of unaltered positions for a paired comparison. Use no earlier scored rematch, backcheck or draw to tune. Keep the old results and the intervention criteria. Freeze the weights on the next comparison before reading the results. Use a new host and active goalies per scored shift.

## Match plan recorded before playing

Use `angle.npz` (SHA-256 `35b1f1e2e4856ad134b3e2836c4ac73a49a77d30747f6c570236db29b08cc205`). Take six unmodified positions from each of G008, G016, G024, G032, G040 and G041–058. All are public development games. Exclude positions within 285 source frames of any earlier check, probe, rematch, long or backcheck start and of one another. The draw has 34 trailing, 45 close and 59 facing. Play both rotations with the same opponent and both goalies, 276 shifts per arm. Each lasts six seconds or until the first goal.

- Reference A is the same pair used for the lessons. The starting carrier is `carry20.npz` and the starting defender is `poised21.npz` from the [rematch](REMATCH.md).
- In B only the starting defender receives the choice network. It remains in that seat throughout. Keep Student 6, the first pressure reader, the low stance, the defender's wrist and the carrier fixed. The original controls remain an option. End any intervention on a read of new ownership or a likely spill.
- Train at most once for the primary comparison using the completed practice set and the settings in `angle.py`. Two very short fits can be used to check the interfaces on incomplete training data. Use no weights from such fits. Do not inspect any of A's scores before B is frozen.
- Count starts with at least one [clean takeaway](DRAW.md) for the starting defender, including all misses. No minimum worthwhile effect is set. Resample the 23 source games together with both colours, 10,000 times. Keep all scheduled pairs. For any pre-decision divergence report exclusions and fresh repeats of both arms as sensitivity checks.

## Frozen before reading A

The challenger for B is `learned23.npz` with SHA-256 `7965ed395d1a417e825ab23c83a5ffcb6ca28594e58195ba2d8d8fd5a00969cc`. The hash of the sorted fixture list is `f6ef61d0e627ccc809508a7050adbed36b6b3a1c428e1454a4849ccbe26bab17`. The [carrier follow-up](COUNTER.md) is declared separately.

## What changed on the ice

Of 2,662 practice starts, 1,191 yielded a decision. Exclude 171 unstable repeats. The neural network learned from 879 and chose an alternative in 26 of 141 separate practice trials. Fourteen choices gained and six lost on the practice measure. Clean takeaways in that small set actually fell from nine to eight.

The full test used the same earlier carrier, two reactive goalies and 276 six-second starts from 23 different games. Clean takeaways rose from **28 to 31**, five gained and two lost. The gain of 1.09 percentage points has a 95% interval of −1.45 to +3.26. We cannot establish an overall advantage here.

| Starting defender | Original A | Skating B |
| --- | ---: | ---: |
| Direct disruptions | 83 | 84 |
| Half-second recoveries after direct disruption | 28 | 31 |
| Of those, from behind | 10 | 13 |
| Clears from behind without recovery | 0 | 0 |
| Half-second holds from any origin in the first five seconds | 94 | 92 |
| Control, seconds | 259.67 | 251.49 |
| Time facing a breakaway, seconds | 213.35 | 211.48 |
| Full moves | 60 | 61 |
| Fast reversals | 586 | 571 |
| Goals for / against | 0 / 4 | 0 / 4 |

Two shifts, 0073-red and 0088-blue, diverged before a different input could explain the change. Excluding them or substituting two independent cold launches leaves the takeaway count at 28 and 31. The table includes the original shifts. See [the answer from the carrier](COUNTER.md) and [the competing wrist lesson](LASTCHANCE.md).

## Run the lesson

Use [the public files](REPEAT.md). The commands assume the input files in the working directory. Practice used ten shards, adding `--parts 10 --shard k` separately for k from 0 through 9. The first command requires the game. Download chart23 to start with the second. Use new output names if you have the releases.

```sh
python -m research.duel.scrimmage night-3-brain.npz renewal-6.npz carry20.npz poised21.npz chart23 learn.npz close17.npz
python -m research.duel.angle train chart23 stride15.npz new23.npz --device cuda --report new23.json
python -m research.duel.angle equip poised21.npz new23.npz defender.npz
```
