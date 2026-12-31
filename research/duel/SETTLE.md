# The first six decisions after the check

Across 106 direct interruptions by the defender in pressB, the next control in the following 1.30 s went to the defender 89 times, the opponent 11 times and neither player six times. Only 31 counted as a clean takeaway. The first grip of those 58 failed recoveries lasted a median of 0.21 s. The custody rule attributed 19 losses to simultaneous touches, 15 to an opposing touch, 15 to excessive blade distance, three each to excessive relative speed and an expired touch, one to height and two to the observation window. That describes the failure. It does not prove which command caused it.

**Prediction.** Training a skater on the first disputed grip will turn more interruptions into half-second clean takeaways. Count them over all scheduled starts, including missed and lost challenges. Compare the skater equipped with the new reader with and without this single change to the defender. Keep the same other skater and goalie pair. Check trailing emergencies, surrounding pressure, time in control, gross reversals, skating, goals, long pushes and the total number of interruptions. Opponent control is a cost. Clearing alone is not the goal while we already have the puck.

Collect counterfactual practice with the new reader for both skaters. Give a recently pressed player a bounded choice of unchanged controls, a lateral acceleration, a pivot, one small wrist change, or a combined choice. A foot change lasts up to five decisions. A hand change is only one decision. Look at possession on every decision and immediately release the turn if the grip is lost. Learn from each player's ongoing reactions for 0.80 s. Include two unmodified controls at every challenge. Reward ongoing possession, speed, breaking reach, avoiding counters and moving out of a tie. Penalize dangerous pushes and loose pucks. All training uses G001–040, omitting multiples of eight. Keep the games divisible by seven aside for diagnostics. The outcome scorer can see true custody. The intervention sees only its own observations and the inferred grip.

### Use the other practices

In the initial partial collection about six percent of attempts produced a usable branch before checking the duplicate controls. A short chance for a clean recovery is uncommon. Use the Link and neural skater recordings to predict whether a grip is likely to last. This separate network sees the blade and body estimates, the current request and the recent history, predicting the outcome under ordinary play. Evaluate the Brier score for half-second holds against the training prevalence on separate practice games. Anticipating a loss is useful information. It cannot prove changing a command will prevent it.

For choosing between actions, train both the direct neural comparison and the same comparison with those predictions as additional features. Use the average paired value on the held practice games to choose between these two. Always keep the option of sending the original action. Freeze the model before any development comparison. Keep all the development pairs even if play regresses.

## Lesson result

The first grip was difficult to forecast. The prior trained on 125,565 ordinary windows, with 21,565 held out. In the 851 held cases soon after opposing control it improved Brier score for a rival recovery within 0.8 s from 0.252 to 0.193. On retaining the puck for half a second it changed the score from 0.1328 to 0.1326.

The 2,662 practice starts gave 249 paired trials. The repeated controls disagreed on 27. We fit on 185 and checked 37 from separate practice games. With direct prediction the network changed 20, gained on six and lost on seven. With the prior it changed 23, gained on eight and lost on seven. Mean paired values were −0.099 and −0.010 respectively. Neither increased the count of clean recoveries. Both lost one escape. As planned, the code kept the parent and exported no new player. An individual winning branch in practice still has a lesson to teach. It doesn't show that the neural player has learned to choose it.

```sh
python -m research.duel.retain eye27.npz response29.npz retain31.npz keep31.json paired.npz duals.npz battles29.npz --device cuda
python -m research.duel.scrimmage night-3-brain.npz renewal-6.npz read28.npz read28.npz chart30 learn.npz close17.npz --transfer --seed 854438
python -m research.duel.secure fit chart30 response29.npz value30.npz fit30.json --device cuda --prior retain31.npz
```
