# A dangerous recovery

In exchangeD, 0034-red, the defender has control for the final 52 ticks and concedes a goal. The puck runs through the crease and goes in beside the keeper. In 0056-red, the last 12 ticks are in the defender's control as well. A half-second hold is a useful statistic but a poor reward on either play.

**Prediction.** A choice trained on what happens near the defending goal will concede fewer goals on the 76 new slot approaches in both directions than the original Switch skater. The first measure is goals against on these 152 starts, not the number of pokes, a practice reward or possession near the goal line. Report dangerous recoveries, controlled exits, clean takeaways, losses of pressure, clears, wall jams and the scoring tradeoff. Compare only with the opponent, starts, seeds, duration and goalies fixed. Do not use the development examples for fitting. The number of independent source games is small. These are development comparisons.

## Practice

Sample low pucks in front of goal with a nearby defender and an attacker within 10 m. Either skater may have the puck or it can be loose. The attacking label means the team attacking that goal. Use no future contact or goal to select the positions. Keep the 231 training positions from human games separate from the 76 development positions and from past comparisons. Generate additional practice by moving 1,000 training battles and the puck as a unit to the slot. No changes to relative velocity, stick geometry, hand, speed or either goalie. Those artificial starts cannot enter the test.

Run both house goalies and both independent skaters in practice. Compare each candidate decision to two runs of the unchanged controls. Reward keeping a goal out, breaking control and getting the puck out of danger. A carry or a knock into our own crease can cost more than the gain from controlling it. Allow both a timed wrist sweep and a change of direction. The player must be able to decline both. All scoring is retrospective. The player sees only its own ordinary observations and its past inputs.

```sh
python -m research.duel.slot arrays learn slot40.npz
python -m research.duel.slot arrays angle slot41.npz --exclude .
python -m research.duel.relocate tight38.npz move40.npz
```
