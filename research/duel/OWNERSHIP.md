# Who has the puck just after a hit?

A player who has just won the puck can keep trying to check. A carrier whose pocket was picked can keep skating as if they were free. On the 276 approach shifts in B, the starting defender's possession estimate was right on 96% of decisions. On the first decision of each new hold that dropped to 82.8%. Only 316 of 409 first reads of our own control were correct.

**Prediction.** A network that sees estimates of the puck's most recent impulse will recognize a new carrier sooner. Measure correct first reads after the observed ownership changes from another state to a skater. Check both new owners separately and keep all decisions, including loose pucks, as a guardrail. Evaluate on the same frozen match tapes before drawing conclusions about actual play. A different read on a saved tape does not change any game outcome.

## Training and use

Use the ordinary view on this decision and the two preceding decisions. Estimate how the puck departed from a straight glide by compensating for our translation, rotation and the last interval of the 100 Hz clock. Estimate closest blade distances during that interval. Use only the usual delayed rival. Keep the model recurrent so it can remember an impulse even after the puck stops accelerating. A training label may know which skater touched the puck. No such label or absolute position goes into the player.

Use paired practice and constructed duels in G001–040, omitting multiples of eight. Omit multiples of seven too when fitting. Pick a checkpoint by how well it estimates probabilities on the latter group, including the few frames just after control changes. Preserve the existing predictions of puck travel and future touches. The skill still needs a comparison in actual play before promotion.

## Frozen film

On all 276 recordings from pressB, each seat gives 49,313 decisions. The first row of each shift is included. At a change into possession, compare the prediction at the next decision with measured control. Both seats watch the same events, so do not count these as twice as many independent samples.

| Starting role | Original correct | New correct |
|---|---:|---:|
| Defender, all | 47,325 | 47,680 |
| Defender, change into either skater’s control | 985 / 1,190 | 1,033 / 1,190 |
| Defender, close changes | 381 / 547 | 421 / 547 |
| Carrier, all | 47,494 | 47,922 |
| Carrier, change into either skater’s control | 986 / 1,190 | 1,033 / 1,190 |
| Carrier, close changes | 458 / 628 | 498 / 628 |

The median error for the opposing blade fell from 28.4 to 11.0 cm in 24,197 near observations, and from 58.7 to 26.3 cm for the 100 ms forecast on 23,727. The comparison is with extrapolating the delayed blade using body velocity. The reader with blade prediction used checkpoint 1,000 of a 2,750-step run. The [full game comparison](EXCHANGE.md) shows why a better read alone is insufficient.

```sh
python -m research.duel.observer eye26.npz paired.npz duals.npz --device cuda
python -m research.duel.observer eye27.npz paired.npz duals.npz --device cuda --sticks --seed 95105
python -m research.duel.readback eye27.npz . r23 pressB reaction27.json
python -m research.duel.twoway switch22.npz read28.npz --observer eye27.npz
```
