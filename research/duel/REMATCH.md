# Taking the puck back and getting through pressure

We found two problems on the development screens. A lot of interruptions end in a loose puck and controlling the puck near a defender often ends in a long push. We also found an error in teaching a chase posture from replays. An extended stick high off the ice and one near the ice can have much the same horizontal reach. So we inferred pitch from measured blade height as well as reach on training games. A second network learned which touches work best in a contest by trying small alternatives in the native game. We have already checked the fit on held-out examples from the training pool. These changes are experiments.

**Prediction.** A skater with a possession read, trained skating pressure and the corrected human chase stance will win more *clean takeaways* than Student 6 against the same carrier. Use the original [definition](DRAW.md) over the full scheduled shifts, including misses. This is the main comparison. For the attack, ask whether the wrist trained against pressure earns more moving control under pressure outside long pushes. Report total control, escapes, exposure to breakaways, verified moves, human chase measurements, shots and goals, even when they conflict. Inspect the actual emergency clear separately from a recovery. No minimum useful effect specified. Count both colours and resample source games in pairs as before.

## New positions

Select nine unaltered starts in each of G008, G016, G024, G032, G040 and G041–048. These games were used for development. No new weights were trained on them for this study. Require 285 source frames of clearance from each other, the early check and both previous draws in these games. The result is 117 starts with 39 close, 41 facing and 37 trailing. Use both rotations for **234** six-second shifts in each series. Both seats play with fresh hosts, identical opening pairs, real house goalies and the original controls. Stop at the first goal. No scores from this set are used to design a candidate.

1. Play Student 6 against itself.
2. Keep the attacker unchanged and introduce the trained defender with the calibrated stance. Compare to 1 for the main prediction.
3. Test one more change at a time against a fixed player. Include the learned touch on offense. Decide whether to include the defensive touch based on the earlier 96-position probe. Keep the choices fixed before reading scores.
4. Let the same skater play both seats, each able to switch between pressure and protection at any time. Compare to 1 to see how play has changed with both players different. That comparison cannot isolate an effect.

Record each difference in starting state, seed, seat, controls and physical history. If any match diverges before the first changed decision, retain the original, report results with the affected pairs excluded as well and repeat both arms separately. No substitution in the primary count. All shifts are development observations. Keep these positions out of later training.

| File | SHA-256 |
|---|---|
| `rematch.npz` | `2a8b5a1fb41eab560f41496ad6f57d7e2eea33ca02e7491982c8c94f5f38bd4f` |
| `poised21.npz` | `a733b0da99cb47b23342a15d9894bbc4dbc79e9437a770cd2e5f435aa971dfe1` |
| `carry20.npz` | `eb49d7456949bc32fa115061c7c440c53f041c805193f727cdf091d54e7c715c` |
| `switch22.npz` | `f695e369bc73966ca9300f77a51f537dfbff10ed9b1cd2b609b417fb5cfce131` |

### Choices locked before reading the scores

On the 96-position probe, enabling the wrist on defense reduced clean steals from 12 to 9 and half-second controls from 31 to 26. On attack it reduced opposing clean steals to 6, but more of the carry was a long push. Keep **only the attacking wrist**. The four series are `roundA` (six against six), `roundB` (poised21 defending against six), `roundC` (poised21 defending against carry20), and `roundD` (switch22 in both seats). Each name is the starting seat. Players can win and lose the puck throughout. Compare B to A, C to B and D to A. No additional arms.
