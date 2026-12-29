# Can a skater collect a loose puck and skate away with it?

[Gather](gather.brain.json) and [Glide](glide.brain.json) are small neural entries you can edit or train. Both use the same house player and [Stride](stride.brain.json) as their starting point. The new skating controller participates when the skater has no teammates on the ice besides a possible keeper. It hands control back for carrying and shooting. Stay with the regular benchmark for teams.

## What changed

An empty stretch of ice exposes a weakness in the full-line player. A body can get close to the puck, then overrun it with the blade a metre away. In the [original 1v1](https://dalfan4puck.github.io/PHL-Brains/?run=team-1v1-g), neither skater had clear control for 83.5% of the clock. A [change at the boards](../progress/STRIDE.md) reduced one kind of stall. We still saw long stretches with both players missing a slow puck.

We collected 20,409 training intervals and 4,792 validation intervals with randomized movement in a separate CTU S5 skating drill. A small network predicts a tenth of a second of motion. We used it to train a second network to meet a rolling puck in front of the stick with room to control it. All inputs are current or past measurements. The controller learns the five skating inputs together.

Glide uses update 300 and keeps the house wrists. Gather uses update 100, brings the stick down smoothly when there is space and returns to the house controls sooner. The comparison tests these combinations as a whole. We cannot assign their difference to the wrist alone.

## Test plan

We inspected the six development starts and selected **Gather** for a separate test on the eighteen public T starts against Rush. Run the complete schedule in both colors with Edge as the reference and Gather as the trial. CTU S5, Puck B1692, 1v1 with two goalies, 30 s per shift or until a goal. The T starts are public and were used in 5v5. These are new 1v1 runs. Neither D nor T recordings supplied training rows.

Check contact-based control and control while moving at least 4 m/s per minute of ice. Check whether both players spend less time failing to reach slow pucks. Include long waits, misses, side swaps, shots, targets, placement, goals for and against, retained moves, control on replay and the effect of dropping one start. Keep every shift. If the skater holds onto the puck while standing still or cannot create chances, say so.

With [local setup](../SANDBOX.md), run from the checkout.

```sh
python -m phl_brains match play edge --against rush --format 1v1-g --set test --build B1692 --tapes --out local/duel-base
python -m phl_brains match play examples/gather.brain.json --against rush --format 1v1-g --set test --build B1692 --tapes --out local/duel-trial
python -m phl_brains match audit local/duel-base edge --against rush
python -m phl_brains match audit local/duel-trial examples/gather.brain.json --against rush
python -m progress.pairs local/duel-base local/duel-trial --film local/duel.html --locate
```
