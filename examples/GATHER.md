# Can a skater collect a loose puck and skate away with it?

[Gather](gather.brain.json) and [Glide](glide.brain.json) are small neural entries you can [edit or train on one CPU](retrieval/README.md). Both use the same house player and [Stride](stride.brain.json) as their starting point. The new skating controller participates when the skater has no teammates on the ice besides a possible keeper. It hands control back for carrying and shooting. Stay with the regular benchmark for teams.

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
python -m progress.retrieval local/duel-base local/duel-trial --details
```

## Six practice starts

[**Watch both players from the first recovery**](https://dalfan4puck.github.io/PHL-Brains/compare/gather-1v1.html?start=D01&side=0) · [Gather scorecard](https://dalfan4puck.github.io/PHL-Brains/?run=gather-1v1) · [Check sensitivity](../progress/compare/gather-1v1.md)

Each player faced Rush in twelve 1v1 shifts with goalies. Both colors played each start. Totals are for the featured forward or its team. A goal stops that shift.

| Measure | Edge | [Stride](../progress/STRIDE.md) | [Glide](../progress/compare/glide-1v1.md) | Gather |
|:--|--:|--:|--:|--:|
| Time played | 345.67 s | 345.67 s | 341.33 s | 323.20 s |
| Neither player in clear control | 83.49% | 80.70% | 71.66% | 63.35% |
| Player control on replay | 8.02% | 10.02% | 21.46% | 27.43% |
| Control after physical contact | 17.97 s | 23.32 s | 28.82 s | 54.11 s |
| Of that, at 4+ m/s | 16.78 s | 21.39 s | 13.86 s | 29.30 s |
| Retained handles on replay | 27/35 | 34/44 | 43/60 | 74/105 |
| On target / shots | 4/6 | 4/6 | 3/5 | 4/7 |
| Edge or high / on target | 0/4 | 0/4 | 1/3 | 1/4 |
| Targets against | 0 | 0 | 0 | 2 |
| Goals for – against | 1–0 | 1–0 | 1–0 | 2–0 |

Control on replay is a 30 Hz proximity and movement estimate. Physical control uses 100 Hz data and requires a recent blade contact. [Definitions](../HOCKEY.md). Glide gained time near the puck but gave up moving control. Gather gained both. It controlled the puck at speed for 5.44 seconds per minute of play versus Edge's 2.91.

Dropping any one start and its mirror leaves Gather ahead of Edge by 16.94 to 21.93 percentage points of replay control. There are costs. Gather kept 70.5% of qualifying handles versus Edge's 77.1%, allowed two targets and had the same number of shots on target as Edge. Its extra goal alone is weak evidence.

Watch [D05 in red](https://dalfan4puck.github.io/PHL-Brains/film/gather-1v1.html?shift=9) for a six-move sequence. Then [swap sides](https://dalfan4puck.github.io/PHL-Brains/film/gather-1v1.html?shift=10). Gather had only 1.22 seconds of physical control in blue. On [D04 in blue](https://dalfan4puck.github.io/PHL-Brains/compare/gather-1v1.html?start=D04&side=1), the two runs started together and the first exchange sent the puck down different paths. Watch both all the way through.

To repeat the development run before trying the separate test, replace `--set test` with `--set dev` in both play commands and use fresh output folders.
