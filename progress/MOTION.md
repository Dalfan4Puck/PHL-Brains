# Watch the hands

[**Play the PHL and bot recordings together**](https://dalfan4puck.github.io/PHL-Brains/motion/). The ice view shows the route and shot. The hands view keeps the body facing up. The orange dot is the puck. Look for a catch after a transfer, then check whether the play went anywhere.

[Watch the 36 shifts from the same starts](https://dalfan4puck.github.io/PHL-Brains/compare/film.html). Film uses Cradle's skater, Tempo's carry and a neural shot selector. [Watch a full exchange and catch](https://dalfan4puck.github.io/PHL-Brains/motion/?run=filmT&clip=across&view=hands), then switch to Typical carry. In fast open ice the puck and blade cross at least once in 34 of 115 seconds for Film, compared with 6 of 151 for Cradle. Median blade travel for Film is close to the PHL sample. It still changes lateral direction just once per second at the median and gains about half as much ground as the humans. [Check possession, handling and shooting together](../examples/release/MOVING.md).

Watch [Tempo in a straight wrist drill](https://dalfan4puck.github.io/PHL-Brains/motion/?run=tempoDrill&clip=across&view=hands) and [the same brain against Gather](https://dalfan4puck.github.io/PHL-Brains/motion/?run=tempo22&clip=across&view=hands). Hollow turquoise marks the blade more than 18 cm above the ice. [Reproduce the training and compare all 128 trials](../examples/hands/README.md).

Try [a full return in traffic-free ice](https://dalfan4puck.github.io/PHL-Brains/motion/?run=route&clip=across&view=hands), [a typical carry](https://dalfan4puck.github.io/PHL-Brains/motion/?run=route&clip=usual&view=hands) and [a missed opportunity](https://dalfan4puck.github.io/PHL-Brains/motion/?run=route&clip=wide&view=ice). Switch to ¼× or use the arrow keys with focus outside the controls.

## What happens often?

One full second under clear control, averaging 6–8.2 m/s with at least 3 m on average to the nearest rival skater. Blade travel is total body-relative distance. Forward gain is the change along the attacking axis. Distance columns show medians.

| Sample | Seconds | Games or starts contributing | Blade travel | Forward gain | Across | Across and back |
|:--|--:|--:|--:|--:|--:|--:|
| PHL 5v5 training games | 5,949 | 62 | 2.96 m | +5.72 m | 1,261 | 179 |
| Edge vs Rush, public 1v1 | 41 | 12 | 1.17 m | +0.68 m | 6 | 1 |
| Gather vs Rush, public 1v1 | 55 | 14 | 1.39 m | −1.41 m | 11 | 0 |
| Gather vs Gather, public 1v1 | 38 | 13 | 1.22 m | +0.61 m | 5 | 2 |
| Route vs Gather, development 1v1 | 21 | 5 | 1.89 m | +1.54 m | 4 | 1 |
| Tempo vs Gather, development 1v1 | 20 | 4 | 3.80 m | +1.48 m | 5 | 0 |
| [Tempo vs Gather, public 1v1](https://dalfan4puck.github.io/PHL-Brains/motion/?run=tempoT&clip=across&view=hands) | 32 | 13 | 3.75 m | +5.00 m | 9 | 2 |
| [Advance vs Gather, development 1v1](https://dalfan4puck.github.io/PHL-Brains/motion/?run=advance&clip=usual&view=hands) | 4 | 2 | 2.25 m | +5.72 m | 0 | 0 |
| [Cradle vs Gather, development 1v1](https://dalfan4puck.github.io/PHL-Brains/motion/?run=cradle&clip=usual&view=hands) | 41 | 6 | 0.35 m | +6.22 m | 3 | 0 |
| [Cradle vs Gather, public 1v1](https://dalfan4puck.github.io/PHL-Brains/motion/?run=cradleT&clip=usual&view=hands) | 151 | 17 | 0.34 m | +5.44 m | 6 | 0 |
| [Film vs Gather, public 1v1](https://dalfan4puck.github.io/PHL-Brains/motion/?run=filmT&clip=usual&view=hands) | 115 | 17 | 2.95 m | +2.96 m | 34 | 5 |
| [Film vs Gather, development 1v1](https://dalfan4puck.github.io/PHL-Brains/motion/?run=film&clip=across&view=hands) | 19 | 3 | 2.73 m | +0.05 m | 5 | 1 |
| [Mixed vs Gather, development 1v1](https://dalfan4puck.github.io/PHL-Brains/motion/?run=mixed&clip=wide&view=ice) | 17 | 4 | 2.80 m | +0.21 m | 3 | 0 |
| [Patient vs Gather, development 1v1](https://dalfan4puck.github.io/PHL-Brains/motion/?run=patient&clip=usual&view=hands) | 10 | 3 | 1.91 m | +6.37 m | 2 | 0 |

[Tempo on 18 public starts](compare/tempo-test.md) retained 212 of 317 handling moves. Its retained moves per minute rose from 7.89 to 12.17 over the baseline. The fraction kept changed little, from 67.30% to 66.88%. Tempo took eight shots to its opponent’s 18. All three of Tempo’s on-target shots were high or near an edge. Goals finished 1–1. The 30 Hz viewer estimates two on target. The result uses the 100 Hz contact recording. A good second of fast skating does not represent an entire shift.

All bot games here had keepers. The full 5v5 recordings include forwards and defenders. Isolated duels have different options. A style comparison is descriptive. Check [the paired hockey results](README.md) for actual possession, loose time, kept handles, goals, passes and shot placement. Faster hands can lose the puck. Forced sweeps can slow an attack. A good play sometimes calls for quiet hands.

## How to check your player

From a checkout with the [CTU dependencies and your own installations](../SANDBOX.md), play a development match. You can skip the first command with an existing two-entry run saved with `--tapes`.

```sh
python -m phl_brains match play examples/route.brain.json --against examples/gather.brain.json --format 1v1-g --set dev --build B1692 --tapes --out local/study
python -m progress.form --match local/study --watch local/hands.html --out local/hands.json
```

Open `local/hands.html` in a browser. The report embeds the PHL comparison. It works offline. Keep your local files private. Use a fresh path for each output. Reading completed tapes requires NumPy. The script verifies recorded contacts and replay metrics before drawing. Use the full [match audit](../SANDBOX.md) to check commands.

To regenerate the human reference from [the anonymous training archive](../phl_brains/ice/README.md), run

```sh
python -m phl_brains data --pack 6 7 8 9 10 11 12
python -m progress.form --league local/replays --out local/league-hands.json
```

G113 to G120 in pack 12 are closed for new work now, so please do not run this to choose anything.

### Measurement notes

- Use only B1692 training games, full strength and uninterrupted lineups. The match uses entry A from both colors. When the two brains are identical, use both forwards of the first leg. The second leg is a repeat.
- Use the [30 Hz control detector](../phl_brains/ctu/tracking.py) on millimetre-rounded positions. Split each carry into consecutive disjoint 30-sample windows. A remainder, including a carry shorter than one second, is ineligible. This can hide brief losses. Review the total control time too.
- Project each puck and blade position onto that skater’s instantaneous right and forward axes. Span is the 90th percentile minus the 10th. Across requires **both** objects more than 25 cm off centre on the same side, then both beyond the opposite threshold. A return does it twice in a window. This is a visual description. A backhand contact requires physical evidence of which face touched the puck.
- The typical clip minimizes squared deviations from the speed, blade span, puck span, travel and turn medians, divided before squaring by 1, 0.6, 0.5, 1.4 and 2 respectively. A highlighted transfer prioritizes a return, then width up to a metre. The quiet example has the least travel.
- Releases use the same 30 Hz estimate for both players, with at least 24 preceding frames. For a target, prefer a high or outer-third projection. Pick the release nearest 12 m in that class. The 100 Hz physics counters remain authoritative for bot shooting. The clips start at the same offset relative to the action. Game IDs, uninterrupted part numbers and times in the viewer refer to the anonymized packs. Bot times are offsets into the recorded positions after the initial state.
- No mouse input, hand pose or intent is reconstructed. The graphics follow sampled positions. The line from the skater locates the blade centre. Dots are enlarged. Shot height is shown separately. Choosing a clip does not affect the full table.
