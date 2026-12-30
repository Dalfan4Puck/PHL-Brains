# Compare a bot shift with human hockey

[Watch a puck race](https://dalfan4puck.github.io/PHL-Brains/study/s5-dev-D01.html) · [Watch a carry](https://dalfan4puck.github.io/PHL-Brains/study/s5-dev-D03.html) · [Compare an attack](https://dalfan4puck.github.io/PHL-Brains/study/s5-dev-D06.html?side=1) · [Pick a test start](https://dalfan4puck.github.io/PHL-Brains/study/s5-test-T01.html) · [Download the numbers](windows.csv)

A 5v5 trial starts with a useful hockey situation. A full game includes a lot of time away from the puck. We report both **similar starts** and **whole games** to make that difference visible. A higher number than the human range can reflect the opening, the opposition or the way we measure. A bot playing against bots has yet to prove itself against people.

## Watch two plays

Use **Compare with a human** on the [scoreboard](https://dalfan4puck.github.io/PHL-Brains/). Choose any start and either color for the candidate. The two rinks share a clock. On a short recording one side may freeze almost immediately. Its label changes when it reaches the last recorded frame. The other rink plays on.

Use the events menus or step with the arrow keys. Watch when the skater turns the blade, where the next passing option is and how the defenders move. Ask what the next touch accomplished. For instance, [the human attack matched to D06](https://dalfan4puck.github.io/PHL-Brains/study/s5-dev-D06.html?side=1) lasts just 25 measured frames. Check the release at quarter speed. The puck travels toward an edge quickly. The bot start has a different shooting lane and support.

The recordings include positions and a few events inferred from motion. We do not know the intended receiver, input sequence, exact contact impulse or official goal call from those observations. Direct shot attribution is a separate 100 Hz check on the bot scoreboard.

## How we selected the human sample

1. Use G059–G120, the 62 full-length **B1692 training games** in [packs 6–12](../phl_brains/ice/README.md). Every test label below describes a **bot opening**. The 30 held-out PHL games stay outside this calculation.
2. Split at lineup, period or recording changes. Check every third recorded frame after 33 frames of history. Keep a frame with all ten players upright throughout the history, a puck below 0.65 m, less than 44.9 m from center along the long axis and slower than 21 m/s horizontally. Require a following sample for measurement. No later event or final score enters the distance.
3. Identify the nearest skater blade and express depth and attacking speeds relative to that team's direction. First match the broad state. A close puck is within 0.88 m of the blade and under 0.50 m high, with less than 8 m/s horizontal speed difference. A distant puck is at least 1.90 m away. The rest form a third group. These are opening descriptors. The possession tracker separately requires several uncontested samples.
4. Among candidates in that group, choose the smallest sum of squared differences across eleven scaled features. They cover distance across the rink, attacking depth, clearance to the boards, blade gap, opponent body and stick distance, skater pace and forward progress, puck pace and forward progress, and height. [The exact scales, clipping and rounding](windows.py) are public. Ties use recording order. Only current geometry and movement enter this calculation.
5. Within each game take one example per opening, in ID order. Keep choices at least 900 ticks apart in the same interval within a schedule. Restart selection for the other schedule. The two schedules can share footage. Never treat their combined window count as independent games.
6. Measure the next 30 seconds or stop at the end of that continuous interval. We keep short sequences, including those ending near a net. [Both sides use the same 30 Hz tracker](../HOCKEY.md). A human shift can end for a different reason than a bot shift.
7. Pool the measurements for both teams within each game and schedule. Then calculate the median and middle half across source games. Each game gets one vote for a given measure. Games without a denominator are omitted for that proportion. The viewer shows the **closest opening** for illustration, selected without checking its outcome. The shaded range uses every game with an opportunity.

| Human comparison | Development starts | Public test starts |
|:--|--:|--:|
| Games | 62 | 62 |
| Situations per game | 6 | 18 |
| Windows | 372 | 1,116 |
| Ended before 30 s | 80 | 280 |
| Average measured duration | 26.5 s | 25.7 s |
| Median time with neither team in control | 70.5% | 71.5% |
| Median loose time outside completed plays | 67.7% | 68.4% |
| Median team control | 14.7% | 14.3% |
| Median kept handles per team-minute | 8.48 | 8.47 |
| Median handle retention | 65.2% | 65.4% |
| Median clear completions per team-minute | 0.57 | 0.60 |
| Median on-frame share | 37.5% | 32.6% |
| Median edge or high share of on-frame shots | 50.0% | 50.0% |

In development, 58 games supplied at least one measured on-frame path for the placement row. All 62 contributed to that row for the larger schedule. This sample controls some differences in starting conditions. It cannot match every defender, skill level, goalie posture or tactical choice. The **full games** option shows the original [whole-game comparison](README.md#human-hockey-reference).

## Rebuild from the same data

Use a checkout with NumPy installed. The analysis needs no game, GPU, trained model or credentials.

```sh
python -m phl_brains data --pack 6 7 8 9 10 11 12
python -m progress.windows
```

G113 to G120 in pack 12 are closed for new work now, so please do not run this to choose anything.

The second command verifies the numbers and all saved coordinates. For a separate output folder use `python -m progress.windows --out local/other-windows`. Rebuild the static viewer with `python -m progress.build`.

[windows.csv](windows.csv) has one row per source game and starting ID. `interval` is a zero-based index among that game's uninterrupted full-strength intervals. `frame` is the zero-based opening inside it. `distance2` is squared distance in quantized feature units. The counts pool **both teams**. Divide `frames`, `loose` and `unresolved` by 60 to recover seconds of rink time. Compute team possession as `possession / frames`. A row with no shot has no placement opportunity.

[human-film.json.gz](human-film.json.gz) holds one numerical example per ID. A frame has the puck x, y, z and then body x, z and blade x, z for each of ten players, all in centimetres. Frame zero is the opening. Event frame zero is the first measured sample after the opening. The viewer offsets the two by one tick.
