# Shared results · Pickup v1

[Run the experiment](../../BENCHMARK.md) · [Machine-readable scores by game and slice](scores.json) · [Report a result](https://github.com/Dalfan4Puck/PHL-Brains/issues/new?template=experiment.yml)

Each row covers the same starts. Lower gap and lower body error are better. A clean approach requires a gap of 0.65 m or less with no obstacle flags.

| Brain | Dev gap | Clean / 96 | Test gap | Clean / 144 | Test blocked | Test body error |
|---|---:|---:|---:|---:|---:|---:|
| [Rush](../../phl_brains/starters/rush.brain.json) · frozen | 0.460476 m | 77 | 0.484330 m | 116 | 2 | 0.517175 m |
| [Edge](../../phl_brains/starters/edge.brain.json) | 0.468994 m | 75 | 0.503675 m | 114 | 0 | 0.554507 m |
| [Outlet](../../phl_brains/starters/outlet.brain.json) | 0.476298 m | 74 | 0.497273 m | 114 | 2 | 0.509755 m |
| [Race Line](../../examples/train_pickup.py) · learned | 0.488300 m | 69 | 0.534278 m | 106 | 4 | 0.410055 m |

**Open question.** Race Line fits five human skating actions. It follows human body positions better but finishes farther from the puck. Watch [E08-12](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/replays-2026-12-v1/E08-12.brain.html), where Race Line turns a miss into a clean approach. Then watch [E09-34](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/replays-2026-12-v1/E09-34.brain.html), where it loses one. An important part of a good contribution is explaining when it fails.

## More games, same task

| Recent track | Games | Races | Rush gap | Clean | Blocked | Body error |
|---|---:|---:|---:|---:|---:|---:|
| Development · pack 13 | 10 | 480 | 0.503862 m | 367 | 12 | 0.491239 m |
| Test · packs 14–15 | 20 | 960 | 0.506157 m | 735 | 21 | 0.511491 m |

Among those 960 test races, Rush succeeded on 117 of 166 under pressure, 158 of 209 fast pucks and 348 of 459 off-side reaches. These categories can overlap. The test covers approaches to a known future receiver. It does not measure a team's win rate.

### First training experiment

[Training on 120 more games](https://github.com/Dalfan4Puck/PHL-Brains/issues/6) reduced Race Line's body error on the small development set from 0.384927 m to 0.373483 m. Clean pickups went from 69 to 67. On the 480 recent development races the expanded variant reached 324 pucks cleanly against Rush's 367. The issue includes commands and the brain hash for independent reproduction. It is a development experiment, outside the frozen baseline table.

## Verification

Run `python -m examples.scoreboard` to retrain Race Line and check every bundled row and slice against [scores.json](scores.json). For the recent rows, use `python -m phl_brains bench --recent` and add `--split test` after downloading the [matching packs](../../phl_brains/ice/README.md).

For a new result, link a public brain, exact commit, training recipe, input packs and paired reports. A second contributor should reproduce it on the unchanged benchmark. Keep the original reference fixed so every entry remains comparable. Include weaker variants and disputed gains in the [experiment log](https://github.com/Dalfan4Puck/PHL-Brains/issues?q=is%3Aissue+label%3Aexperiment).
