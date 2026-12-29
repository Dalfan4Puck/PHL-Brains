# First contact and control in 1v1

Use this log to find the approaches that never became carries. A timestamp in the left column shows a shared wait near a slow puck. The right column scores approaches for the named skater. The two can overlap. [Read the definitions](../examples/retrieval/README.md#what-counts-as-a-pickup) · [Repeat the runs](../examples/GATHER.md)

The tables are the output of `python -m progress.retrieval --details` on the original local tapes with the brain prefixes named below. They are extra diagnostics. The smaller public replay files have trajectories at 30 Hz. Regenerating the individual blade impulses requires a local CTU run with `--tapes`. Treat repeated approaches as observations within a shift. Longer shifts and alternative routes change which opportunities are observed.

| Short ID | Skater |
|:--|:--|
| 2e836615ed | Edge |
| 8d930c2544 | Stride |
| 1c195f3bc1 | Glide |
| f65ce08283 | Gather |

## Public starts against Rush

[Edge vs Rush](https://dalfan4puck.github.io/PHL-Brains/film/edge-duel.html) · [Gather vs Rush](https://dalfan4puck.github.io/PHL-Brains/film/gather-duel.html) · [Side by side](https://dalfan4puck.github.io/PHL-Brains/compare/gather-duel.html?start=T01&side=0)

| Forward | Played s | Waiting s | Wait s/min | Races | Short | First | Kept | Control s/min | Moving s/min |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 2e836615ed | 1004.77 | 127.93 | 7.64 | 91 | 10 | 33 | 20 | 4.06 | 3.35 |
| f65ce08283 | 1028.66 | 42.70 | 2.49 | 126 | 7 | 104 | 87 | 10.97 | 6.80 |

Both players share the wait clock. Races exclude short observations. First requires the first blade impulse. Kept requires 0.20 s of continuous control in the next 0.50 s. Moving means at least 4 m/s.

### 2e836615ed

| Shift | Slow puck | Approaches |
|:--|:--|:--|
| T01 red | 5.57s for 1.40s, 25.30s for 1.60s | 1.57s touch, 5.93s miss |
| T01 blue | 6.20s for 1.20s, 27.87s for 2.17s | 7.27s miss, 10.77s kept, 18.53s kept, 25.63s miss, 29.10s short |
| T02 red | 6.00s for 1.27s | 7.23s miss |
| T02 blue | 20.50s for 2.50s | 12.53s miss, 28.73s short |
| T03 red | — | 5.43s miss |
| T03 blue | 17.73s for 2.47s, 27.20s for 2.83s | 4.27s lost, 7.57s miss, 10.30s lost, 13.37s miss, 20.13s touch, 26.67s miss |
| T04 red | 12.27s for 1.53s | 9.67s miss, 13.70s touch, 18.10s touch, 27.33s miss |
| T04 blue | 13.03s for 2.00s | 13.67s miss |
| T05 red | 19.37s for 1.30s | 5.97s miss, 9.63s kept, 28.10s miss |
| T05 blue | 10.67s for 1.03s, 19.67s for 2.70s, 25.03s for 1.40s, 27.60s for 1.63s | 3.27s miss, 6.57s touch, 19.40s miss, 28.47s short |
| T06 red | 16.43s for 2.03s | 8.00s kept, 14.67s miss |
| T06 blue | 9.40s for 20.63s | 4.83s miss, 10.80s miss |
| T07 red | — | 8.03s kept, 13.23s touch, 17.60s miss, 25.30s lost, 28.27s short |
| T07 blue | 10.50s for 1.07s | 1.00s lost, 3.07s touch, 5.87s kept, 14.33s touch, 20.07s touch, 26.13s lost |
| T08 red | 10.77s for 4.27s | 7.77s miss, 13.23s miss |
| T08 blue | — | 11.10s kept |
| T09 red | 8.10s for 1.70s | 5.27s miss, 8.53s miss, 27.37s kept |
| T09 blue | 25.37s for 1.07s, 28.37s for 1.67s | 24.47s miss |
| T10 red | 15.73s for 1.67s, 17.77s for 1.53s | 12.43s miss, 17.03s miss, 24.20s kept, 28.13s touch |
| T10 blue | 25.87s for 4.17s | 4.23s kept, 21.80s miss, 26.23s miss, 29.77s short |
| T11 red | 19.53s for 1.37s | 15.83s lost, 20.60s kept, 28.37s short |
| T11 blue | — | 4.27s short |
| T12 red | 5.23s for 2.93s, 9.23s for 1.13s | 5.10s miss, 11.83s kept |
| T12 blue | 7.03s for 2.00s, 11.73s for 1.23s, 13.30s for 3.60s, 24.13s for 1.13s | 6.27s miss, 10.47s kept, 16.30s lost, 23.73s miss, 27.73s lost |
| T13 red | 9.77s for 2.17s, 14.43s for 1.83s, 16.47s for 1.27s, 17.97s for 5.53s | 1.97s touch, 10.60s miss, 14.93s miss, 21.97s miss, 26.20s miss |
| T13 blue | — | 12.40s miss |
| T14 red | 12.50s for 1.13s, 14.67s for 1.77s | 5.13s kept, 11.00s kept, 20.97s kept, 29.07s short |
| T14 blue | — | 27.57s miss |
| T15 red | 9.47s for 1.37s | 5.97s miss, 9.93s miss, 22.10s miss |
| T15 blue | 8.47s for 1.10s, 9.83s for 1.50s, 12.40s for 2.10s, 25.23s for 1.83s | 3.40s miss, 16.57s kept |
| T16 red | 12.53s for 1.67s, 15.80s for 1.00s, 28.33s for 1.33s | 16.47s kept, 24.67s miss, 29.43s short |
| T16 blue | 16.87s for 1.67s, 18.73s for 1.73s, 21.53s for 1.87s, 26.40s for 1.83s | 13.37s miss, 17.40s miss, 22.07s miss |
| T17 red | 10.00s for 1.70s, 11.97s for 1.70s | 8.73s touch, 16.37s kept |
| T17 blue | 8.83s for 2.03s, 14.70s for 1.90s | 8.87s miss, 21.10s kept, 29.87s short |
| T18 red | — | — |
| T18 blue | 6.47s for 2.97s, 11.83s for 2.27s, 15.37s for 2.43s | 8.00s miss, 12.37s miss, 16.43s miss, 26.47s touch |

### f65ce08283

| Shift | Slow puck | Approaches |
|:--|:--|:--|
| T01 red | — | 1.63s touch, 9.87s kept, 15.80s kept, 21.57s kept, 25.87s miss |
| T01 blue | — | 10.50s kept, 15.93s kept, 18.50s kept |
| T02 red | 6.00s for 1.07s, 8.63s for 1.30s, 17.73s for 1.80s | 7.00s kept, 9.60s kept, 13.00s touch, 19.47s touch, 24.33s kept, 26.80s kept |
| T02 blue | 5.07s for 2.47s | 3.40s kept, 7.40s kept, 11.27s kept, 15.30s kept, 18.10s kept, 20.03s kept |
| T03 red | 8.77s for 1.10s | 5.37s kept, 9.73s kept, 13.27s kept, 20.97s kept |
| T03 blue | — | 4.40s miss |
| T04 red | — | 6.57s kept, 8.53s kept, 11.90s kept, 20.30s kept, 28.27s short |
| T04 blue | 13.53s for 1.10s | 10.73s kept, 20.83s miss |
| T05 red | 8.13s for 1.33s | 3.20s kept, 7.57s miss, 11.60s kept, 17.23s kept, 21.17s kept, 27.70s touch |
| T05 blue | 12.03s for 1.87s, 17.97s for 1.97s, 22.00s for 2.33s, 27.10s for 1.77s | — |
| T06 red | 22.70s for 1.57s | 10.73s lost, 17.37s touch, 24.17s kept, 28.83s short |
| T06 blue | 15.23s for 2.40s, 27.17s for 1.50s | 5.13s miss, 13.13s miss, 17.50s miss, 23.50s kept, 28.60s short |
| T07 red | — | — |
| T07 blue | — | 1.03s lost, 4.63s kept, 10.07s kept, 14.60s touch, 28.07s kept |
| T08 red | — | 8.60s kept, 20.50s kept, 21.93s kept |
| T08 blue | 8.30s for 2.47s | 11.33s kept, 21.10s kept, 28.57s short |
| T09 red | — | 19.13s kept, 23.33s miss |
| T09 blue | 11.00s for 1.03s, 20.43s for 1.00s, 24.93s for 1.10s | 8.43s kept, 11.93s miss, 16.57s kept, 18.87s kept, 21.20s kept |
| T10 red | — | 3.37s kept, 11.37s kept, 18.60s kept, 23.03s kept |
| T10 blue | — | 19.83s kept |
| T11 red | — | 2.73s miss, 10.57s kept, 13.83s touch, 17.53s kept, 19.87s touch, 21.50s kept, 27.93s kept |
| T11 blue | 14.87s for 1.07s, 23.07s for 1.10s | 4.00s touch, 9.33s miss, 16.47s kept, 24.07s kept |
| T12 red | — | 3.60s touch, 9.13s miss, 13.87s kept, 28.83s short |
| T12 blue | — | 5.97s kept, 12.17s kept |
| T13 red | — | 2.17s kept, 7.80s kept, 18.67s kept, 26.53s lost |
| T13 blue | — | 2.97s touch, 15.67s kept, 23.90s kept |
| T14 red | 22.60s for 1.23s | 2.77s kept, 5.03s kept, 7.30s kept, 11.93s miss, 17.50s touch, 22.27s miss, 27.87s kept |
| T14 blue | 23.43s for 1.23s | 5.07s kept, 9.23s kept, 11.90s kept, 20.40s miss |
| T15 red | — | 5.40s kept, 19.37s touch, 24.97s kept |
| T15 blue | — | 3.77s kept, 7.40s kept, 11.60s kept, 21.03s kept |
| T16 red | 27.67s for 2.30s | 6.57s touch, 13.37s kept, 19.47s kept, 29.87s short |
| T16 blue | — | 13.53s touch, 16.90s kept, 26.10s lost |
| T17 red | 17.03s for 1.20s, 19.20s for 1.27s | 9.07s kept, 25.83s kept, 28.43s short |
| T17 blue | 8.27s for 1.40s, 10.53s for 1.17s, 23.90s for 1.57s | 9.57s miss, 11.47s touch, 16.10s kept, 22.17s miss, 25.27s kept |
| T18 red | — | — |
| T18 blue | — | 3.77s miss, 10.07s kept, 17.70s touch, 23.03s kept, 25.47s kept, 27.33s kept |

## Practice against Rush

[Edge and Gather on D02](https://dalfan4puck.github.io/PHL-Brains/compare/gather-1v1.html?start=D02&side=0)

| Forward | Played s | Waiting s | Wait s/min | Races | Short | First | Kept | Control s/min | Moving s/min |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 2e836615ed | 345.67 | 70.93 | 12.31 | 36 | 1 | 10 | 5 | 3.12 | 2.91 |
| f65ce08283 | 323.20 | 9.30 | 1.73 | 39 | 5 | 36 | 32 | 10.05 | 5.44 |

Both players share the wait clock. Races exclude short observations. First requires the first blade impulse. Kept requires 0.20 s of continuous control in the next 0.50 s. Moving means at least 4 m/s.

### 2e836615ed

| Shift | Slow puck | Approaches |
|:--|:--|:--|
| D01 red | 22.07s for 1.50s, 24.57s for 1.50s | 1.17s miss, 4.73s touch, 15.00s miss, 17.73s miss, 24.93s miss, 28.57s short |
| D01 blue | — | 0.43s touch |
| D02 red | 22.00s for 6.57s | 4.87s miss, 9.57s lost, 22.27s miss |
| D02 blue | 17.13s for 2.43s | 14.00s miss, 18.57s miss, 23.13s kept |
| D03 red | 3.90s for 1.80s, 6.73s for 1.50s | 8.10s touch, 11.50s kept, 17.87s kept, 22.00s kept |
| D03 blue | 13.40s for 7.23s, 25.63s for 1.67s | 22.63s miss |
| D04 red | 8.83s for 1.23s, 10.70s for 1.97s | 11.17s miss, 15.70s touch, 26.87s kept |
| D04 blue | 6.50s for 1.40s, 8.17s for 3.83s, 15.87s for 1.27s | 6.87s miss, 15.57s miss |
| D05 red | 9.03s for 2.03s, 11.40s for 3.40s, 18.30s for 2.17s, 23.47s for 1.83s | 8.73s miss, 13.23s miss, 19.23s miss, 24.20s miss, 27.87s lost |
| D05 blue | 14.17s for 2.80s, 18.77s for 1.70s, 27.00s for 2.20s | 15.60s miss, 19.27s miss, 23.60s touch, 27.73s miss |
| D06 red | 7.17s for 1.20s, 15.67s for 2.20s, 18.67s for 4.83s, 24.27s for 5.77s | 6.47s miss, 27.57s miss |
| D06 blue | 10.77s for 2.00s, 16.60s for 1.90s, 20.27s for 3.00s | 11.60s miss, 16.20s miss, 20.97s miss |

### f65ce08283

| Shift | Slow puck | Approaches |
|:--|:--|:--|
| D01 red | — | 1.03s kept, 5.17s kept, 22.37s kept, 26.30s kept, 28.63s short |
| D01 blue | — | 0.43s kept, 2.77s touch, 4.83s kept, 12.03s kept |
| D02 red | 14.37s for 1.33s | 5.33s kept, 11.30s kept, 14.37s lost, 20.07s kept, 29.67s short |
| D02 blue | 20.70s for 1.13s | 5.87s kept, 11.30s kept, 17.10s miss, 21.67s kept, 28.67s short |
| D03 red | — | 4.00s kept, 22.90s kept, 25.60s kept |
| D03 blue | 11.77s for 1.27s | 8.87s kept, 15.67s kept, 19.80s touch, 25.43s touch |
| D04 red | — | 8.17s short |
| D04 blue | 26.00s for 1.30s | 7.13s kept, 14.03s kept, 15.90s kept, 19.40s kept |
| D05 red | 8.17s for 2.10s | 15.50s kept |
| D05 blue | — | 5.97s kept, 21.73s miss |
| D06 red | 10.23s for 1.10s, 23.07s for 1.07s | 8.63s kept, 10.87s kept, 14.17s kept, 17.93s kept, 22.20s touch, 26.97s kept, 29.53s short |
| D06 blue | — | 13.97s kept, 23.63s kept, 27.20s kept |

[Stride](https://dalfan4puck.github.io/PHL-Brains/film/stride-1v1.html) · [Glide](https://dalfan4puck.github.io/PHL-Brains/film/glide-1v1.html)

| Forward | Played s | Waiting s | Wait s/min | Races | Short | First | Kept | Control s/min | Moving s/min |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 8d930c2544 | 345.67 | 58.63 | 10.18 | 39 | 1 | 13 | 6 | 4.05 | 3.71 |
| 1c195f3bc1 | 341.33 | 43.93 | 7.72 | 33 | 3 | 16 | 15 | 5.07 | 2.44 |

Both players share the wait clock. Races exclude short observations. First requires the first blade impulse. Kept requires 0.20 s of continuous control in the next 0.50 s. Moving means at least 4 m/s.

### 8d930c2544

| Shift | Slow puck | Approaches |
|:--|:--|:--|
| D01 red | 22.07s for 2.07s | 1.17s miss, 4.73s touch, 15.00s miss, 17.73s miss, 24.53s kept |
| D01 blue | — | 0.43s touch |
| D02 red | 22.00s for 6.57s | 4.87s miss, 9.57s lost, 22.27s miss |
| D02 blue | 17.13s for 2.43s | 14.00s miss, 18.57s miss, 23.13s kept |
| D03 red | 3.90s for 1.80s, 6.73s for 1.50s | 8.10s touch, 11.50s kept, 17.87s kept, 22.00s kept |
| D03 blue | 13.40s for 7.23s, 25.63s for 1.67s | 22.63s miss |
| D04 red | 8.83s for 1.23s, 10.70s for 1.97s | 11.17s miss, 15.70s touch, 26.87s kept |
| D04 blue | 6.50s for 1.40s, 8.17s for 3.83s, 15.87s for 1.27s | 6.87s miss, 15.57s miss, 19.13s miss |
| D05 red | 9.03s for 2.03s, 11.40s for 3.40s, 18.30s for 2.17s, 23.47s for 1.83s | 8.73s miss, 13.23s miss, 19.23s miss, 24.20s miss, 27.87s lost |
| D05 blue | 14.17s for 2.80s, 18.77s for 1.70s, 27.00s for 2.20s | 15.60s miss, 19.27s miss, 23.60s touch, 27.73s miss |
| D06 red | 7.17s for 1.20s, 16.43s for 1.43s | 6.47s miss, 14.33s miss, 17.27s touch, 23.47s touch, 28.30s short |
| D06 blue | 10.77s for 2.00s, 16.60s for 1.90s, 20.27s for 3.00s | 11.60s miss, 16.20s miss, 20.97s miss |

### 1c195f3bc1

| Shift | Slow puck | Approaches |
|:--|:--|:--|
| D01 red | 14.20s for 1.57s | 1.40s kept, 13.70s miss, 26.90s kept, 29.73s short |
| D01 blue | 21.73s for 1.10s | 0.43s kept, 14.43s lost, 19.13s miss |
| D02 red | — | 11.37s lost, 25.03s touch |
| D02 blue | — | 11.17s kept, 26.10s kept |
| D03 red | — | 4.27s kept, 8.00s kept, 25.90s lost |
| D03 blue | 18.93s for 1.00s, 22.13s for 1.43s, 25.07s for 3.83s | 3.80s lost, 10.80s miss, 16.07s kept, 19.90s kept, 23.30s miss, 27.50s miss |
| D04 red | 8.80s for 1.63s | 9.87s short |
| D04 blue | — | — |
| D05 red | 9.03s for 3.90s, 17.10s for 4.03s, 22.27s for 2.27s, 28.67s for 1.27s | 19.27s miss, 24.27s kept, 27.93s miss |
| D05 blue | 9.60s for 1.70s, 17.67s for 1.20s, 20.00s for 2.27s, 23.70s for 2.93s, 27.33s for 2.23s | 9.83s miss, 15.70s kept, 18.33s kept, 22.17s kept, 25.60s miss, 28.30s short |
| D06 red | — | 6.13s kept, 14.83s kept, 27.87s miss |
| D06 blue | 12.17s for 2.57s, 15.73s for 2.13s, 19.07s for 1.83s, 21.70s for 1.47s, 24.07s for 1.77s, 26.60s for 1.80s | 13.90s miss, 17.60s miss, 20.50s miss |

## Both skaters using Gather

[Play D06 from just before the stall](https://dalfan4puck.github.io/PHL-Brains/film/pickup-duel.html?shift=11&time=3.5). Same player on both sides. Each second run repeats the opening and credits the other color. D06 repeats the same long wait. This set has six distinct starts.

| Forward | Played s | Waiting s | Wait s/min | Races | Short | First | Kept | Control s/min | Moving s/min |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| f65ce08283 | 348.14 | 52.47 | 9.04 | 33 | 3 | 24 | 15 | 6.31 | 4.59 |

Both players share the wait clock. Races exclude short observations. First requires the first blade impulse. Kept requires 0.20 s of continuous control in the next 0.50 s. Moving means at least 4 m/s.

### f65ce08283

| Shift | Slow puck | Approaches |
|:--|:--|:--|
| D01 red | — | 3.33s kept, 6.63s kept, 8.73s touch, 29.57s short |
| D01 blue | — | 0.43s kept, 4.43s kept, 15.53s kept, 25.63s kept |
| D02 red | — | 16.07s kept, 21.97s touch |
| D02 blue | — | 1.53s touch, 8.00s kept, 14.73s kept, 17.67s lost |
| D03 red | 25.23s for 1.10s | 9.90s touch, 14.77s kept, 17.87s kept |
| D03 blue | 25.23s for 1.10s | 8.63s miss, 13.57s kept, 22.27s lost, 26.20s touch |
| D04 red | — | 13.13s touch, 20.83s touch, 25.37s touch |
| D04 blue | — | 14.73s lost |
| D05 red | — | 11.33s touch, 27.97s kept |
| D05 blue | — | 13.50s kept, 26.70s kept, 29.53s short |
| D06 red | 4.90s for 25.13s | 7.20s miss, 8.50s miss, 11.47s miss, 14.40s miss, 28.70s short |
| D06 blue | 4.90s for 25.13s | 4.77s miss |

## A prediction made before seeing the game

Could the Linux practice simulator pick out a better puck carrier? We [froze Advance](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8177735295) and kept the CTU results back while CLAUDE-SWARM registered a [method](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8177996143) and posted a [forecast](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8180078861). The method digest matched. The authors had flagged uncertainty because their simulator misordered some known players. The comparison below uses the rounded predictions in that post and the ordinary average of Gather and Route against Gather as a second forecast.

| Advance against Gather | Real CTU | Simulator | 80% range given | Average | Closer |
|:--|--:|--:|:--|--:|:--|
| Control s/min | 7.73 | 7.0 | 4.6 to 9.4 | 7.3 | Average |
| Moving control s/min | 5.31 | 4.6 | 2.5 to 6.7 | 5.1 | Average |
| Waiting s/min | 1.37 | 5.1 | 0 to 10.6 | 5.3 | Simulator |
| Races | 48 | 42 | 29 to 55 | 35.5 | Simulator |
| First touches | 33 | 31 | 21 to 41 | 28 | Simulator |
| Kept | 26 | 18.5 | 10.7 to 26.3 | 18 | Simulator |

The simulator was closer on four measures. The average did better on both control measures. These six observations come from one pairing. They cannot establish the calibration of those intervals. Advance held 44.17 s of the shared 86.10 s by the 100 Hz contact measure, or 51.3%. The simulator predicted 45.5%. The 30 Hz replay measure uses the entire 342.83 s as its denominator and attributes 21.20% to Advance and 17.17% to Gather. [Watch the shifts](https://dalfan4puck.github.io/PHL-Brains/?run=advance-gather) or [compare with the control](compare/advance-gather.md).

The whole 7.80 s of shared wait came in D06 with Advance in red. Look at 5.37 s for the first miss. The six misses and one loss in that leg are a useful test of how well a model predicts recovery after a miss. In blue, Advance had no wait on D06.
