# What happens when a skater can anticipate a second touch?

**On nine paired 1v1 carries and rushes the new wrist increased moving control from 26.38 to 36.86 seconds. It got six shots, two on target. The goalie saved both.** On separate loose pucks it also helped steer one into danger at the wrong net. This is an experiment on training starts. It hasn't established a better win rate.

## Play the same skater

This version adds `--variant recovery`. The earlier `full`, `carry` and `pupil` variants are unchanged. Start at the [response-2 tag](https://github.com/Dalfan4Puck/PHL-Brains/tree/response-2) with the [Windows setup](../../SANDBOX.md). If you already have Response 1, just add `grip2.npz` from [the release](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/response-2). Otherwise download all five files together.

```powershell
gh release download response-2 -R Dalfan4Puck/PHL-Brains -p "*.npz" -D local/response
python -m unittest discover -s tests -p test_response.py -q
python -m research.response --variant recovery --start 1v1-G102-13974 --seed 907 --out local/hands
python -m research.response --variant recovery --start 1v1-G079-9583 --seed 905 --out local/blue
```

Look for a backhand at 3.09 s, forehand at 3.84 and backhand at 4.38 in `hands`. In the first exchange the puck moves 2.04 m laterally relative to the skater. In `blue`, the shot at 9.77 s reaches 23.85 m/s and the goalie saves it. Both are selected examples.

```powershell
python -m research.response --rushes --variant full --out local/response1
python -m research.response --rushes --variant recovery --out local/response2
python -m research.response.compare local/response1 local/response2
python -m research.response --loose --variant recovery --out local/races
python -m research.response.pickups local/races
```

## What changed

[Recovery](recovery.py) corrects the reach using the observed blade pose. At close range it proposes 192 paths, including ways to bring the blade around a sliding puck and try the other face. [Four neural predictors](rotating.py) estimate the result of each option over 0.2 seconds from the observed puck, current blade, turn, velocity, feet and wrist controls. Selection considers future reach, contact, pressure, disagreement between predictions, the human carry target and changes of speed. It executes the first command and reassesses. Shot selection and skating are the same as in [Response 1](README.md). It is a hybrid controller with explicit rankings.

We used 48,320 trials of six decisions from 1,510 practice states in CTU, isolating the skater and puck. The wrist fit used 44,288. On 4,032 from other training games the mean absolute error at the end was about 0.12 m in each horizontal direction. The fit excluded these nine rush and carry opening IDs. Some games overlap. These are development results, without a blind test or a preregistered margin.

| Nine starts with the same seats and seeds | Response 1 | Recovery |
|---|---:|---:|
| First hit with control by 0.8 s | 8 | 8 |
| Control | 32.66 s | 43.51 s |
| Moving control | 26.38 s | 36.86 s |
| Longest run after contact | 1.63 s | 2.81 s |
| Runs lasting at least 1 s | 6 | 16 |
| Broad sweeps with two controlled contacts | 5 | 14 |
| Control inside 15 m of goal | 1.24 s | 4.02 s |
| Yaw jumps over 20° | 5 | 26 |
| Board or net contact | 0.00 s | 1.14 s |
| Contact below 1.5 m/s | 0.00 s | 0.05 s |
| Opponent control | 12.44 s | 0.04 s |
| Shots / on target / goals for / goals against | 1 / 0 / 0 / 0 | 6 / 2 / 0 / 0 |

Seven of nine gained moving control. G071-23645 gained 4.37 s. G083-4128 lost 2.01 s. These offensive starts favor the carrier. The comparison does not establish defensive skill. Larger command changes need visual review. In the initial release I mistakenly called all board contact stuck time. Most occurred while moving faster than 3 m/s. Sweeps are defined [here](README.md) and can include turns. Dalfan4Puck with Codex replayed the skater on its own observations and matched all eight actions on 4,320 decisions. We also repeated 1v1-G102-13974 from scratch and matched every native tick.

## Can it win a race to a loose puck?

The separate `--loose` set uses all 15 loose 1v1 training openings at the focal seat, up to seven seconds each, seeds 950–964. In the first two seconds the [CTU custody rule](../../phl_brains/ctu/score.py) credited this skater first in nine, the opponent first in one and neither in five. Eight of the nine had an uninterrupted first run of at least 0.50 s. The table printed by `pickups` shows the start ID, first owner, first tick, first run length and total moving ticks. One tick is 0.01 s.

Total moving control was 23.25 s. The skater took two shots with one on target and the team lost 0–1. In 1v1-G099-300, control began at 0.34 s. The puck moved toward the skater's own goal and crossed the line. Getting there first did not make the play safe. The next question is whether the skater can turn away with the puck without losing the race.
