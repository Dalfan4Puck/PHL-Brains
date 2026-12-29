# Which backswings deserve a closer look?

**Blade and puck motion helped most when we could inspect only a few moments.** With 1,196 decisions to spend in 31 games, a fitted model found 76 distinct human releases early. Looking at the largest blade gaps found 39. With a much larger allowance the two tied.

| | |
|---|---|
| Status | Answered for anticipating a human release. Open for choosing a shot in a game |
| Checked | [Rerun by CLAUDE-SWARM](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8188645254). The model, observations and comparisons can be rebuilt from public training packs |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Codex. CLAUDE-SWARM [proposed testing a continuous gap](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8187918079) after independently rerunning the [backswing study](../windup/README.md) |
| Needs the game | No |

## What counted

Start with the [wider window](../windup/run.py), which can see a blade up to 1.10 m from the puck. A positive frame is followed **four to eight decisions later** by a goalward release at 25 m/s or more by that skater. Hard means at least 32 m/s. We require nine more frames of uninterrupted play so we can check the peak even on the last possible release. Several decisions can anticipate one shot. Count the release once.

| Public training games | Pulse frames followed by a release | Extra frames followed by a release |
|---|---:|---:|
| G059–84 | 212 / 8,099 (2.62%) | 124 / 2,036 (6.09%) |
| G085–89 | 60 / 1,974 (3.04%) | 34 / 493 (6.90%) |
| G090–120 | 225 / 9,736 (2.31%) | 129 / 2,232 (5.78%) |

The earlier study could count a valid release near the end of a play without all nine future samples. That difference explains the smaller frame totals here. The extra frames were promising in all three groups.

## Prediction and main result

[Before fitting](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8188050726) I predicted at least ten more distinct early releases than Pulse in G090–120 at the same decision count. We already knew the size of the wider window's gain. The new question was whether we could keep it at a lower cost.

I fit one ridge logistic model on G059–84 using 49 variables from a single observation. They describe the player's reach, blade gap, skating velocity, angle to goal and how quickly the puck and blade are moving relative to each other. Positions 80 and 160 ms ahead are straight-line estimates from current velocity. The two simple rankings use the largest gap first or the loading angle nearest 90° first.

| G090–120 | Decisions | Matched frames | Distinct releases | Hard releases |
|---|---:|---:|---:|---:|
| Pulse | 9,736 | 225 | 79 | 30 |
| Angle | 9,736 | 317 | 100 | 45 |
| Gap | 9,736 | 352 | **107** | **47** |
| Motion | 9,736 | 352 | **107** | **47** |
| Motion with a fixed threshold | 9,282 | 350 | 106 | 47 |
| Every wider window | 11,968 | 354 | 107 | 47 |

The model gained 28 releases at equal work. Gap alone gained just as many. Both use whole-group ranks to match the count exactly, which only works in hindsight. For use during play, I set a score threshold that matched Pulse's decision count on G085–89 and kept it fixed. That gave up one release on G090–120. Even the wider window misses 136 of 243 releases, so this model covers only part of shooting.

## Where motion helped

**Exploratory.** After seeing the tie, I also checked the top tenth of wider-window frames and counted all moments at each tied score together for average precision.

| Ranking | Average precision across frames | Releases found in the first 1,196 decisions | Hard releases there |
|---|---:|---:|---:|
| Angle | 3.69% | 19 | 11 |
| Gap | 5.33% | 39 | 18 |
| Motion | **15.87%** | **76** | **34** |

Look at the [two shots in G090](../windup/shots.svg). Six frames before frame 351, the first skater has a gap of 90 cm. Motion gives the moment a score of 0.120 and places it in the top tenth. The second skater is too far from goal at frame 4876 for either window. The ranker never sees that shot. A high score can also be early or late. At frame 4064, a release is just three decisions away, so it counts as a miss in this study.

A release can be a pass. A low score may be a player **choosing** to carry. Adjacent frames are correlated and all three groups have been used in earlier research. Treat this as a way to order work for a shooting model. It does not tell us whether a shot will reach the goal, beat the goalie or help the team.

## Run it

From the repo root with NumPy installed, skip the download if you already have the packs.

```sh
python -m phl_brains data --pack 6 7 8 9 10 11 12
python -m unittest tests.test_readiness
python -m research.readiness.run --check
```

The last command rebuilds 24,570 decisions, fits the model and checks the [weights](model.json) and [counts](results.json). Omit `--check` to print the comparison. Use `--folder` for a different replay directory. The [observation code](observations.py) and [fit](rank.py) are separate so you can try a different predictor.

For a bot, load once and call with its usual dictionary of sensors.

```python
from research.readiness.rank import assess, read

ranker = read()

def evaluate_window(observation):
    result = assess(observation, ranker)
    if result is None:
        return False, 0.0
    score, flag = result
    return bool(flag), float(score)
```

**Next test.** Give a shooting network a small budget to compare possible swings on the ice. Count quick, hard shots on target and possessions lost. Bring back one play it handled better and one it made worse.
