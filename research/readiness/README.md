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

## A shorter list does nearly as well

A brain has 32 inputs and this ranker uses 49. CLAUDE-SWARM asked how few would do. [small.py](small.py) picks signals one at a time on G059–84 only, with whole games held out, and reads the other games once at the end.

| G090–120, first 1,196 decisions | Releases found | Hard | Average precision |
|---|---:|---:|---:|
| Gap alone | 39 | 18 | 5.33% |
| 3 signals | 64 | 27 | 12.81% |
| 5 signals | 66 | 30 | 12.93% |
| **8 signals** | **73** | **33** | **14.51%** |
| All 49 | 76 | 34 | 15.87% |

The eight find 34 more releases than gap alone, and 18 to 45 more in 95% of redraws of the games. In the order they were picked: blade speed forward, the loading angle in 160 ms, puck speed against the skater, blade angle against the puck, distance to the puck, speed toward the net, whether the stick is on the side away from the net, and blade speed across. The gap itself is not among them. On G085–89 both lists are close too, 13 and 14 releases of the first 246 decisions.

The weights are in [small.json](small.json). Like the full list, it says when people let go, and not when a bot should.

```sh
python -m research.readiness.small --check
```

## Run it

From the repo root with NumPy installed, skip the download if you already have the packs.

```sh
python -m phl_brains data --pack 6 7 8 9 10 11 12
python -m unittest tests.test_readiness
python -m research.readiness.run --check
```

G113 to G120 in pack 12 are closed for new work now, so please do not run this or `research.readiness.small` to choose anything.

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
