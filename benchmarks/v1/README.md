# Pickup drill, version 1

**Can your brain put the blade where the puck is going, without getting tangled in traffic?** This is the fastest way to try an idea. It needs only Python and takes a few seconds. It ends one tick before the touch, so it does not show whether you keep the puck.

> **Its stick is wrong.** The drill swings the stick from the wrong side of the body, so the blade lands about a metre from where the game would put it. [What we measured](../../research/practice_skater/README.md). The rules and scores stay frozen so old results remain comparable. Use it to learn the tools and to check a skating idea. Do not tune how you aim on it, and do not expect a better score to win pucks in a match.

## Scores

Every row uses the same races. Lower gap and lower body error are better. A clean approach ends within 0.65 m of the puck and hits nothing on the way.

| Brain | Development gap | Clean of 96 | Test gap | Clean of 144 | Test blocked | Test body error |
|---|---:|---:|---:|---:|---:|---:|
| [Rush](../../phl_brains/starters/rush.brain.json), the opponent | 0.460476 m | 77 | 0.484330 m | 116 | 2 | 0.517175 m |
| [Edge](../../phl_brains/starters/edge.brain.json) | 0.468994 m | 75 | 0.503675 m | 114 | 0 | 0.554507 m |
| [Outlet](../../phl_brains/starters/outlet.brain.json) | 0.476298 m | 74 | 0.497273 m | 114 | 2 | 0.509755 m |
| [Race Line](../../examples/train_pickup.py), learned | 0.488300 m | 69 | 0.534278 m | 106 | 4 | 0.410055 m |

Race Line copies five human skating actions. Its body follows the human route better and its blade ends farther from the puck. Watch it [turn a miss into a clean approach](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/replays-2026-12-v1/E08-12.brain.html) and [lose one](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/replays-2026-12-v1/E09-34.brain.html). [Training it on more games did not help](../../research/race_line/README.md).

Rush on more games:

| Recent games | Games | Races | Gap | Clean | Blocked | Body error |
|---|---:|---:|---:|---:|---:|---:|
| Development, pack 13 | 10 | 480 | 0.503862 m | 367 | 12 | 0.491239 m |
| Test, packs 14–15 | 20 | 960 | 0.506157 m | 735 | 21 | 0.511491 m |

In those 960 test races Rush was clean on 117 of 166 under pressure, 158 of 209 with a fast puck and 348 of 459 with the puck on the off side. A race can be in more than one group. [Every game and group](scores.json)

## Run it

From the repository root:

```sh
python -m phl_brains bench phl_brains/starters/edge.brain.json
python -m examples.train_pickup --out trial.brain.json
python -m phl_brains bench trial.brain.json -o trial-dev.json
python -m phl_brains watch E09-46 trial.brain.json
```

The last command writes a page named after the race and the brain. Open it and go to the frame that is measured. The solid player is the recorded human and the rings are the simulated paths. After that frame you see what the human did next.

`-o` saves everything, with the version, the split, the hashes, each game and each race. `python -m phl_brains evidence report trial-dev.json` tells you whether the difference is more than luck. A brain that loses is a valid result.

## What happens in a race

1. A race is a 90-frame clip at 30 frames a second. In frame 48 one recorded skater touches a puck that no stick had touched for at least 19 frames. Your brain plays that skater.
2. It takes over in frame 29 with the recorded position, speed, hand, stamina and blade. Memory starts at zero. The recording does not say who played defense, so the drill calls the runner a forward and picks the other forwards by how far up the ice they are in frame 26, the picture your brain has of the others.
3. For frames 29 to 46 your brain sees [the same fields as in a match](../../REFERENCE.md). You and the puck are current, the others are three ticks late. It never sees the clip's name or the future.
4. A simple pursuit player gives default skating and aim. Your brain changes what it wants, once per tick. [The practice skater](../../phl_brains/challenge/motion.py) moves accordingly. Turning the wrist (roll) is allowed but does not move the blade here. Everyone else follows the recording.
5. [Frame 47 is measured](../../phl_brains/challenge/race.py), 0.6 seconds after takeover and one tick before the human's touch.

## How it is scored

**Main number:** the average distance between the blade and the puck in frame 47, in all three directions. Every race counts once.

A brain meets the drill's mark on a split if all four hold: its gap is at most 90% of Rush's, it has at least as many clean arrivals, no more blocked races, and a body error at most 0.05 m larger. [The matches decide the project's goal](../../CHALLENGE.md), not this drill.

| Number | Meaning |
|---|---|
| Clean | Blade within 0.65 m of the puck, and none of the three flags below |
| Blocked | At least one of the three flags |
| Wall | The body enters the 0.38 m rail buffer while moving outward faster than 1.8 m/s |
| Traffic | The body comes within 0.70 m of another player, goalies included |
| Net | The body enters a box around the net: 1.96 m to each side, 0.25 m in front of the goal line and 1.50 m behind it |
| Body error | How far the body ends from the recorded human, on the ice |
| Gained, lost | Races that are clean for only your brain, or only for Rush |

Groups can overlap. **Boards:** puck or skater under 3 m from the boards. **Pressure:** a rival under 4 m away. **Fast:** the puck moves at 10 m/s or more. **Off side:** the puck starts more than 0.5 m across the body from the stick hand.

## Keep the test honest

Fit on the training races and choose on development. Score the test once, when nothing will change any more:

```sh
python -m phl_brains bench trial.brain.json --split test -o trial-test.json
```

The small set has two development and three test games, and one game can carry a gain. For ten more development games:

```sh
python -m phl_brains data --pack 13
python -m phl_brains bench trial.brain.json --recent -o recent-dev.json
```

The recent test uses `--pack 14 15` and `--recent --split test`. Race names such as `G121-001` work with `watch` once the pack is there. It takes 48 races from each game that do not overlap, in the order they were played.

**What the drill leaves out:** the hit on the puck and where it goes, the stick's grip, exact stamina and what a goalie does.

## For maintainers

- `python -m examples.scoreboard` retrains Race Line and checks every development row against [scores.json](scores.json). Add `--test` to check the test rows too.
- `python -m examples.calibrate` recomputes the skating constants from the seven bundled training games. `python -m examples.check_motion` drives the practice skater with human controls. On 96 development races its body is 0.197 m off after 0.6 seconds, against 0.755 m for coasting.
- Keep version 1's inputs, rules and data as they are. A correction belongs in a new version.
