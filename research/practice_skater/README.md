# Does the practice skater move like the game?

**The feet do. The stick does not.** The pickup drill swings the stick from the wrong side of the body, so the blade lands a metre from where the game would put it. Five brains built for that stick beat Rush by 15 to 31 cm in the old drill. With a stick that fits the game they lose by 22 to 25 cm. Once they are told the opposite hand they win again, but only by 4 to 6 cm.

| | |
|---|---|
| Status | Answered for the approach before contact |
| Checked | Recomputed. A reviewer got the same numbers with separate code, then added the test on the measured stick |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code |
| Needs the game | No |

## Why it matters

The [pickup drill](../../benchmarks/v1/README.md) is where a brain learns to reach a puck without the game. A wrong stick teaches the wrong hands.

## What we did

The repository holds six shifts recorded from the game, 56 seconds in all. We put the practice skater into them at many moments, gave it the recorded controls and measured where it ended up. A tick is 1/30 of a second, and a race lasts 18 ticks. Then we tested the stick again on 320 short trials [measured in the game](../../examples/stick/README.md), and scored the drill with the stick that fits best.

## The feet

After 18 ticks the body is 0.17 m off (0.15 to 0.19 by shift). It turns 2 degrees too little in a 32 degree turn and falls 0.10 m behind at 6 to 7.5 m/s. Only the sprint is clearly wrong. In the game it burns 71% of the bar each second and needs a quarter of the bar to start. The drill burns 15% and starts at 1%.

## The stick

A right-handed player holds the top of the stick in the left hand, so it swings from the left. The drill swings it from the right.

| How far the blade is off, in metres | Six shifts, after 18 ticks | Measured stick | Measured stick, fast aims |
|---|--:|--:|--:|
| Today's drill | 1.04 (1.02 to 1.07) | 0.99 [0.98, 0.99] | 0.95 [0.94, 0.96] |
| Today's drill, held on the correct side | 0.28 (0.26 to 0.32) | 0.25 [0.24, 0.26] | 0.29 [0.28, 0.30] |
| New grip, exactly where it is aimed | 0.07 (0.04 to 0.09) | 0.17 [0.16, 0.18] | 0.41 [0.39, 0.42] |
| New grip, leaning body, blade on a spring | 0.02 (0.01 to 0.02) | 0.03 [0.03, 0.03] | 0.04 [0.04, 0.04] |

The skater's feet are the real ones here. Round brackets are the best and worst shift, with the blade on the ice. Square brackets are 95% intervals over trials. A fast aim turns 5 degrees or more in a tick. The spring was fitted on half of the shifts and tested on the other half, and it never saw the measured stick.

- **With the drill's own feet it is less exact.** The blade is then 0.27 m off after 18 ticks, against 1.06 m today.
- **People hold it the same way.** In 120 human training games, a raised blade is typically 2 cm away from being 2.5 m from the correct hand. From the drill's side it is 45 cm.
- **A match does not hold an aim back.** All 16,740 recorded aims were in force by the end of their tick. The blade then needs about three ticks to get there.

## The scores

The gap between blade and puck, compared with Rush, over 576 races from 12 development games. Less is better. The 95% intervals treat each game as one sample. "Opposite hand" means that the brain reads `-hand` wherever it uses `hand`.

| Metres against Rush | Old drill | New stick, brain as written | New stick, opposite hand |
|---|--:|--:|--:|
| Soft Hands | −0.20 [−0.21, −0.19] | +0.23 [+0.22, +0.24] | −0.04 [−0.04, −0.03] |
| Stick Side | −0.15 [−0.16, −0.14] | +0.24 [+0.22, +0.25] | −0.04 [−0.05, −0.03] |
| Give and Go | −0.31 [−0.32, −0.29] | +0.25 [+0.24, +0.27] | −0.05 [−0.06, −0.03] |
| Quick Feet | −0.31 [−0.33, −0.29] | +0.24 [+0.23, +0.26] | −0.05 [−0.06, −0.04] |
| First Touch | −0.29 [−0.31, −0.28] | +0.22 [+0.20, +0.24] | −0.06 [−0.07, −0.05] |
| Race Line | +0.07 [+0.05, +0.09] | +0.01 [+0.01, +0.02] | does not aim |

- **The mistake is written into the five.** Their aiming copies the drill's grip, so they had to lose without the fix.
- **Rush looked worse than it is.** Its own gap falls from 0.50 to 0.24 m. The starters Edge and Outlet stay 1 to 2 cm behind it.
- **The small win needs a quick stick.** Three other rules that fit nearly as well put it between 1 and 8 cm. If the blade were a full tick late, four of the five would lose by over 30 cm, because they correct hard and swing past the puck. The measured stick rules that out: such a blade is 0.11 m off on fast aims.
- **First Touch would still fail.** It is blocked in 19 races and Rush in 14. The drill allows no more than Rush.

## What version 2 should use

- **Top hand:** 0.50 m to the side away from the blade, 0.30 m ahead and 1.50 m up. The blade is 2.50 m from it. Fix `Skates.step` and `observe.wrist` together. With only the first, even Rush misses by a metre.
- **Lean:** 0.016 radians forward for each m/s. Into a turn, 0.0075 times speed times turning speed in radians per second.
- **Blade:** 100 times a second it goes 10% of the way to the aim and repeats 62.5% of its last step. The aim slides from the old one to the new one during the tick. No speed limit, and never below 0.03 m.
- **Sprint:** burns 0.714 of the bar per second and refills 0.10. Starts above 0.25, runs until empty, stops in a slide.

`Spring` in [run.py](run.py) is this stick. `Sprinter` has the sprint, on a simpler stick that mixes the last three aims. The rest of the body can stay. Score each brain with `Lagging` too. One that falls apart there corrects too hard.

## Limits, and the next question

- The intervals on the scores cover luck in the races. They do not cover what is still wrong with the feet.
- We tried about 45 stick rules and chose on the shifts, the training clips and the measured stick. The development games were scored more than once, but never used to choose. The makers of the five brains had seen them before.
- The replays do not record aims, so each race has to guess the first one from how the blade moves.
- The drill stops before contact. Nothing here shows that a brain helps its team.

**Next:** train a brain on the new stick and see whether it beats Rush by more than these five do.

## Rerun it

```sh
python -m pip install numpy==2.3.5
python -m phl_brains data --pack 1 2 3 4 5 6 7 8 9 10 11 12 13
python -m research.practice_skater.run
```

G113 to G120 in pack 12 are closed for new work now, so please do not run this to choose anything.

It needs about seven minutes of processor time on two cores, and more the first time while the games unpack. All numbers are in [results.json](results.json), and the five brains are in [brains](brains).
