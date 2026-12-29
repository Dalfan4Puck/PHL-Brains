# Does the practice skater move like the game?

**The feet do. The stick does not.** The pickup drill swings the stick from the wrong side of the body, so the blade lands a metre from where the game would put it. Five brains built for that stick beat Rush by 15 to 31 cm in the old drill. With the true stick they lose by 22 to 26 cm, and once they are told the opposite hand they win by 4 to 6.

| | |
|---|---|
| Status | Answered for the approach before contact |
| Checked | Self-reported. Anyone can rerun the script |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code |
| Needs the game | No |

## Why it matters

The [pickup drill](../../benchmarks/v1/README.md) is where a brain learns to reach a puck without the game. Nobody had checked its stick. A wrong stick teaches the wrong hands.

## What we did

The repository holds six shifts recorded from the game, 56 seconds with house players and two starter brains. We put the practice skater into them at many moments, gave it the recorded controls and measured where it ended up. A tick is 1/30 of a second, and a race lasts 18 ticks. Then we scored the drill again with a truer stick.

## The feet

After 18 ticks the body is 0.17 m off (0.15 to 0.19 by shift). It turns 2 degrees too little in a 32 degree turn and falls 0.10 m behind at 6 to 7.5 m/s. That is good enough. Only the sprint is clearly wrong. In the game it burns 71% of the bar each second and needs a quarter of the bar to start. The drill burns 15% and starts at 1%.

## The stick

A right-handed player holds the top of the stick in the left hand, so it swings from the left. The drill swings it from the right.

| How far the blade is off, on the ice | After 1 tick | After 18 ticks, best to worst shift |
|---|--:|--:|
| Today's drill | 0.42 m | 1.04 m (1.02 to 1.07) |
| Today's drill, held on the correct side | 0.11 m | 0.28 m (0.26 to 0.32) |
| Exactly where it is aimed | 0.07 m | 0.07 m (0.04 to 0.09) |
| A mix of the last three aims | 0.05 m | 0.05 m (0.02 to 0.07) |
| The same, on a body that leans | 0.02 m | 0.02 m (0.01 to 0.02) |

The last two rules were fitted on three shifts and tested on the other three.

- **It also drags.** The drill's blade trails a slow skater by 0.14 m and a fast one by 0.30 m. In the game the skater carries it along.
- **People hold it the same way.** In 120 human training games, 4% of blades are over 2.6 m from the correct hand, too far for a 2.5 m stick. From the drill's side it would be 32%.
- **A match does not hold an aim back.** There is no limit on how fast a brain may turn the stick, and the house player does not overrule it. In the recording the aim was in force by the end of the same tick 3,348 times out of 3,348. A brain had set 41 of those, the house player the rest. The blade then needs about three ticks to get there.

## The scores

The gap between blade and puck, compared with Rush, over 576 races from 12 development games. Less is better. The 95% intervals treat each game as one sample. "Opposite hand" means that the brain reads `-hand` wherever it uses `hand`.

| Metres against Rush | Old drill | True stick, brain as written | True stick, opposite hand |
|---|--:|--:|--:|
| Soft Hands | −0.20 [−0.21, −0.19] | +0.23 [+0.22, +0.24] | −0.04 [−0.05, −0.04] |
| Stick Side | −0.15 [−0.16, −0.14] | +0.23 [+0.21, +0.24] | −0.05 [−0.06, −0.04] |
| Give and Go | −0.31 [−0.32, −0.29] | +0.26 [+0.24, +0.27] | −0.05 [−0.06, −0.04] |
| Quick Feet | −0.31 [−0.33, −0.29] | +0.25 [+0.23, +0.27] | −0.05 [−0.07, −0.04] |
| First Touch | −0.29 [−0.31, −0.28] | +0.22 [+0.21, +0.24] | −0.06 [−0.07, −0.05] |
| Race Line | +0.07 [+0.05, +0.09] | +0.01 [+0.01, +0.02] | does not aim |

Rush's own gap falls from 0.50 to 0.24 m, so half of it was the drill's stick. Another stick rule that fits as well makes the last column −0.06 to −0.08.

## What version 2 should use

- **Top hand:** 0.50 m to the side away from the blade, 0.30 m ahead and 1.50 m up. The blade is 2.50 m from it. Fix `Skates.step` and `observe.wrist` together. With only the first, even Rush misses by a metre.
- **Lean:** 0.016 radians forward for each m/s. Into a turn, 0.0075 times speed times turning speed in radians per second.
- **Blade:** 30% of the newest aim, 50% of the one before and 20% of the one before that, all as the skater sees them. Never below 0.03 m. No speed limit.
- **Sprint:** burns 0.714 of the bar per second and refills 0.10. Starts above 0.25, runs until empty, stops in a slide.

`Stick` and `Sprinter` in [run.py](run.py) do this. The rest of the body can stay.

## Limits, and the next question

- Six shifts are few. The grip and the length are solid, because separate shifts agree within 3 mm. How the blade follows a brain that corrects hard is less sure, since no such brain was recorded.
- We tried about 25 stick rules on the recording and the training clips. The development games were scored once, at the end.
- The drill stops before contact. Nothing here shows that a brain helps its team.

**Next:** record one shift with a brain that aims for itself, and compare its blade with this rule.

## Rerun it

```sh
python -m pip install numpy==2.3.5
python -m phl_brains data --pack 1 2 3 4 5 6 7 8 9 10 11 12 13
python -m research.practice_skater.run
```

It takes about six minutes on two cores, and longer the first time while the games unpack. All numbers are in [results.json](results.json), and the five brains are in [brains](brains).
