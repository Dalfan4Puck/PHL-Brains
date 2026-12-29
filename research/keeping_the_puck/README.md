# What decides whether you keep a loose puck?

**A quiet stick, and staying on your skates.** People who arrived like that still had the puck one second later 43% of the time. Everyone else had it 18% of the time. The distance from blade to puck, which [Pickup v1](../../benchmarks/v1/README.md) scores, tells you less.

| | |
|---|---|
| Status | Answered for people. Nobody has tested it on bots in a match |
| Checked | Self-reported. The development games were scored after the rule was fixed |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code |
| Needs the game | No |

## Why it matters

Pickup v1 measures how far the blade is from the puck one tick (1/30 s) before a person touched it. At 0.65 m or less the race is "clean". Nobody had checked whether that leads to keeping the puck.

## What we did

We took every touch that fits the drill: one skater reaches a puck that no stick has touched for 0.6 s. That is 29,965 touches in 120 training games, about 250 a game, and 2,309 in 10 development games. One second later the skater's team [controls the puck](../../HOCKEY.md#measured-at-30-hz-the-same-for-people-and-bots) 33% of the time, the rival 2% and nobody 65%. "Kept" means the first of these.

We measured 18 facts about each touch and judged them on games they were not fitted on. Of the things a skater controls, two stood out. Both have to hold for the last three ticks before the blade reaches the puck.

- **Quiet stick.** The blade moves at most 9 m/s compared with the body. That cut splits people best, and one touch in four breaks it.
- **On skates.** The skater is not sliding (Ctrl).

## What happened

| How people arrived | Touches | Kept, training | Kept, development |
|---|--:|--:|--:|
| Quiet stick, on skates | 59% | 43% [42, 44] | 42% [41, 44] |
| Quiet stick, sliding | 17% | 22% [21, 24] | 23% [21, 26] |
| Swinging, on skates | 11% | 22% [21, 25] | 21% [16, 26] |
| Swinging, sliding | 13% | 8% [7, 8] | 5% [3, 6] |
| Clean in version 1 | 84% | 35% [34, 36] | 34% [33, 36] |
| Not clean | 16% | 19% [18, 20] | 17% [14, 21] |
| Soft pickup, the rule below | 42% | 45% [44, 46] | 42% [41, 45] |
| Not soft | 58% | 24% [23, 25] | 25% [22, 27] |

Brackets are 95% intervals from redrawing whole games. A quiet stick on skates beat the rest in all 120 training games and all 10 development games.

How much does one number tell you? Take a kept puck and a lost one. How often does the number put them in the right order? Guessing gets 50%.

| One tick before the touch | Training | Development |
|---|--:|--:|
| Nearest rival blade to the puck | 64% [63, 64] | 64% [62, 66] |
| Stick speed | 63% [63, 64] | 64% [62, 67] |
| Sliding | 61% [60, 62] | 61% [60, 62] |
| Blade-to-puck gap | 59% [58, 60] | 58% [57, 59] |
| Stick speed and sliding | 68% [67, 68] | 69% [66, 71] |
| All 18 facts | 76% [76, 77] | 75% [73, 77] |
| All 18 facts, 0.6 s before the touch | 64% [64, 65] | 63% [62, 64] |

- **0.65 m is not special.** The chance falls smoothly, from 39% at a gap of 0.3 to 0.4 m to 14% beyond 0.8 m.
- **Pressure matters as much as your stick.** Show it next to the score.
- **Puck speed, facing, stick side, boards and teammates** say little or nothing.

## What version 2 should score

**Soft pickups per 100 races.** Check ticks 30 to 47 of a race.

1. **Meet the puck.** If blade and puck keep their speed for one more tick, their centres come within 0.30 m and the blade is at most 0.15 m above the puck. Take the first tick where this is true.
2. **Quiet stick, on skates,** in that tick and the two before.
3. **No wall, traffic or net flag,** as in version 1.

Every touch in this study really happened, so the data cannot show a swing that missed. Step 1 fills that hole. When a blade first came this close to a loose puck, the skater touched it within 0.1 s in 99.5% of 23,460 cases. At 0.65 m it was 76%. The step is strict and misses a third of real touches.

**Build a better practice stick first.** On the 336 bundled training races people score 43 and Rush 29. That says little about Rush. Aim its stick 0.05 s ahead of the puck instead of the default 0.07 s and it scores 50. Or allow 0.40 m in step 1 and it scores 61 against 51 for people. Among people that limit hardly matters: a soft pickup is worth 19 to 24 points anywhere from 0.25 to 0.40 m.

## Limits

- **A fast stick can be a choice.** Half of the swinging touches send the puck away at 15 m/s or more, like a shot, a pass or a clear. Leave such pucks out and soft pickups still lead by 16 points [15, 18].
- **We only watched.** Sliding may just be a sign of something else, such as a turn. Nobody has shown that a bot gains by staying on its skates.
- **Step 1 is for bots.** Among people the whole rule ranks touches only a little better than the gap, 61% against 59%.
- **Tight pressure is not settled.** With a rival blade within 2 m, soft pickups led by 18 points [15, 22] in training and 9 [−4, 25] in development.
- **We tried a lot** on the training games: about 50 facts, 19 stick limits, 9 reaches, 15 small models and 7 stick aims.

## Rerun

```sh
python -m pip install numpy==2.3.5
python -m phl_brains data --pack 1 2 3 4 5 6 7 8 9 10 11 12 13
python -m research.keeping_the_puck.run
```

**Next:** check on match films whether bots keep the pucks they pick up softly. The published runs have too few touches to tell.
