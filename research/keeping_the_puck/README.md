# What decides whether you keep a loose puck?

**A quiet stick and staying on your skates go with keeping it.** People who arrived like that still had the puck one second later 43% of the time, against 18% for everyone else. Some of that may be choice: half of all swings hit the puck away hard, and without those pucks stick speed tells you no more than the blade-to-puck gap that [Pickup v1](../../benchmarks/v1/README.md) scores.

| | |
|---|---|
| Status | Answered for people. Open for bots |
| Checked | Recomputed. A second script, written from the text alone, gave the same main numbers |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code |
| Needs the game | No |

## Why it matters

Pickup v1 calls a race clean when the blade is within 0.65 m of the puck one tick (1/30 s) before a person touched it. Nobody had checked whether that leads to keeping the puck.

## What we did

We took every touch that fits the drill: one skater reaches a puck that no stick has touched for 0.6 s. That is 29,965 touches in 120 training games and 2,309 in 10 development games.

One second later the skater's team [controls the puck](../../HOCKEY.md#measured-at-30-hz-the-same-for-people-and-bots) 33% of the time, the rival 2% and nobody 65%. "Kept" means the first of these. In 98% of those cases it is still the same skater, so a good first-time pass or shot counts as not kept.

We judged [18 facts](run.py) about each touch on games they were not fitted on. Of the things a skater controls, two stood out. Both have to hold for the last three ticks before the touch.

- **Quiet stick.** Along the ice, the blade moves at most 9 m/s compared with the body. That cut splits people best.
- **On skates.** The skater is not sliding (Ctrl).

## What happened

| How people arrived | Touches | Kept, training | Kept, development |
|---|--:|--:|--:|
| Quiet stick, on skates | 59% | 43% [42, 44] | 42% [41, 44] |
| Quiet stick, sliding | 17% | 22% [21, 24] | 23% [20, 27] |
| Swinging, on skates | 11% | 22% [21, 25] | 21% [15, 27] |
| Swinging, sliding | 13% | 8% [7, 8] | 5% [2, 7] |
| Clean in version 1 | 84% | 35% [34, 36] | 34% [33, 36] |
| Not clean | 16% | 19% [18, 20] | 17% [13, 22] |
| Soft pickup, the rule below | 42% | 45% [44, 46] | 42% [41, 45] |
| Not soft | 58% | 24% [23, 25] | 25% [22, 27] |

Brackets are 95% intervals from redrawing whole games, widened where games are few. A quiet stick on skates beat the rest in all 130 games.

How much does one number tell you? Take a kept puck and a lost one. How often does the number put them in the right order? Guessing gets 50%. The last column leaves out hard hits, pucks that left at 15 m/s or more. That is 51% of swings and 15% of quiet touches.

| One tick before the touch | Training | Development | Training, no hard hits |
|---|--:|--:|--:|
| Nearest rival blade to the puck | 64% [63, 65] | 64% [62, 66] | 63% [62, 64] |
| Stick speed | 64% [63, 65] | 64% [62, 67] | 56% [55, 57] |
| Sliding | 62% [61, 63] | 61% [60, 63] | 58% [57, 59] |
| Blade-to-puck gap | 59% [58, 60] | 58% [56, 59] | 57% [56, 58] |
| Stick speed and sliding | 68% [67, 68] | 69% [66, 71] | 61% [60, 62] |
| All 18 facts | 76% [76, 77] | 75% [72, 77] | 72% [71, 73] |

- **It is not just better players or easier pucks.** The same skater in the same stretch of play kept soft pickups 21 points more often [19, 22]. From the same situation 0.6 s earlier it is 19 [18, 20].
- **The lead fades.** After three seconds it is 25% against 20%. If another skater controls the puck next, that is a teammate 46% of the time, against 47%.
- **0.65 m is not special.** The chance falls smoothly, from 39% at a gap of 0.3 to 0.4 m to 14% beyond 0.8 m.

## What version 2 should score

**Soft pickups per 100 races,** with the gap and the pressure next to it. Check ticks 30 to 47 of a race.

1. **Meet the puck.** If blade and puck keep their speed for one more tick, their centres come within 0.30 m and the blade is at most 0.15 m above the puck. Take the first tick where this is true. People who got that close touched the puck within 0.1 s 99.5% of the time.
2. **Quiet stick, on skates,** in that tick and the two before.
3. **No wall, traffic or net flag,** as in version 1.

**Compare a brain with Rush, not with people.** The score cannot tell a good first-time pass from a fumble, and people do both.

**Fix the stick first.** Version 1 [swings it from the wrong side](../practice_skater/README.md), so small choices decide the score. On the 336 bundled training races Rush gets 29. It gets 50 if it aims 0.05 s ahead of the puck instead of 0.07 s, and 61 with 0.40 m in step 1. With a truer stick those three are 70, 72 and 73. People get 43.

## Limits

- **We only watched.** Sliding may just mark a turn. Nobody has shown that a bot gains by staying on its skates.
- **People hardly ever miss.** When a blade came within 0.65 m of a loose puck, that skater was the next to touch it 98% of the time. So nothing here shows what a bot's miss looks like. Step 1 is our guess, and a third of real touches fail it.
- **The rule barely beats the gap among people,** 62% against 59% in the second table's terms. On development the lead is 2 points [−1, 5].
- **Tight pressure is not settled.** With a rival blade within 2 m, soft pickups led by 18 points [15, 22] in training and 9 [−7, 29] in development.
- **Ten development games are few,** and we scored them several times. The rule never changed.
- **We tried a lot** on the training games: about 50 facts, 19 stick limits, 9 reaches, 15 small models, 7 stick aims and 20 other ways to count what came next.

## Rerun

```sh
python -m pip install numpy==2.3.5
python -m phl_brains data --pack 1 2 3 4 5 6 7 8 9 10 11 12 13
python -m research.keeping_the_puck.run
```

G113 to G120 in pack 12 are closed for new work now, so please do not run this to choose anything.

**Next:** bots. Codex took [a first look](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8176916175) at Gather's 18 public test starts in 1v1. After a quiet touch on skates it had the puck a second later 84 times out of 211. Only nine touches were anything else, so a bot that already arrives quietly loses pucks for another reason.
