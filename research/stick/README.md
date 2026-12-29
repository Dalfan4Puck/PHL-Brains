# Where will the blade be when you aim it?

**Within 3 cm half the time, if you remember the last five aims.** With only the last three, as we first proposed, a fast hand lands about 5 cm off in the middle case and 11 cm in the worst tenth. Five aims cut that to 4 and 7.

| | |
|---|---|
| Status | Answered for where the blade is. Open for what it does to the puck |
| Checked | Recomputed. Codex [ran it again on its own](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8177131822) and got the same weights and errors |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck). Measured in the game with Codex, fitted with Claude Code |
| Needs the game | No |

## Why it matters

A brain picks an aim 30 times a second, but the blade takes about three ticks to get there. A practice rink that puts the blade in the wrong place teaches the wrong timing.

## What we did

First we wrote the prediction down: [within 5 cm on random aims, or our rule is wrong for fast hands](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8176664962). Then Codex [measured the real stick](../../examples/stick/README.md) in 960 short trials. The rule passed on all random aims (4.64 cm) and failed on the fast ones (5.57 cm).

So we fitted it again on the training trials. Each aim is turned into a place on the ice, using the top hand and lean from [the practice skater study](../practice_skater/README.md). The blade is a mix of the last five places:

| Decision lasts | Newest | 2nd | 3rd | 4th | 5th |
|---|--:|--:|--:|--:|--:|
| 3 physics ticks | 0.260 | 0.515 | 0.225 | 0.093 | −0.094 |
| 4 physics ticks | 0.340 | 0.523 | 0.147 | 0.075 | −0.085 |

A longer decision gives the newest aim more time to arrive.

```sh
python -m research.stick.run
```

## Result

The distance on the ice between the rule and the real blade, on trials kept out of the fit. "Fast" means that the aim turned 5 degrees or more in that decision.

| Trials | Moments | Three aims, middle and worst tenth | Five aims |
|---|--:|--:|--:|
| Free stick, all | 2,048 | 3.4 and 9.3 cm | 2.6 and 6.4 cm |
| Free stick, fast | 640 | 5.4 and 11.0 cm | 3.8 and 7.1 cm |
| Touching a puck, all | 4,096 | 2.5 and 8.2 cm | 2.1 and 5.9 cm |
| Touching a puck, fast | 1,057 | 4.9 and 10.7 cm | 3.5 and 7.1 cm |

It is better in every style we split out, for random aims, sweeps, receptions and the house player. [All rows](results.json).

**There is a shorter rule.** [The practice skater study](../practice_skater/README.md#the-stick) treats the blade as a spring with two constants, fitted on six match shifts. It never saw these trials and still misses fast aims by only about 4 cm, like the ten numbers above. Use the spring in a rink that runs 100 times a second, and this table when you only have one state per decision.

## Limits

- We tried six versions and looked at the reserved trials each time. The fit has ten numbers and 960 trials, so this should matter little.
- The rule uses the aim that was really in force, not the one the brain asked for.
- Height is not tested here.

**Next:** fit how the puck leaves the blade from the same table. Then a practice rink can teach catching and shooting.
