# Does a match play out the same way twice?

**Not always.** Start D03 was played twice with the same two brains and the same setup. With the sides one way round, both films match for all 12 seconds. With the sides swapped, they split after 8.87 seconds. At 12 seconds the pucks were 28 metres apart.

| | |
|---|---|
| Status | Answered for one start. The [full question](../../CHALLENGE.md#open-questions) needs the game |
| Checked | Recomputed. Anyone can rerun the script |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code. The matches were already public |
| Needs the game | No |

## Why it matters

If every shift were repeatable, one run of a start would tell you everything about that start. It is not. **One run is one sample.** A brain can look better because the puck bounced differently.

## What we did

Nobody planned this test. The [development run](../../progress/runs/s5-dev.json) and the [5v5 ladder stage](../../progress/runs/ladder-5v5.json) both include D03. They used the same brains, runner, engine, Python and starting state. Only the time limit differs, 30 seconds against 12. The two starter brains do not read the clock.

```sh
python -m research.one_repeat.run
```

The script looks for every pair of shifts like this in the published records and compares the films, which store positions to the centimetre. It finds only these two.

| Edge plays | First difference | Pucks 1 m apart | Puck distance at 12 s |
|---|--:|--:|--:|
| Red | 8.87 s | 9.37 s | 28.01 m |
| Blue | none | never | 0.00 m |

## What the split looks like

The puck is running along the side boards. At frame 266 the puck and one player's blade each differ by a single centimetre. Half a second later the pucks are a metre apart, and from there it is a different play. Compare [the longer run](https://dalfan4puck.github.io/PHL-Brains/film/s5-dev.html?shift=5&time=8.8) with [the ladder run](https://dalfan4puck.github.io/PHL-Brains/film/ladder-5v5.html?shift=1&time=8.8).

## Limits

- This is one start and two shifts. It shows that repeats can differ. It does not say how often.
- We cannot tell what caused the first centimetre. The physics engine, the processor and the time limit are all possible.

**Next:** play Edge against Rush on all six development starts at least five times with the same time limit, and publish how much every number moves.
