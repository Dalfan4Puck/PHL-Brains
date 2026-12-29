# Does a match play out the same way twice?

**Nearly always, for a while.** We found 38 shifts that were played twice with the same two brains and the same setup. In 36 of them the films match to the centimetre. The other two split after 18 and 22 seconds. In one of those the pucks were 29 metres apart at the end.

| | |
|---|---|
| Status | Answered for one computer and one pair of brains |
| Checked | Recomputed. Anyone can rerun the script |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with Claude Code. The matches were played with Codex |
| Needs the game | No |

## Why it matters

If a shift repeats, two runs that differ in one brain can be compared play by play. When the films part ways, your brain did it. That works for most of a shift, not always for all of it.

## What we did

The script looks through every published run for shifts with the same brains, runner, engine, starting state and side, and compares the films, which store positions to the centimetre.

```sh
python -m research.one_repeat.run
```

| Repeats | Length | Shifts | Split |
|---|--:|--:|--:|
| 5v5 development against [its planned repeat](../../progress/control.md) | up to 30 s | 12 | 2 |
| The short ladder against the longer runs, ten formats | 12 s | 26 | 0 |

| Start | First difference | Pucks at the end |
|---|--:|--:|
| D01, Edge in blue | 18.03 s | 0.01 m apart |
| D04, Edge in blue | 21.87 s | 28.91 m apart |

[Watch D04 twice on one clock](https://dalfan4puck.github.io/PHL-Brains/repeat.html?start=D04&side=1&jump=1). Both runs score 1–1 over the set, and most totals barely move. One extra pass and one shot off the post come from the split alone.

## Limits

- **A repeat is not a new sample.** Playing the same start again mostly gives the same shift. To learn whether a brain is better you need more starts, not more repeats.
- One contributor, one computer. A different processor may split earlier.
- An older release had a pair that split after 8.87 seconds. [Those records](https://github.com/Dalfan4Puck/PHL-Brains/tree/95ed6b7/progress/runs) were replaced when the runs were played again.

**Next:** somebody else plays the development set on their own computer, so we learn whether two machines agree.
