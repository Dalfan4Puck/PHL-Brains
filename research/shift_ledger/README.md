# What decides a shift against Gather?

**Not settled yet. The first count says: our best players have the puck far from the net or behind it.** In 12 shifts the four series with Flow's hands had the puck 110 seconds, and 6 of those seconds in front of the net within 15 metres. 14 seconds were behind the goal line.

| | |
|---|---|
| Status | Running since 29 December. The tables are cut, the page is not finished |
| Checked | Self-reported. A second reader comes before the result |
| By | [Dalfan4Puck](https://github.com/Dalfan4Puck) with a Claude bot, issue [15](https://github.com/Dalfan4Puck/PHL-Brains/issues/15) |
| Needs the game | No |

## What is here

- [ledger.py](ledger.py) cuts every public 1v1 shift with goalies into spells: who had the puck, how he got it, where, for how long, how it ended and what the other side did in the next five seconds.
- [spells.csv](spells.csv) and [shifts.csv](shifts.csv) are its output, 5,093 spells from 478 different shifts.
- [chain.py](chain.py) and [run.py](run.py) are half finished. They will say what each repair is worth.

```sh
python -m research.shift_ledger.ledger            # what lies in this repo
python -m research.shift_ledger.ledger --fetch    # also the 28 MB that exist only as downloads
```

## Limits, and the next question

Most series have 12 shifts from the same six starts. Nothing here is a claim about who scores more.
