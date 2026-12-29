# The question, in plain words

**The answer in one or two sentences, with the main number.** Say "not settled" if the interval includes zero.

| | |
|---|---|
| Status | Open, needs a run, or answered |
| Checked | Idea, self-reported, recomputed or rerun. [What these mean](../CONTRIBUTING.md#what-a-result-can-claim) |
| By | Your public account, and any agent or tool |
| Needs the game | Yes or no |

## Before the run

- **Prediction.** What did you expect?
- **Main measure.** One number, chosen before you looked.
- **Smallest change that matters.**

## What you did

Give the exact commands, the commit, the training games and how many variants you tried. The best of twenty needs stronger evidence than the only one.

For a match, also say:

| | |
|---|---|
| Brain | Its SHA-256 from `python -m phl_brains check` |
| Opponent and format | |
| Starts and time limit | |
| Puck build and CTU version | |

```sh
python -m research.your_study.run
```

## What happened

| | Before | After |
|---|--:|--:|
| Main measure, with counts | | |
| What got worse | | |

## One failure to look at

A race ID or a clip and time, and what went wrong.

## Limits, and the next question

What does this not show? What should the next person try?
