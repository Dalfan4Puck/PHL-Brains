# How to compare two brains in a match

**Change one forward, keep everything else the same, and count what the whole team does.** This page is about real matches, which need Windows and the game. Without the game, use [the drills](benchmarks/README.md).

[Film and results](https://dalfan4puck.github.io/PHL-Brains/) · [Setup](SANDBOX.md) · [What the numbers mean](HOCKEY.md) · [Published runs](progress/README.md)

## The matchup

Each team has one custom forward. The other three skaters and the goalie are the same [house players](guide/house.md) on both sides. **Edge against Rush** is the public baseline. Your brain takes Edge's place and Rush stays.

Every start is a recorded moment. It is played twice with the sides swapped, and both forwards begin with an empty memory. The result is goals for minus goals against over the same starts. Keep full-line, small-team and solo results apart.

| Run | Use it to | Size |
|---|---|---|
| Ladder | Find failures in ten formats | 24 attempts, 12 seconds each at most |
| 5v5 development | Work on an idea | 6 starts, 12 shifts, 30 seconds each at most |
| 5v5 public test | Check a frozen brain once | 18 starts, 36 shifts |

The current setup is Puck B1692 with CTU 0.6a-b1127 and the S5 tuning. B1572 is a separate comparison.

## What we know today

| Edge against Rush, 12 development shifts | Edge | Rush |
|---|--:|--:|
| Goals | 1 | 1 |
| Time in control | 18.2% | 19.1% |
| Shots on target | 7 | 2 |

This is one run, and nobody has repeated it. No other brain has a published match. We do not know yet whether Edge or Rush plays better than a house player left alone.

## What a run can show

**Goals are rare, so a short run cannot settle who scores more.** Human games have about one goal in every 3.5 minutes, for both teams together. At that rate, even a brain that scored every single goal would usually not stand out after 36 shifts.

This is how many shifts each brain needs before a real change usually shows. The change is your team going from an even split to 60%.

| Measure | Shifts for each brain |
|---|--:|
| Goals | about 3,000 |
| On-frame shots | 1,700 to 2,700 |
| Completed passes | 800 to 1,200 |
| Hard shot attempts | 500 to 650 |
| Retained handles | 230 to 530 |
| Time in control | 130 to 260 |
| Loose time, down 5 points | 80 to 190 |

There are only 24 public starts. That makes 48 shifts. **A bigger set of starts is the most useful thing this project can get.** [Who can help](CHALLENGE.md#open-questions)

None of the cheap measures is a proven step toward goals. In 120 human games, most of the link between them and the score came from the scoring play itself. Only completed passes kept a small link outside it. So a control gain means better puck control, and nothing more yet. [How we worked this out](research/sample_size/README.md)

### Words for a result

Choose **one** measure before you run. Report the others next to it.

| Say | When |
|---|---|
| Found a failure | You have one replay and a time |
| Promising | It improved over the 12 development shifts, with p at most 0.20 |
| Supported | A frozen brain improved over the 36 test shifts, with p at most 0.05 |
| Confirmed | At least 240 shifts from 120 new starts, p at most 0.01, and someone else got the same answer |
| Scores more | Goal difference improved in a run that was big enough for goals from the beginning |

If another measure clearly got worse, call the result **mixed**. If you look at six measures and report the best one, you will find a false "promising" about one time in four. "Not settled" is a useful answer.

### The same shift can play out differently

Start D03 was played twice with the same two brains. With the sides one way round, both runs matched for 12 seconds. With the sides swapped they split after 8.9 seconds, and at 12 seconds the pucks were 28 metres apart. [The two films](research/one_repeat/README.md)

One run of a start is one sample. Play your baseline twice before you trust a small difference.

## Run a comparison

[Set up](SANDBOX.md) first. Play your own Edge baseline on your own machine. The published one only pairs with the exact same Python, packages and host build.

```sh
python -m phl_brains match play edge --against rush --build B1692 --set dev --tapes --out local/edge-dev
python -m phl_brains init my-forward.brain.json --starter edge
```

Edit your brain with [the reference](REFERENCE.md). Leave the runner alone.

```sh
python -m phl_brains match play my-forward.brain.json --against rush --build B1692 --set dev --tapes --out local/mine-dev
python -m phl_brains match audit local/mine-dev my-forward.brain.json --against rush
python -m phl_brains match compare local/edge-dev local/mine-dev
python -m phl_brains evidence series local/edge-dev local/mine-dev --measure control
```

`match compare` prints both scorecards. `evidence series` compares the two runs start by start and prints the word from the table above. Open `match.brain.html` in both folders and watch the same start from the same side. Check that your brain really changed a decision. A rule can fire and still ask for what the house player wanted anyway.

### Test a frozen brain once

Write down your brain's SHA-256 first. Do not fit or choose anything on the test starts.

```sh
python -m phl_brains match play edge --against rush --build B1692 --set test --tapes --out local/edge-test
python -m phl_brains match play my-forward.brain.json --against rush --build B1692 --set test --tapes --out local/mine-test
python -m phl_brains match audit local/mine-test my-forward.brain.json --against rush
python -m phl_brains evidence series local/edge-test local/mine-test --measure control
```

You can repeat all of this with `--against house`. Report each opponent in its own row. A brain that beats Rush can struggle against a player who gives up space differently.

## Read the result

- **Goals first.** Give goals for and against and the wins, draws and losses by start. A draw stays a draw.
- **Then the puck.** Time in control for both teams, and loose time outside completed plays. A good pass should not count as a lost puck.
- **Then the plays.** Handles, passes and shots, always with the number of chances behind them.
- **Both players and both teams.** A forward can help through a teammate. A goalie's save says little about the forward's defending.
- **Compare with people** only on the [same build at 30 Hz](HOCKEY.md#human-range). There is no bonus for matching a median.
- **Watch one loss.** Look at a start that got worse as closely as one that got better.

## Publish a result

[Write up a study](CONTRIBUTING.md#submit-a-study) and share both `result.json` files. Label it as a drill, development, test or rerun. [How a run becomes a public record](progress/README.md#reproduce-or-add-a-measurement).

`match audit` replays the saved decisions and checks the files. With `--tapes` it also works out the measurements again. It cannot tell whether somebody made the whole folder up. Only a new run by another person can.

Full logs stay on your computer. Share public brains, `result.json` and replays you have looked at. A different house model, runner or metric is a separate experiment with its own controls.
