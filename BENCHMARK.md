# How to test a hockey bot

[Current results and film](https://dalfan4puck.github.io/PHL-Brains/) · [What we are trying to improve](CHALLENGE.md) · [Setup](SANDBOX.md) · [Measures](HOCKEY.md) · [Progress](progress/README.md) · [Previous pickup drill](PICKUP.md)

## One reference matchup

One custom forward per side, matched house skaters and goalies. **Edge versus Rush** is the public starting point. Hold Rush fixed. The candidate takes Edge's place. The main game outcome is the candidate team's goals minus opponent goals over the same set of paired starts. Keep full-team, small-team and solo results separate.

| Run | Use | Ice time |
|---|---|---|
| Ladder | Find failures in ten formats | 24 attempts, 12 s each at most |
| [Practice](#choose-a-practice-set) | Check a skill across six situations in one or more formats | 12 shifts per format, 12 s solo or 30 s team cap |
| 5v5 development | Iterate on six situations, each played from both sides | 12 shifts, at most 6 min |
| 5v5 public test | Freeze the brain and check 18 other starts | 36 shifts, at most 18 min |
| Identical entries | Check repeatability and bias by color | Re-run complete pairs with the same setup |
| Additional opposition | Test against another style such as the untouched house player | Repeat both baseline and candidate |

The current CTU track uses **Puck B1692, CTU 0.6a-b1127, S5**. Keep B1572 with 0.6a-b1124 separate. A goal ends a shift early. Both sides begin from exactly the same observed state with fresh models and memory. In a solo drill each player gets its own attempt. In an uneven matchup both entries take a turn with the extra skater.

## Reproduce the comparison

Follow [setup](SANDBOX.md) first. These commands use new output folders and preserve the detailed physics tape for review.

```sh
python -m phl_brains match ladder edge --against rush --build B1692 --tapes --out local/ladder
python -m phl_brains match play edge --against rush --build B1692 --set dev --tapes --out local/base
python -m phl_brains match audit local/base edge --against rush
python -m phl_brains init my.brain.json --starter edge
```

Edit the new brain. Keep the official runner unchanged. The [programming reference](REFERENCE.md) covers the observation fields, control axes, neural network and memory.

```sh
python -m phl_brains check my.brain.json
python -m progress.opportunities local/base edge my.brain.json
python -m phl_brains match play my.brain.json --against rush --build B1692 --set dev --tapes --out local/trial
python -m phl_brains match audit local/trial my.brain.json --against rush
python -m phl_brains match compare local/base local/trial
```

The [opportunity check](progress/opportunities.py) follows the candidate from red to blue and counts command differences on the original observations, with separate memory for each entry. It keeps observation logs local. A low count can mean a skill rarely came up in that set. See [the Stride experiment](progress/STRIDE.md).

A replay file named `match.brain.html` opens locally. Filter for shots, stickhandling, transfers or turnovers. Compare the same start in the same color. Make sure the candidate actually changed a decision. A rule firing can still set the same value as the house player. Use `--resume` with the original arguments if the run was interrupted.

### Choose a practice set

Use [the six-start table](progress/practice.md) to pick a skill and see what happened in full-line play. With Python alone, read all ten published rows or just the ones you care about.

```sh
python -m progress.practice
python -m progress.practice --formats 1v0 1v0-g 1v1-g 2v2-g 4v4 5v5
```

With Windows and [local setup](SANDBOX.md), compare a change in a drill and a full line. Start with a copy of Edge and edit the new file before the second play command.

```sh
python -m progress.practice --play edge --formats 2v2-g 5v5 --out local/reference
python -m progress.practice --play my.brain.json --formats 2v2-g 5v5 --out local/experiment --compare local/reference
python -m progress.practice --view local/experiment --formats 2v2-g 5v5 --compare local/reference
```

For a harder 1v1, use [Gather](examples/GATHER.md) as both the starting player and the fixed opponent. [Train the network and inspect the contacts](examples/retrieval/README.md). The command `python -m progress.retrieval local/base/1v1-g local/trial/1v1-g --details` checks the tapes for missed approaches, first touches and continuous control after contact.

Each run defaults to Rush and B1692. Pick the same `--against`, `--build` and formats for a local comparison. Each format covers six paired starts. Omitting `--formats` runs **120 shifts**. The two solo sets use S01–S06 with a 12 s cap. The eight contested sets use D01–D06 with a 30 s cap. The 5v5 row is the development set. Use the public test only after freezing the candidate.

Practice saves all tapes, audits each format and writes `practice.md` with a link to each scorecard. Keep the console comparison or rerun it with `--view`. Use `--resume` with the original play arguments after an interruption. To find a specific turning point, pass the two individual format folders to `python -m progress.pairs local/reference/2v2-g local/experiment/2v2-g --locate`.

### Repeat the baseline

```sh
python -m phl_brains match play edge --against rush --build B1692 --set dev --tapes --out local/base-again
python -m phl_brains match audit local/base-again edge --against rush
python -m progress.pairs local/base local/trial --repeat local/base-again --film local/comparison.html
python -m progress.pairs local/base local/base-again --locate
```

Look at **change** alongside **control change**, which repeats the original matchup with no edits. Read **drop one start** as the smallest and largest changes after removing each pair in turn. The tool removes both colors together and recalculates the rates from the remaining counts. Missing opportunities stay blank. The range describes sensitivity to specific plays. It is not a confidence interval. One repeat cannot establish how much variation is normal.

Open `local/comparison.html` for a synchronized before-and-after view. Select the starting play and color. The Δ in the list marks starts with at least one changed recording. **Jump to change** starts one second before the first different position at 30 Hz, rounded to centimetres. You can also [watch the two unmodified runs](https://dalfan4puck.github.io/PHL-Brains/repeat.html?start=D04&side=1&jump=1). The viewer and counters work offline.

The [development repeat](progress/control.md) finished 1–1 both times. Ten shifts were identical. On D01 and D04 the first difference in native state came before any difference in applied controls. `--locate` compares the two local detailed tapes with NumPy. A game install is unnecessary to check the published summary.

```sh
python -m progress.pairs progress/runs/s5-dev.json progress/runs/s5-control.json --film local/repeat.html
```

### Freeze before the public test

Do not fit parameters on test starts. Commit a fixed candidate to your own branch or preserve its hash. Keep your environment unchanged.

```sh
python -m phl_brains match play edge --against rush --build B1692 --set test --tapes --out local/base-test
python -m phl_brains match play my.brain.json --against rush --build B1692 --set test --tapes --out local/trial-test
python -m phl_brains match audit local/base-test edge --against rush
python -m phl_brains match audit local/trial-test my.brain.json --against rush
python -m phl_brains match compare local/base-test local/trial-test
```

Use the same procedure to retest both entries against `--against house`. Keep that opponent's results in a different row. One player who beats Rush may struggle against an opponent who gives up space differently.

## How to judge the evidence

- **Game outcomes.** Report goals for and against, change in goal difference and wins, draws and losses by paired start. Each start is one unit. A pair draw stays a draw. A few goals on selected starts are weak evidence about performance over a season.
- **Possession.** Report the share of the game with no clear carrier and the loose time that remains after excluding completed pass and on-frame shot flights. Show the team's own control, the opponent's and retention under pressure. A clean pass does not cost a failed one-second hold.
- **Hands and teammates.** Show retained handles per minute, retention per move, completions and the opportunities behind them. Compare both the featured forward and the team. A goalie save alone says little about a forward's defense.
- **Shooting.** Count shots that reached the target or would have reached it before a keeper interception. Report placement, shots from distance and opponent totals. A hard release aimed roughly at the goal is a separate diagnostic.
- **Looks like hockey.** Compare 5v5 shifts to the [same-build human ranges](HOCKEY.md) at 30 Hz. Use the 100 Hz tape for contact evidence. Compare a clip that got better and one that got worse. The distributions describe human play, including its mistakes. There is no bonus for matching a median exactly.
- **Compare similar situations.** In the full 5v5 viewer, compare the two colors with [a human example](https://dalfan4puck.github.io/PHL-Brains/study/s5-dev-D03.html). Use [both human references](progress/WINDOWS.md) and look for gains that hold up beyond a specific opening.
- **Check noise.** Play the unmodified setup twice in different output folders. Run `match compare` on those folders. Identical inputs should produce the same decisions. If a changed game build, CPU or start changes a collision, show how much. Do not treat 100 Hz samples or overlapping replay windows as independent games.

## Publish a result

Use [the shared discussion](https://github.com/Dalfan4Puck/PHL-Brains/issues/1). Include the hypothesis, commit, build, brain hash, training inputs, flags, fixed opponent, paired results and one failure. Link your own public brain or branch for independent reproduction. Label the result as a drill, development, confirmation or independent reproduction.

See [how to collect and verify a public record](progress/README.md#reproduce-or-add-a-measurement). Download the [development result](progress/runs/s5-dev.json) or use the copy in the checkout for an identical-environment check.

Use the same official runner for **controlled entry comparisons**. `match compare` rejects different clocks, openings, game and tuner builds, model identities, policy interpreter, runner, numerical environment or opposing brain. A different house model or evaluator is a separate research experiment. Publish its controls and validation before proposing a new benchmark version.

**Full game logs stay local.** `match audit` replays the recorded decisions and checks run receipts. When `--tapes` was used it also recomputes both measurement clocks. A report can still be fabricated. Independent fresh runs remain important. Share only public entries, redacted measurements and reviewed replays.

## No game install

```sh
python -m unittest discover -q
python -m phl_brains bench
python -m phl_brains watch E09-46
```

The [Pickup v1 drill](PICKUP.md) and [its frozen scores](benchmarks/v1/README.md) still work with just Python 3.10+. They measure where the blade arrives just before a human contact. Actual possession, passing, shooting and game results come from the CTU runner.
