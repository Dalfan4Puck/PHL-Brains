# How to test a hockey bot

[Current results and film](https://dalfan4puck.github.io/PHL-Brains/) · [What we are trying to improve](CHALLENGE.md) · [Setup](SANDBOX.md) · [Measures](HOCKEY.md) · [Progress](progress/README.md) · [Previous pickup drill](PICKUP.md)

## One reference matchup

One custom forward per side, matched house skaters and goalies. **Edge versus Rush** is the public starting point. Hold Rush fixed. The candidate takes Edge's place. The main game outcome is the candidate team's goals minus opponent goals over the same set of paired starts. Keep full-team, small-team and solo results separate.

| Run | Use | Ice time |
|---|---|---|
| Ladder | Find failures in ten formats | 24 attempts, 12 s each at most |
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
python -m phl_brains match play my.brain.json --against rush --build B1692 --set dev --tapes --out local/trial
python -m phl_brains match audit local/trial my.brain.json --against rush
python -m phl_brains match compare local/base local/trial
```

A replay file named `match.brain.html` opens locally. Filter for shots, stickhandling, transfers or turnovers. Compare the same start in the same color. Make sure the candidate actually changed a decision. A rule firing can still set the same value as the house player. Use `--resume` with the original arguments if the run was interrupted.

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
