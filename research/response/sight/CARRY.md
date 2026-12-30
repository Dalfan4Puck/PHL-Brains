# Carry through a turn

How should a player set their feet once they have the puck? **Guide** learns from human turns and releases. The [Pressure comparison](CONTACT.md) uses the same pickup, contact estimator, hand controller and shot planner. Both are experimental. Keep the league player unchanged.

## Play it locally

Check out `carry-1` with Git. Use your own game installation and [offline CTU setup](../../../SANDBOX.md), NumPy and CPU PyTorch. Run from the repository root in PowerShell.

```powershell
foreach ($tag in "response-2","joint-1","read-1","turn-sync","contact-2","carry-1") {
  gh release download $tag -R Dalfan4Puck/PHL-Brains -p "*.npz" -D local/response --skip-existing
}
python -m unittest tests.test_response_carry -q
python -m research.response.sight.pressure guide shift --out local/guide-d01
```

D01 plays both skaters for 30 seconds or until a goal. Inspect the recorded `tape.npz` at 100 Hz. Watch red's turn and backhand touches at 10.78 and 16.81 seconds, then the lost shooting chance. Local physics can diverge. In the reference run red controlled the puck for 16.62 seconds with no registered shot. Blue controlled it for 4.26 and put one shot on net.

## Compare the same starts

Use fresh directories. Add `--count 1` to the player command for a quick check. The first two sets swap seats. Extended plays the focus seat only.

```powershell
foreach ($group in "loose","rush","extended") {
  foreach ($player in "pressure","guide") {
    python -m research.response.sight.pressure $player $group --out "local/$group-$player"
  }
  $flags = @()
  if ($group -eq "extended") { $flags = @("--focus-only") }
  python -m research.response.sight.turn_report "local/$group-pressure" "local/$group-guide" @flags
}
```

These development runs face the house opponent and goalies. Loose and rush cover 24 openings played from both sides for up to seven seconds. Extended adds 14 starts of up to 14 seconds. A goal ends the shift. The report counts ticks at 100 Hz. Times below are totals in seconds.

| Set | Skater | First holds | Moving control | All control | Opponent | Face changes | Jumps | On net / shots | Goals |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Loose + rush | Pressure | 38/48 | 117.00 | 137.77 | 28.00 | 25 | 16 | 3/6 | 0 |
| Loose + rush | Guide | 38/48 | 124.40 | 141.64 | 31.60 | 28 | 24 | 4/6 | 0 |
| Extended | Pressure | 5/14 | 42.25 | 57.33 | 9.84 | 11 | 22 | 1/4 | 1 |
| Extended | Guide | 5/14 | 43.04 | 57.65 | 10.13 | 11 | 17 | 0/3 | 1 |

First holds require 50 uninterrupted ticks of control starting at the first controlled impulse. Moving control requires speed of at least 4 m/s. Face changes require a switch of blade face and at least 58 cm of lateral travel by both blade and puck. Jumps count changes over 20 degrees in one wrist command. See [scoring](../compare.py) for details.

Guide gained moving time on eight short starts, lost on one and tied on 39. The advantage in total control minus opponent control was just 0.27 seconds across all 48. Both versions got the same goal at G070-1692 without a credited shot. Neither that finish nor the small shot sample establishes a scoring gain. More abrupt wrist commands in the short set are a concern.

## Inspect the decision

Two neural nets predict 15 possible human moves from the puck, blade, skater, defender, boards and goalie. For each move they forecast turns, velocity changes, puck and blade locations at four horizons (4, 8, 12 and 16 replay frames), and the chance of a shot. The controller compares physically projected skate paths with the turn and velocity predictions, favouring moves with a shooting opportunity. The hand predictions are auxiliary training targets. The existing joint controller still moves the blade.

This is a hybrid. A limited adjustment to the skating score starts only after at least 16 decisions of established possession. A loose puck, close opponent or nearby wall can suppress it. The original reach and collision costs still apply.

In `senses.npz`, read `q` and `slots` as in [Pressure](CONTACT.md). Each `line_<slot>` row records time, range, puck gap, control estimate, skating choices before and after this adjustment, their adjustments, and spread in fit scores. Later terms can still change the final choice. Compare against the actual commands on the tape.

## Fit the human model

Prepare [replay arrays](../../replays.py) G001 through G040 under `local/arrays`. The extractor yielded 224,916 carry examples. The two models train on 197,737, with 27,179 from games 8, 16, 24, 32 and 40 reserved for checking this fit. Those five games are a split for this component only. Each model matched about 68% of the five turn categories on that split.

```powershell
python -m research.response.sight.pace local/arrays local/pace-data.npz
python -m research.response.sight.fit_pace local/pace-data.npz local/new-pace.npz 2300 cuda
```

Use `cpu` if needed. For a trusted local refit, copy the other assets into a separate folder, name the new file `pace1.npz` there and pass `--weights <folder> --refit`. This skips digest checks for local refits. The published `pace1.npz` has SHA-256 `533069e3370177567061d1d3d30d3eb5b0689963276d7e6b9fa87d450c2ddb32`.
