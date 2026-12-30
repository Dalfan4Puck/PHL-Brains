# Did the blade win the puck?

A player in traffic can skate within reach of the puck without ever controlling it. The earlier player sometimes turned up ice at that instant. **Pressure** uses an eight-decision history to estimate who made contact, then checks the estimate before turning as the carrier or starting a shot. Its comparison player **Guard** keeps exactly the same skating, wrist and shot models and uses proximity alone.

Both versions are experimental. The current league default is unchanged.

## Play both sides

Use the `contact-2` tag with the [local Puck and CTU setup](../../../SANDBOX.md). Inference needs NumPy and CPU PyTorch. The tests work without game files. These commands run at the repo root in PowerShell.

```powershell
foreach ($tag in "response-2","joint-1","read-1","turn-sync","contact-2") {
  gh release download $tag -R Dalfan4Puck/PHL-Brains -p "*.npz" -D local/response --skip-existing
}
python -m unittest tests.test_response_touch -q
python -m research.response.sight.pressure pressure shift --out local/pressure-shift
foreach ($group in "loose","rush") {
  foreach ($player in "guard","pressure") {
    python -m research.response.sight.pressure $player $group --out "local/$group-$player"
  }
  python -m research.response.sight.turn_report "local/$group-guard" "local/$group-pressure"
}
```

Each output directory should be new. For a quick comparison add `--count 1` to both series commands. The `boards` group is also available. In the D01 shift both skaters play for 30 seconds or until a goal. The series use the same house opponent and goalies, paired seats and seven seconds per shift or until a goal. The loose and rush groups use 15 and nine development openings respectively.

## What to look for

Watch the blade immediately after a catch, especially with an opposing stick nearby. Compare the 100 Hz `tape.npz` with `senses.npz`. Each row of `slots` identifies a player in the tape. The corresponding row in `q` gives six estimates per decision at 30 Hz.

| Index | What the network estimates |
|---|---|
| 0 | Own control at the end of the previous interval |
| 1 | A physical touch during the previous interval |
| 2 | Fraction of the preceding ten physics ticks under control |
| 3 | Expected share of the next 17 ticks under control |
| 4 | Opponent control at the end of the previous interval |
| 5 | Opponent contact in the last ten ticks |

Only 0 and 2 change the player's decisions. Proximity stays necessary. A current estimate of 0.50 also becomes necessary for the carrier input. A shot request requires 0.65 current control and 0.60 recent control. The unchanged shot planner can still decline. The predictor uses relative puck and blade motion including changes in velocity corrected for body rotation, plus the closest opponent's delayed blade distance, body distances and speed. It receives no contact labels, true owner, future trajectory, clip identity or extra simulator access at play time.

## Development results

| Group | Player | First holds | Moving control | Total control | Other skater control | Face switches | On target / shots | Goals |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Loose | Guard | 20/30 | 72.84 s | 87.08 s | 13.21 s | 26 | 0/3 | 0 |
| Loose | Pressure | 24/30 | 76.37 s | 89.25 s | 13.79 s | 15 | 2/3 | 0 |
| Rush | Guard | 9/18 | 36.71 s | 49.83 s | 11.28 s | 7 | 1/1 | 0 |
| Rush | Pressure | 14/18 | 40.63 s | 48.52 s | 14.21 s | 10 | 1/3 | 0 |

A first hold requires half a second of control starting at the first controlled hit. Moving control starts at 4 m/s. Both participants got more control time in aggregate. Across all 48 starts, the new player lost eight controlled changes of stick face, and neither version scored. A gain in pickups has limited value when the player turns away from the net or cannot finish. Inspect G064-7571 red for one such failure. These are descriptive development results. Repeated D01 shifts on one machine matched through 375 commands and diverged in physics before the next command changed. Compare across starts and repeat comparisons before claiming a win.

## Train the estimator

Prepare the [public replay arrays](../../replays.py) for G001 through G048 under `local/arrays`. Use the same acquisition models and setup as [turn training](TURN.md). Training uses games 1–40 and excludes reserved openings. The split holds out the five games numbered in multiples of eight for the contact fit. The game-level split applies to this estimator only. The approach and house models have their own training histories.

```powershell
gh release download sight-1 -R Dalfan4Puck/PHL-Brains -p "*.npz" -D local/response --skip-existing
python -m research.response.sight.starts local/arrays local/response/practice_offer1.npz 48
python -m research.response.sight.roll local/response solves 15 1220
python -m research.response.sight.pressure_samples local/arrays local/battles.npz
python -m research.response.sight.pressure_samples local/arrays local/pairs.npz --offers local/response/practice_offer1.npz
python -m research.response.sight.battle_roll local/response local/battles.npz local/contestA 5
python -m research.response.sight.battle_roll local/response local/pairs.npz local/contestB 2
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
python -m research.response.sight.fit_touch local/response/solves local/new-touch.npz 4200 cuda local/contestA/practice.npz local/contestB/practice.npz
```

Use `cpu` in place of `cuda` if needed. For a local refit, use a separate weights folder with copies of the other required assets, name the new file `touch2.npz` there and pass `--weights <folder> --refit`. The published file is checked by size, digest and tensor layout. A refit bypasses the digest check and should only be used for trusted local files.

The reference fit used 1,220 solo groups of 15 attempts, 135 contested situations with five variations and 271 receptions with a nearby opponent and two variations. Each contested attempt gives both players' views. Labels use CTU impulses and the [custody scorer](../../../phl_brains/ctu/score.py). Future ownership appears only as a training target. The original training split produced 20,734 sequences of 24 decisions before holding games out.

On held-out contested decisions the proximity check gave 1,688 true positives, 1,314 false positives and no misses. At a threshold of 0.50 the network alone gave 1,425 true positives, 302 false positives and 263 misses. These correlated decisions are a diagnostic of the classifier. The game results above include the costs of false negatives and the additional gates.
