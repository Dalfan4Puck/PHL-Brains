# Repeat a 1v1

Start with a single question. Did the defender take the puck away, or collect it after it was already loose? The [first two plays](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/mentor-duels/two-plays.zip) include both orientations, both skaters, and the control. A contact in the sensor history can come too late to have caused a loss.

## Download just what you need

Use the [mentor-duels release](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/mentor-duels) and the code at that tag. Start in the root of the repository. These commands work in PowerShell with GitHub CLI, Python and NumPy. The only input for the first example is the small archive. The other examples below assume you created `local/raw` separately.

```sh
gh release download mentor-duels -R Dalfan4Puck/PHL-Brains -p two-plays.zip -D local/downloads
python -m zipfile -e local/downloads/two-plays.zip local/small
python -m research.duel.origin local/small/drawB local/two.csv
python -m research.duel.prefix local/small/drawA local/small/drawB local/before.csv
```

In `local/two.csv`, look for `0120-red` and `0009-blue` with role `defender`. Both got the puck. Only the first took it with that first hit. `local/before.csv` checks the initial hashes and physical samples through the last observation before the first changed command. A 100 Hz sample is indexed from zero. For the decision immediately after tick 599, our skater sees the current puck and an opponent pose from tick 589.

Each zip has a SHA-256 list for its contents. The records contain numerical offline simulations and anonymized public opening samples. No league entries, raw recordings, Steam files or game binaries. The HTML reels are self-contained. Save and open locally.

| Question | Archives to extract into the same fresh directory |
|---|---|
| All 984 shifts of the first draw | `drawA` through `drawD` |
| All 1,440 backchecking shifts | `chaseA` through `chaseF`, `repeat`, `repeat94` |
| Longer shifts | `returnA` through `returnC`, `newice` |
| New wrist and stance | `roundA` through `roundD` and the separate `cold22` repeats when present |
| Training and diagnostics | `skaters`, `practice`, `contact-teacher`, `backcheck`, `response`, `rematch` |
| Development examples | `pilots` with original and repeated games for the stance and contact choices |
| Reports without recounting | `scores`, `backcheck-scores`, `response-scores`, `rematch-scores` |
| Original loose-puck retest | `retrieval` |

Add `.zip` to each name. For example, to download and check the first draw with no install of the game, use a fresh directory and run the following in PowerShell.

```powershell
foreach ($name in 'drawA','drawB','drawC','drawD') {
    gh release download mentor-duels -R Dalfan4Puck/PHL-Brains -p "$name.zip" -D local/downloads
    if ($LASTEXITCODE) { throw "Could not download $name" }
    python -m zipfile -e "local/downloads/$name.zip" local/raw
    if ($LASTEXITCODE) { throw "Could not extract $name" }
}
python -m research.duel.recount local/raw local/first
python -m research.duel.switches local/raw local/first local/switches.json --sets drawA drawB drawC drawD
```

Each leg contains `duel.json` for the fixture and policy hashes, `score.json` for the ordinary CTU score, `tape.npz` for actual commands and physics, and `views.npz` for exactly what the two players saw plus their recorded estimates. No pickle loading. Reports ending in `All.json` contain every event and interval. When a result is in ticks, divide by 100 to get seconds. `hold` and `durable` look inside the first five seconds. `strip` looks for a direct takeaway over the whole shift. They can disagree. `urgent` counts a recovery **or** clearance from behind. Inspect `recovered` and `cleared` separately in the switches report. [Full rules](DRAW.md).

## Repeat the other counts

After extracting the relevant archives, give each output a new name. The default recount is strict about changes before the first request. On the backcheck it checks that the extra runs resolve each flagged comparison with every scored event unchanged. The original discrepancies remain in the CSV.

```sh
python -m research.duel.recount local/raw local/chasing --sets chaseA chaseB chaseC chaseD chaseE chaseF --repeat local/raw/repeat
python -m research.duel.switches local/raw local/chasing local/backchecks.json
```

The 12-second comparison needs explicit sensitivity analysis. The first command audits the tapes **without** certifying pairs. Then compare all pairs, drop all early differences and replace both sides of each affected pair from separate runs. Early divergence can survive a repeat. The primary observation is never overwritten. Use the same procedure for the four rematch series. Clean pairs use their original tapes only.

```sh
python -c "from research.duel.recount import recount,LONG; from pathlib import Path; recount(Path('local/raw'),Path('local/long'),list(LONG),[])"
python -m research.duel.sensitivity local/raw local/long local/raw/newice local/long-pairs
python -m research.duel.switches local/raw local/long local/long-swaps.json --sets returnA returnB returnC
python -c "from research.duel.recount import recount,REMATCH; from pathlib import Path; recount(Path('local/raw'),Path('local/later'),list(REMATCH),[])"
python -m research.duel.sensitivity local/raw local/later local/raw/cold22 local/later-pairs --rematch
python -m research.duel.switches local/raw local/later local/later-swaps.json --sets roundA roundB roundC roundD
```

## Play or verify a policy

Use PyTorch with NumPy. Put the weights from `skaters.zip` and `rematch.zip` into `local/raw`. The first command gets the separate Night 3 weights. The second verifies a defender against the exact saved observations on CPU with a single thread. It needs no game. Small differences in the compute environment can change a sampled action. A mismatch is reported rather than ignored.

```sh
gh release download night-3 -R Dalfan4Puck/PHL-Brains -p night-3-brain.npz -D local/raw
python -m research.duel.rehear local/raw/night-3-brain.npz local/raw/renewal-6.npz local/small/drawB local/raw/feetOnly.npz --only 0120-red
```

New matches need your own [Windows, Puck and CTU sandbox](../../SANDBOX.md) with the same build. Start with both orientations of just one case. Drop `--count 1` for the full series. Use `six` for an unmodified player. Give each simultaneous process its own `--shard` in 0 through `--parts` minus one. Compare candidate and control on the same starts. Never compare a new run to a stored rival with a different policy or seed.

```sh
python -m research.duel.run local/raw/draw.npz draw local/raw/night-3-brain.npz local/raw/renewal-6.npz local/fresh --both --defender local/raw/feetOnly.npz --carrier six --count 1
python -m research.duel.run local/raw/rematch.npz rematch local/raw/night-3-brain.npz local/raw/renewal-6.npz local/again --both --carrier local/raw/carry20.npz --defender local/raw/poised21.npz --count 1
```

Use `draw`, `screen`, `return` or `rematch` with the like-named NPZ. Give `return` the extra option `--seconds 12`. See the [first](FROZEN.md), [backcheck](BACKCHECK.md), [long](RETURN.md) and [rematch](REMATCH.md) tables for the policy files in each starting seat. The attacking and defending seats describe the first instant only.

## Teach a new player

The reader learns from two-sided native practice. The contact example uses the measured results of trying ten wrist changes and two unchanged controls on each saved practice situation. Use `practice.zip`, `contact-teacher.zip`, `skaters.zip` and `rematch.zip`. These examples need PyTorch. Substitute `cpu` for `cuda` without a compatible GPU. Use the released weights to replicate an exact recorded player. Re-fitting can change the weights.

```sh
python -m research.duel.teach_read local/raw/paired.npz local/new-reader.npz --device cuda
python -m research.duel.physical local/raw/contact20.npz local/raw/arms20 local/new-wrist.npz --device cuda --report local/diagnostics.json
python -m research.duel.equip local/raw/unarmed20.npz local/new-wrist.npz local/wrist-only.npz --role attack
python -m research.duel.equip local/raw/poised21.npz local/new-wrist.npz local/both.npz --role attack
```

With the game installed, regenerate one small set with `python -m research.duel.native play local/raw/contact20.npz local/new-ice --count 16`. Remove the count limit to try the full set. It is essential to keep both unchanged controls. These 0.4 s trials use the recorded opponent continuation. They teach contact mechanics. They do not test a reacting opponent.

To refit the low stance, download the public replay arrays using [the replay loader](../replays.py) and give their directory as `local/arrays`. Use G001–040 except each eighth game for the training portion. The optional comparison uses G059–084 and G090–104. It samples the nearest pursuing skater during clear carries and reweights the replay frames by distance and skating speed. Handedness and physical height are measured. The human inputs cannot be observed.

```sh
python -m research.duel.ready local/arrays local/raw/feetOnly.npz local/lower.npz --device cuda --calibrate local/raw/paired.npz
python -m research.duel.pace local/arrays local/height.json local/raw/roundA local/raw/roundB --current --seat defender
```

### A useful contribution

Pick a failure and record its series, key, decision and physical tick. Say what you could tell from the player's delayed view, which alternative you expect to help, and what would change your mind. Test against the same opponent on both orientations. Include the failures and the goal line. The [discussion](https://github.com/Dalfan4Puck/PHL-Brains/issues/18) is open to independent recounts. Keep tests, raw game files and other people's entries out of training.

## Watch how two skating choices change the result

Install the game and extract `lessons.zip`, `skaters.zip` and `rematch.zip`. Use Night 3 as above. The following command plays six **practice** shifts with active goalies. Choice 0 leaves the skater alone. Choice 2 tries skating straight with sprint. Choice 4 is a Ctrl turn in the skater's stick coordinates. The player can stop the change on reading a turnover. The first case starts in G015, the second is a constructed chase. Indices belong to the combined training pool in the order shown.

```sh
python -m research.duel.lesson local/raw/night-3-brain.npz local/raw/renewal-6.npz local/raw/carry20.npz local/raw/poised21.npz local/lesson local/raw/learn.npz local/raw/close17.npz --case 1044 2223 --pick 0 2 4
python -m research.duel.prefix local/lesson/try0 local/lesson/try4 local/turn.csv
```

The `practice.json` records the option, decision number within it and whether it actually changed skating. Both players still choose their own wrist commands. Never mix a forced-choice lesson into the match results.
