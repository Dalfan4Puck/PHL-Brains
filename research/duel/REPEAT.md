# Repeat a 1v1

## Start with both ends of the ice

Use the [mentor-both-ends files](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/mentor-both-ends)
and the source at that tag. The [complete series](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/mentor-both-ends/two-way-full.html)
is 82 recorded 1v1 shifts. Download it once and open the file in a
current browser. The menu below the skaters jumps to a type of play
across all shifts. Change the camera to see what happened to either
stick. Auto-next plays the shifts in order. For the earlier players,
[put two attempts side by side](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/mentor-both-ends/possession-plays.html).

Want both skaters on screen in the same opening? Download the
[paired film](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/mentor-both-ends/two-way-matches.html).
The first two tabs show Two-way against Shooter in each starting
role. The last two repeat the comparison against Two-way. To
recreate the review and the full report together, extract longA
through longD and use the [one-command rebuild](LONGSHIFT.md#rebuild-the-paired-review).

### Check a first recovery

Can you still get to the puck once someone is trying to take it
back? The small archive contains the first three situations in
both colours. You need Python, NumPy and PyTorch to rebuild the
film and reproduce decisions. The comparisons use the two
skaters' legal observations. They never see the event markings.

From the project root, start with empty output folders. Use the
GitHub CLI or download the same files individually.

```sh
gh release download mentor-both-ends -R Dalfan4Puck/PHL-Brains -p first-six.zip -p two-way-skaters.zip -D local/downloads
python -m zipfile -e local/downloads/first-six.zip local/sample
python -m zipfile -e local/downloads/two-way-skaters.zip local/models
python -m research.duel.shiftfilm local/models/long263.npz local/sample local/first-six.html --keys 0001-blue 0001-red 0002-blue 0002-red 0000-red 0000-blue
```

In shift two, Blue takes the puck from behind at 1.49 s, then
Red gets it back at 4.35 and shoots wide. Inspect Red's blade just
before the first loss. Red starts with the puck. The commands below
check 720 decisions in each seat including the reads in the film.
The check runs on CPU without the game. To see how a different
command changes the play, run the practice below.

```sh
gh release download night-3 -R Dalfan4Puck/PHL-Brains -p night-3-brain.npz -D local/models
python -m research.duel.rehear local/models/night-3-brain.npz local/models/renewal-6.npz local/sample/longD local/models/twoway263.npz --only 0001-red
python -m research.duel.rehear local/models/night-3-brain.npz local/models/renewal-6.npz local/sample/longD local/models/twoway263.npz --only 0001-red --carrier
```

### Play out a different choice

Use your own Puck and CTU installations on Windows. Follow
[the setup](../../SANDBOX.md). Try the same 24-second practice from
both sides. Changes in a reaction can end the game earlier.
Compare against the same attacking player and keep both goalies.

```sh
python -m research.duel.run local/models/long263.npz exchange local/models/night-3-brain.npz local/models/renewal-6.npz local/base --both --defender local/models/twoway263.npz --carrier local/models/twoway263.npz --seconds 24 --only 0001-blue 0001-red
python -m research.duel.run local/models/long263.npz exchange local/models/night-3-brain.npz local/models/renewal-6.npz local/try --both --defender local/models/shot99.npz --carrier local/models/twoway263.npz --seconds 24 --only 0001-blue 0001-red
python -m research.duel.prefix local/base local/try local/early.csv
```

Inspect the first changed command and any earlier divergence.
For your own compatible defender change only the second command's
`--defender` value and choose fresh outputs. Keep your changes on
training games until the model is fixed. These starts are for
development. The public score tools check the original player hashes.
Do not give your challenger a published player's name.

### Get a full comparison

The archives contain numeric simulation records with both views.
Use `python -m zipfile -e local/downloads/longD.zip local/raw` and so on
for each full archive. Keep the six-play sample elsewhere.
The [two-way comparison](LONGSHIFT.md#repeat-the-shifts)
recomputes the earlier changes, control durations, uncertainty and
replies to a turnover using all four long sets.

| Archives in this release | Starting carrier | Starting defender |
| --- | --- | --- |
| longA / longB | Shooter | Shooter / Two-way |
| longC / longD | Two-way | Shooter / Two-way |
| exchangeU / exchangeAH / exchangeAJ | Evade | Human turns / Inside / Seize |
| exchangeAI | Switch | Inside |
| exchangeV / exchangeAL | Line / Balance | Switch |
| exchangeW / exchangeAK | Switch | Line / Balance |
| slotE / slotF | Switch / Shooter | Inside |
| slotG / slotH | Two-way | Two-way / Cover |

`two-way-skaters.zip` includes the above players except Cover,
the common wrist, the forecast in Balance and the long starts.
`cover.zip` adds the [net defender](COVER.md), slot and exchange
positions. The frozen base brain is a separate download as above.
`crease-repeats.zip` contains extra plays from fresh hosts for the
early differences in front of goal. The other schedules below
come from earlier releases. Check `SHA256SUMS.txt` before using
the archives. [Share a result or a specific question](https://github.com/Dalfan4Puck/PHL-Brains/issues/18)
with the source commit, players, starts, both scores and at least one
failure someone else can replay.

## Check an earlier turnover

Start with a single question. Did the defender take the puck away, or collect it after it was already loose? The [first two plays](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/mentor-duels/two-plays.zip) include both orientations, both skaters, and the control. A contact in the sensor history can come too late to have caused a loss.

## Repeat a check and the reply

Use the files at [mentor-transitions](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/mentor-transitions)
with the source at that tag. From the repository root, start with just
the four examples in [Check twice](https://github.com/Dalfan4Puck/PHL-Brains/releases/download/mentor-transitions/check-twice.html).
The GitHub CLI can download the files, or use the links at the release.
Use new output folders. Inspection requires Python and NumPy.

```sh
gh release download mentor-transitions -R Dalfan4Puck/PHL-Brains -p four-rushes.zip -D local/downloads
python -m zipfile -e local/downloads/four-rushes.zip local/four
python -m research.duel.prefix local/four/exchangeA local/four/exchangeN local/four/pairs.csv
python -m research.duel.origin local/four/exchangeN local/four/origins.csv
```

All four pairs should match before the first new request. Use the
original and the changed version of 0004-red to look at the recovery
after the second poke. These four examples include both improved and
worse play. Keep them separate from the full archives.

**Replay the neural decisions.** Install PyTorch as well. This uses
the observations each skater actually got, including the delayed rival.
It can check that a model reproduces the actions. To play out a change,
use the game below.

```sh
gh release download mentor-transitions -R Dalfan4Puck/PHL-Brains -p duel-skaters.zip -p duel-positions.zip -D local/downloads
gh release download mentor-duels -R Dalfan4Puck/PHL-Brains -p skaters.zip -D local/downloads
gh release download night-3 -R Dalfan4Puck/PHL-Brains -p night-3-brain.npz -D local/raw
python -m zipfile -e local/downloads/skaters.zip local/raw
python -m zipfile -e local/downloads/duel-skaters.zip local/raw
python -m zipfile -e local/downloads/duel-positions.zip local/raw
python -m research.duel.rehear local/raw/night-3-brain.npz local/raw/renewal-6.npz local/four/exchangeN local/raw/mark55.npz
```

Expected for that last command on the reference machine, four shifts
and 982 requests reproduced. `renewal-6.npz` is Student 6 from
`skaters.zip`. The last line tests the defender. Add `--carrier` and
change the final file to `switch22.npz` for the other skater.

**Play a new game.** Use the same Windows Puck B1692 and CTU 0.6a-b1127
installation as the public sandbox. The runner uses the two active house
goalies. Omit `--only 0004-red` for the whole development schedule in
both colours. Use a different output directory for every new player.
Puck and CTU must come from your own installation.

```sh
python -m research.duel.run local/raw/exchange.npz exchange local/raw/night-3-brain.npz local/raw/renewal-6.npz local/trialN --both --defender local/raw/mark55.npz --carrier local/raw/switch22.npz --seconds 9 --only 0004-red
```

### Compare complete schedules

Download only the ZIPs you need. A file such as `exchangeN.zip`
extracts to `local/raw/exchangeN` when unpacked under `local/raw`.
Each entry contains the two players, a physical recording and both
views. Rows below specify the **starting** roles. The player that wins
possession immediately has to carry under pressure.

| File stem | Carrier | Defender |
| --- | --- | --- |
| exchangeA | Switch | Switch |
| exchangeG | Switch | Pursuit |
| exchangeH | Switch | Two-way reply |
| exchangeJ | Switch | Lower blade |
| exchangeK | Switch | Recovery line |
| exchangeL | Switch | Human wrist |
| exchangeM | Human wrist | Switch |
| exchangeN | Switch | Human turns |
| exchangeO | Switch | Return forecast |
| exchangeP | Evade | Switch |
| exchangeQ | Evade | Pursuit |
| exchangeR | Switch | Evade |
| exchangeS | Evade | Pursuit + Safety |
| exchangeT | Evade | Pursuit + Safety + Evade |
| slotA / slotB | Switch | Switch / Safety |
| slotC / slotD | Shooter | Switch / Safety |

A–F of the exchange schedules are at [mentor-possessions](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/mentor-possessions).
The remaining exchange sets, the slot sets, `duel-repeats.zip` and
`duel-second-look.zip` belong to the newer release. The latter two
archives hold fresh repeats used in the sensitivity checks. Each
study says which subdirectory to use. An unresolved difference in
physics before a legitimate change of input remains a flag.

Here is a full example for the 246 shifts per skater in the turn study.
Unpack `exchangeA.zip`, `exchangeN.zip` and `duel-second-look.zip`
under `local/raw` first. Never mix substituted shifts into the primary
records.

```sh
python -m research.duel.recount local/raw local/turn-audit --sets exchangeA exchangeN --records-only
python -m research.duel.sensitivity local/raw local/turn-audit local/raw/coldhumancheck121 local/turn-pairs --exchange --only humancheck
python -m research.duel.firstread local/raw local/turn-audit local/turn-reads.csv exchangeA exchangeN
```

For a check of the same takeover under different responses, unpack
`exchangeA.zip` and `exchangeR.zip`. The transition analysis needs a
pair table alongside its audits. Keep every start in that table.

```sh
python -m research.duel.recount local/raw local/recover-audit --sets exchangeA exchangeR --records-only
python -m research.duel.prefix local/raw/exchangeA local/raw/exchangeR local/recover-audit/evadeback.csv
python -m research.duel.transition local/raw local/recover-audit local/gains.json evadeback
python -m research.duel.opportunities local/raw local/gains.json
```

The last command requires PyTorch. It checks the eligibility rules
on the recorded observations, without making a new choice. To examine
the end of the rush, follow the [slot comparisons](SAFE.md) and
[shot tracking](RELEASE.md). For a new slot match use `slot41.npz`
with group `angle`, six seconds, and the specified skaters.

### Repeat the two-way player

Download `exchangeQ.zip`, `exchangeS.zip`, `exchangeT.zip` and
`duel-second-look.zip` from [the release](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/mentor-transitions).
Extract each under `local/raw`. The third command checks whether the
physical records agree before the first action change, including the
fresh runs. The fourth writes a pair index for following the first
handoff regardless of any later interruptions.

```sh
python -m research.duel.recount local/raw local/two-way --sets exchangeQ exchangeS exchangeT --records-only
python -m research.duel.sensitivity local/raw local/two-way local/raw/coldcovernet121 local/net-repeat --exchange --only covernet
python -m research.duel.sensitivity local/raw local/two-way local/raw/coldcarryout121 local/turn-repeat --exchange --only carryout
python -m research.duel.prefix local/raw/exchangeS local/raw/exchangeT local/two-way/carryout.csv
python -m research.duel.transition local/raw local/two-way local/two-way-holds.json carryout
python -m research.duel.opportunities local/raw local/two-way-holds.json
```

### See the other stick

For the [blade forecast](ANTICIPATE.md), extract `duel-forecast.zip`
and `exchangeQ.zip` from that release into `local/raw`. Run these
commands with PyTorch on CPU. They read the two skaters' recorded
observations. Verification includes replaying the first approach one
decision at a time, checking the three-decision delay and comparing
the projections with physical stick positions in the selected clips.
Open `local/see-the-stick.html` without a server.

```sh
python -m research.duel.recount local/raw local/forecast --sets exchangeQ --records-only
python -m research.duel.tipcheck local/raw local/forecast local/raw/tip130.npz exchangeQ
python -m research.duel.film cache local/raw/exchangeQ local/filmQ --partial
python -m research.duel.tipfilm local/raw/exchangeQ local/filmQ local/raw/tip130.npz local/raw/tippicks132.json local/see-the-stick.html
```

## Reproduce the earlier possession studies

For the [exchange](EXCHANGE.md) use the code and files at [mentor-possessions](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/mentor-possessions). These commands start in the repository root. NumPy suffices to inspect a match. The source files under `research/duel` must be on the Python path. Use fresh output directories. Try the backhand recovery and the goal against first.

```sh
gh release download mentor-possessions -R Dalfan4Puck/PHL-Brains -p two-rushes.zip -D local/downloads
python -m zipfile -e local/downloads/two-rushes.zip local/rush
python -m research.duel.origin local/rush/exchangeD local/rush/origins.csv
python -m research.duel.prefix local/rush/exchangeB local/rush/exchangeD local/rush/commands.csv
```

Each ZIP extracts to the same base. For the full examples below use `local/raw` and extract only the indicated groups. The two-rush sample contains four duplicate games from the full archives, so keep that example separate.

| Aim | Files at mentor-possessions |
|---|---|
| Inspect the published numbers and cold restarts | `press-reports.zip`, `exchange-reports.zip` |
| Six-second trials on 276 starts | `pressA.zip`, `pressB.zip`, `pressC.zip`, `pressE.zip` |
| Nine-second trials on 246 starts | `exchangeA.zip` through `exchangeF.zip`, or just B and D for the skating pair |
| Openings, player weights, development screens | `approach.zip`, `vision.zip`, `late.zip`, `chase-net.zip`, `close-contact.zip` |
| Practice, training inputs and alternative outcomes | `contests.zip`, `chart23.zip`, `chart24.zip`, `chart25.zip`, `chart30.zip`, `paths.zip`, `wrists.zip` |

To collect **fresh** counts, call the following commands. The first report audits the tape digest, duration, roster, both views, opening seed, player identity and control history. The second checks when the first physical change happened. B vs D should have 246 matched beginnings. The ordinary pair check rejects unresolved differences. Keep these original tapes separate from any reruns.

```sh
python -m research.duel.recount local/raw local/skating --sets exchangeB exchangeD
python -m research.duel.danger local/raw local/skating local/skating/risk.json exchangeB exchangeD
python -m research.duel.film cache local/raw/exchangeB local/filmB --partial
python -m research.duel.film cache local/raw/exchangeD local/filmD --partial
python -m research.duel.film build local/lines.html local/filmB local/filmD --partial --labels "Switch|Reader" "Switch|Reader + skating" --view height
```

Here `--partial` tells the viewer that the opening IDs are from a different schedule than the original draw. The strict `recount` above still requires every start. The controls and puck timeline show the measured play. The possession probabilities were recorded before acting.

For the full release, first audit the ten individual sets with `--records-only`. The following commands separate pair analysis, score margins and extra launches. The two press comparisons and two wrist comparisons each have a different cold-restart folder in the reports. A repeat is supplemental. Do not replace the original.

```sh
python -m research.duel.recount local/raw local/new --sets pressA pressB pressC pressE exchangeA exchangeB exchangeC exchangeD exchangeE exchangeF --records-only
python -m research.duel.sensitivity local/raw local/new local/raw/cold23 local/check23 --approach --only approach
python -m research.duel.sensitivity local/raw local/new local/raw/cold24 local/check24 --approach --only counter
python -m research.duel.sensitivity local/raw local/new local/raw/cold28 local/check28 --exchange --only protect
python -m research.duel.sensitivity local/raw local/new local/raw/cold28 local/check29 --exchange --only wrist
python -m research.duel.recount local/raw local/read --sets exchangeA exchangeB exchangeC
python -m research.duel.advantage local/read local/margin.json
python -m research.duel.switches local/raw local/new local/swaps.json --sets pressA pressB pressC pressE exchangeA exchangeB exchangeC exchangeD exchangeE exchangeF
python -m research.duel.danger local/raw local/new local/risk.json exchangeA exchangeB exchangeC exchangeD exchangeE exchangeF
```

### Recreate the decisions

Install PyTorch as well as NumPy. From the earlier [duels release](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/mentor-duels), unpack `skaters.zip` and `rematch.zip` into `local/raw`. From the new release unpack `approach.zip` and `chase-net.zip` there too. Retrieve Night 3 once. This next check uses only recorded observations and the neural weights.

```sh
gh release download night-3 -R Dalfan4Puck/PHL-Brains -p night-3-brain.npz -D local/raw
python -m research.duel.rehear local/raw/night-3-brain.npz local/raw/renewal-6.npz local/rush/exchangeD local/raw/cut36.npz --only 0072-blue 0034-red
```

With your own [Puck and CTU setup](../../SANDBOX.md), play both orientations on the real engine. For exchangeB replace `cut36.npz` with `read28.npz` and change the output folder. Use the frozen model files to reproduce an exact player. A freshly refitted model can have different weights.

```sh
python -m research.duel.run local/raw/exchange.npz exchange local/raw/night-3-brain.npz local/raw/renewal-6.npz local/runD --both --defender local/raw/cut36.npz --carrier local/raw/switch22.npz --seconds 9
```

| Tape | Carrier | Defender |
| --- | --- | --- |
| pressA | carry20 | poised21 |
| pressB | carry20 | learned23 |
| pressC | learned24 | learned23 |
| pressE | carry20 | learned25 |
| exchangeA | switch22 | switch22 |
| exchangeB | switch22 | read28 |
| exchangeC | read28 | switch22 |
| exchangeD | switch22 | cut36 |
| exchangeE | switch22 | tip33 |
| exchangeF | tip33 | switch22 |

Append `.npz` to each filename. The press commands use `angle.npz angle`, six seconds, and both orientations. [Approach](APPROACH.md), [protection](COUNTER.md), [wrist](LASTCHANCE.md), [possession](OWNERSHIP.md), [skating](CONTAIN.md) and [contact](GESTURE.md) give the learning commands. Their examples omit the input path for readability. The earlier release has `paired.npz` in `practice.zip`, `contact20.npz` in `contact-teacher.zip`, and `close17.npz` in `lessons.zip`. The new release has `duals.npz` and `battles29.npz` in `contests.zip`.

## Download the earlier draw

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
