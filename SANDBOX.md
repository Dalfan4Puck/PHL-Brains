# Run Puck with CTU on your own machine

The local host plays hockey from 1v0 through full 5v5. It runs the installed Puck physics engine, the matching CompTweaksUnlimited (CTU) mod, the S5 tuning profile and the released house skaters and goalies. Your JSON brain takes one forward's decisions. You can leave every control to the house player, override one action at a time or supply all eight controls.

[Choose a hockey question](CHALLENGE.md) · [Drill formats](#choose-the-ice) · [How to compare](BENCHMARK.md) · [What the numbers mean](HOCKEY.md) · [Ask in the room](https://github.com/Dalfan4Puck/PHL-Brains/issues/1)

## What you need

[**Study 108 recorded CTU shifts at 100 Hz**](examples/RINK.md) with NumPy on Linux, macOS or Windows. The practice tapes include actions, stick poses, goalie responses and puck spin. Use the local match host below to generate new outcomes.

| Work | Setup |
|---|---|
| Inspect games, test a brain, run the pickup drill | Python 3.10+ with the standard library |
| Rebuild the human comparison | Python 3.11–3.13, NumPy 2.3.5 and training packs 1–12 |
| Check the house skaters and goalies on recorded inputs | Python 3.11–3.13, NumPy 2.3.5, CPU PyTorch 2.11.0 and the house weights |
| Run responsive local simulations | Also Windows x64, the .NET SDK (tested with 9), your own [Puck](https://store.steampowered.com/app/2994020/) installation and [CTU Workshop item 3775277370](https://steamcommunity.com/sharedfiles/filedetails/?id=3775277370) |

Use a clean checkout of the official project for comparisons. The CPU reference used 64-bit Python 3.13.14. A GPU, dedicated game server, Steam credentials in the runner and PHLstats access are unnecessary. The host operates offline on one machine. Keep Unity logs, runtime copies, player inputs and private entries local.

## First run on Windows

From a PowerShell window in the repository, use the virtual environment's Python. The activation step is optional if you replace `python` below with `.\.venv\Scripts\python.exe`. No change to system execution policy is needed.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install numpy==2.3.5
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
dotnet --version
python -m phl_brains match setup
python -m phl_brains match play edge --against rush --set smoke --out local/smoke
python -m phl_brains match audit local/smoke edge --against rush
```

Open `local/smoke/match.brain.html` in your browser from your results directory. You should see two shifts from the same rush. The candidate changes colors between them. Each lasts at most four seconds. A fresh game process starts for each shift, so this can take longer than eight seconds.

For installations on a different drive, point at your own directories. The installer looks under `B1692` or `B1572` inside the Workshop folder. A top-level DLL can be older.

```powershell
python -m phl_brains match setup --game "D:\SteamLibrary\steamapps\common\Puck" --ctu "D:\SteamLibrary\steamapps\workshop\content\2994020\3775277370"
```

| Puck build | Required CTU version | Inference | Game checks |
|---|---|---|---|
| B1692 | 0.6a-b1127 | Same house weights | Current reference |
| B1572 | 0.6a-b1124 | Same house weights | Separate historical comparison |

[File hashes and version pairs](phl_brains/ctu/install.py) are checked before setup. An unrecognized game update or mod stops the run. Report the version and error in the discussion. Keep checks intact. If several caches exist, select `--build B1692` or `--build B1572` on `play` and `ladder`. A new build can change the physics even if house decisions agree on recorded inputs.

### What setup does

1. Reads the game and the versioned mod. Copies the required files to a separate user cache, normally `%LOCALAPPDATA%\PHL-Brains\ctu`. Set `PHL_CTU_HOME` to change it before setup. Allow several GB for the runtime, packages and results.
2. Disables startup managers in that copy, including normal menu and networking, registers the offline host and compiles the [C# source](phl_brains/ctu/host) against your local assemblies. The Steam installation and Workshop files are read-only sources.
3. Downloads the pinned [numeric house weights](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-s5-v1), verifies the digest and tests recorded commands. For an offline install, pass `--weights PATH_TO_NPZ` to `setup`. Keep the archive unopened. [Model and verification notes](HOUSE.md).
4. On `play`, Python launches a fresh headless process and communicates over loopback. The host validates the 100 Hz clock, CTU hooks, mass adjustments and 1.05 net-width scale. It refuses a missing tuner or an incomplete shift. These checks help reproduce an experiment. They do not authenticate a result sent by a stranger.

## Choose the ice

```sh
python -m phl_brains match ladder edge --against rush --out local/ladder
python -m phl_brains match audit local/ladder edge --against rush
```

The ladder runs 24 attempts in ten formats with a 12-second cap. Open `local/ladder/ladder.md` to see every format side by side. Each folder has its own scorecard and replay. Use `--seconds 30` for a longer survey. Expand the situation you are studying with `match play`.

For a longer comparison, [pick one or more formats](BENCHMARK.md#choose-a-practice-set). For example, `python -m progress.practice --play edge --formats 1v1-g 2v2-g 5v5 --out local/practice` plays and audits 36 shifts. [Inspect the reference results](progress/practice.md).

**Numbers count skaters.** Add `-g` for a goalie at each defended net. The solo goalie variant has just the opposing keeper. `5v5` means four skaters and one goalie on each side. The full-line setup has two forwards, two defenders and one goalie per side.

| Example | People on the ice | What to watch |
|---|---|---|
| `1v0` | One skater, empty net | Controlled turns, moving between hands, distance shooting |
| `1v0-g` | One skater and a house goalie | Release, location, saves, rebounds |
| `1v1` or `1v1-g` | Two skaters with optional goalies | Win a puck, protect it and finish |
| `2v1-g`, `3v2-g` | Odd-player rushes | Draw pressure, find the open player and recover on defense |
| `2v2`, `2v2-g`, `3v3-g` | Small teams | Completions, support and turnovers |
| `4v4` | Eight skaters, open nets | Transition, coverage and long shots |
| `5v5` | Both full lines | Game performance and comparison with human hockey |

Every combination of one to four skaters on each side works with or without goalies. Use `5v5` for four with keepers. In a contested game both entries try both sides of the same situation, including the numerical advantage. In a solo drill both entries attempt the same shot separately. Reduced lineups choose the focus and nearby players from the recorded start. Missing sensor distances read 120 m and other missing opponent or teammate fields are zero.

```sh
python -m phl_brains match play edge --against house --format 1v0 --set skills --out local/hands
python -m phl_brains match play edge --against house --format 1v0-g --starts S02 S03 S04 --out local/shot
python -m phl_brains match play edge --against rush --format 1v1-g --starts D01 D05 --out local/duel
python -m phl_brains match play edge --against rush --format 2v2-g --set dev --out local/pairs
python -m phl_brains match play edge --against rush --format 4v4 --set dev --out local/four
python -m phl_brains match play edge --against rush --format 5v5 --set dev --out local/lines
```

| Set | Starts | Intended use |
|---|---|---|
| `skills` | S01 center carry, S02 slot shot, S03 left wing, S04 right wing, S05 recovery, S06 wall exit | Solo only. Translated development openings preserve body, blade and puck motion. |
| `smoke` | One short pair, S02 in solo and D03 otherwise | Installation and debugging |
| `dev` | D01 recovery, D02 support, D03 rush, D04 outlet, D05 wall, D06 attack | Iteration |
| `test` | T01–T18, three groups of six situations | Public confirmation after freezing a candidate |
| `all` | All 24 D and T starts | Reproduction after freezing |

The starts include 34 observation frames of history. Only the initial conditions come from recordings. Each new shift plays to a goal or the chosen time limit, 1–30 s. The scheduled shifts measure many situations without waiting for full-length games. Results describe those starts. They cannot establish a win rate against people or season performance.

## Change one player

```sh
python -m phl_brains init my.brain.json --starter edge
python -m phl_brains check my.brain.json
python -m phl_brains match play my.brain.json --against rush --set dev --out local/new
python -m phl_brains match audit local/new my.brain.json --against rush
python -m phl_brains match compare local/lines local/new
```

Edit the copied file before the second run. See [the programming reference](REFERENCE.md) for 160 observations, eight controls, memory and optional neural layers. `house` is an alias for `outlet`, the empty policy that leaves the trained player intact. Each team decides without seeing the other entry's current commands. Your own skater and puck are current, other players lag by three 30 Hz ticks. The normal house wrist path continues on unassigned axes.

## Read your run

| File | Use |
|---|---|
| `scorecard.md` | Goals, possession, transfers, handles, shot quality, opportunity counts and game ranges |
| `match.brain.html` | Local replay with active lineups, both views of a pair, filters, slow motion, frame stepping and a clickable shot map |
| `result.json` | Both sides, player counters, event times, paired starts, environment and hashes |
| `series.json` and `shift-*.json` | The frozen schedule, file digests and per-shift decision receipts |
| `red.jsonl.gz` and `blue.jsonl.gz` | Private observations for `replay`, `compare` and `match audit`. Solo only writes red. |
| `tape.npz` | Optional `--tapes` records commands, wrist masks, spin, 30 Hz poses and 100 Hz physics |
| `unity.log` | Local diagnostics. Can include local paths. Keep it private. |

Choose a fresh output folder. Interrupted runs resume with the **identical command plus** `--resume`. The runner checks receipts before reusing complete shifts and starts a fresh process for an incomplete one. `--no-traces` saves space but prevents input auditing. The audit replays both original decisions on every saved input, checks files, clocks and summaries. A fresh run is required to test a changed strategy or reproduce a public claim.
