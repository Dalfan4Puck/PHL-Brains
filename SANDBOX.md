# Run Puck matches on your own machine

The local host runs the real Puck physics with the CompTweaksUnlimited (CTU) mod, the S5 tuning and the released house players, from 1v0 to 5v5. Your JSON brain controls one forward. Leave any control to the house player, or take all eight.

[What to work on](CHALLENGE.md) · [How to compare two brains](BENCHMARK.md) · [What the numbers mean](HOCKEY.md) · [Ask in the room](https://github.com/Dalfan4Puck/PHL-Brains/issues/1)

## What you need

For experiments with a shared network, [control a whole line with one model](research/teamplay/README.md). Try both sides of 4v1, 1v4 or 5v5 in local research matches. The public league format still accepts one forward per team.

[**Study 108 recorded CTU shifts at 100 Hz**](examples/RINK.md) with NumPy on Linux, macOS or Windows. The practice tapes include actions, stick poses, goalie responses and puck spin. Use the local match host below to generate new outcomes.

| Work | Setup |
|---|---|
| Drills, replays, checking a brain | Python 3.10 or newer, any system |
| Human game measurements | Python 3.11–3.13 and NumPy 2.3.5, any system |
| Check the house players on recorded inputs | Also CPU PyTorch 2.11.0 and the house weights. Tested on Windows and Linux |
| Play matches, including 1v0 | Also Windows x64, the .NET SDK (tested with 9), your own [Puck](https://store.steampowered.com/app/2994020/) and [CTU Workshop item 3775277370](https://steamcommunity.com/sharedfiles/filedetails/?id=3775277370) |

You do not need a GPU, a game server, a Steam login in the runner or access to PHLstats. The host runs offline.

### On Linux or macOS

You cannot play a match, but you can run the house players on recorded frames and check every published record.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.3.5
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m phl_brains match verify
```

On macOS, leave out `--index-url` and its address. Nobody has reported a macOS result yet.

## First run on Windows

Open PowerShell in the repository. You can skip the activation line and use `.\.venv\Scripts\python.exe` in place of `python`.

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

Open `local/smoke/match.brain.html` in your browser. You should see two shifts from the same rush, with the brains on opposite sides. Each shift starts a new game process, so it takes longer than the four seconds it shows.

If the game is on another drive, point at your folders.

```powershell
python -m phl_brains match setup --game "D:\SteamLibrary\steamapps\common\Puck" --ctu "D:\SteamLibrary\steamapps\workshop\content\2994020\3775277370"
```

| Puck build | CTU version | Use |
|---|---|---|
| B1692 | 0.6a-b1127 | Current reference |
| B1572 | 0.6a-b1124 | Older comparison, kept separate |

Setup [checks the main files](phl_brains/ctu/install.py) and stops on a version it does not know. Report that version in the room and leave the check in place. If both builds are set up, add `--build B1692`. The Unity asset files and most engine DLLs are not checked. If results look odd, use Steam's **Verify integrity of game files** and run setup again.

### What setup does

1. It copies the files it needs to `%LOCALAPPDATA%\PHL-Brains\ctu`. Set `PHL_CTU_HOME` first to change that. Your Steam folders are only read. Allow several GB.
2. It turns off menus and networking in the copy and builds the [C# host](phl_brains/ctu/host) against your files.
3. It downloads the [house weights](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-s5-v1), checks them and tests recorded commands. Offline, add `--weights PATH_TO_NPZ`. [About the house players](guide/house.md).

At the start of every shift the host checks its clock, the CTU hooks, the mass rules and the net width. It stops if one is missing. That helps you repeat a run. It does not prove a stranger's result.

## Choose the ice

```sh
python -m phl_brains match ladder edge --against rush --out local/edge-ladder
```

The ladder plays 24 attempts in ten formats, 12 seconds each at most. Open `local/edge-ladder/ladder.md` to see them side by side.

For longer shifts, [pick your formats](BENCHMARK.md#choose-a-practice-set). [The reference table](progress/practice.md) has six starts in each.

Numbers count skaters. `-g` adds a goalie at each defended net. `5v5` means four skaters and a goalie on both sides, like a full line.

| Format | What to watch |
|---|---|
| `1v0`, `1v0-g` | Controlled turns, hands, shooting, rebounds |
| `1v1`, `1v1-g` | Winning a puck, protecting it, finishing |
| `2v1-g`, `3v2-g` | Drawing pressure, finding the open player, getting back |
| `2v2`, `2v2-g`, `3v3-g` | Passing, support and turnovers |
| `4v4` | Transition and coverage with empty nets |
| `5v5` | The whole game |

One to four skaters a side all work, with or without goalies. Both brains play both sides of every contested start, including the side with fewer players. In solo drills they take turns on the same setup. Small lineups read 120 m for the distance to a missing player and zero for its other fields.

```sh
python -m phl_brains match play edge --against house --format 1v0 --set skills --out local/hands
python -m phl_brains match play edge --against house --format 1v0-g --starts S02 S03 S04 --out local/shot
python -m phl_brains match play edge --against rush --format 1v1-g --starts D01 D05 --out local/duel
python -m phl_brains match play edge --against rush --format 5v5 --set dev --out local/edge-dev
```

| Set | Starts | Use |
|---|---|---|
| `smoke` | One short pair | Is it installed? |
| `skills` | S01 center carry, S02 slot shot, S03 left wing, S04 right wing, S05 recovery, S06 wall exit | Solo only |
| `dev` | D01 recovery, D02 support, D03 rush, D04 outlet, D05 wall, D06 attack | Working on an idea |
| `test` | T01–T18, three of each situation | One final check of a frozen brain |
| `all` | All 24, **including every test start** | Repeating a finished comparison |

Only the first moment comes from a recording. After that everyone reacts. A shift ends at a goal or after 1–30 seconds. Use at most 24 starts in a series. Longer ones play, but `audit` and `compare` refuse them.

## Change one player

```sh
python -m phl_brains init my-forward.brain.json --starter edge
python -m phl_brains match play my-forward.brain.json --against rush --set dev --out local/my-dev
python -m phl_brains match compare local/edge-dev local/my-dev
```

Edit the file between the first and second line. [All 160 inputs and eight controls](REFERENCE.md). `house` is another name for `outlet`, the empty brain that leaves the trained player alone.

**Compare runs from the same computer.** `match compare` wants the same Python patch version, NumPy, PyTorch, processor type and host build on both sides. The published record used Python 3.13.14 with NumPy 2.3.5 and PyTorch 2.11.0 on x64 Windows. Your host build can differ even then, so play your own Edge baseline first.

**Play and audit on the same side of Python 3.12.** Python 3.12 changed how it adds decimals. A brain with a network, such as Rush, can fail `match audit` if you play it on 3.11 and audit it on 3.13. That error is not evidence of cheating. We suggest 3.13 for everything.

## Read your run

| File | Use |
|---|---|
| `scorecard.md` | Goals, control, passes, handles and shots with their counts |
| `match.brain.html` | The replay, with filters, slow motion and a clickable shot map |
| `result.json` | Every counter and event, the environment and the hashes |
| `series.json`, `shift-*.json` | The schedule and the receipts that `audit` checks |
| `red.jsonl.gz`, `blue.jsonl.gz` | What each brain saw. Keep these private. |
| `tape.npz` | With `--tapes`, the commands and the 100 Hz physics |
| `unity.log` | Local diagnostics. It can hold paths from your computer. Keep it private. |

Use a new folder for each run. To continue a run that stopped, repeat the **same command** with `--resume`. `--no-traces` saves space, but then nobody can audit the decisions. An audit shows that the logs and results agree with each other. It does not check the replay page. Only a new run tests a new brain.
