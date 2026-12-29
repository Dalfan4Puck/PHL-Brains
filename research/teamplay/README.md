# One brain for a whole line

Give a network every skater on one side at once. It can play one forward or all four skaters, against another network or the house. A goalie stays with each team in formats with goalies. The project goal is a learned player that can win across different lineups while skating, handling and shooting like people do.

[Watch the original Outlet team and check 120 CTU shifts](STOCK.md). Compare 1v1 through 5v5, isolate the featured forward or see what the house planner asked each skater to do.

[Try Link against Outlet](link/README.md). Use the replay-trained network, step through a [bar-down goal](https://dalfan4puck.github.io/PHL-Brains/drive/link.html?view=eyes) and check where passing broke down in 5v5. All 96 shifts include the exact observations seen by the candidate.

## 1. Test the interface on any machine

Use Python 3.11–3.13, NumPy 2.3.5 and a checkout of [PHL-Brains](https://github.com/Dalfan4Puck/PHL-Brains). Run the commands at the root. The first command works offline. The second downloads the verified public 5v5 tapes and reconstructs both teams' observations on a full shift.

```sh
python -m research.teamplay.replay
python -m research.teamplay.replay --pack s5-dev --leg 1 --fetch
```

This exercises [Probe](replay.py), a stationary wiring check. It deliberately sends different commands from the recorded players. The comparison reports the first decision that changed. Only a new simulation can tell you whether that change helped. Repeat with `team-1v1-g` or `team-2v2-g` for other [recorded shifts](../../examples/RINK.md).

## 2. Connect a network

Implement this small [interface](./__init__.py). A fresh object controls each side. The runner calls `reset()` at the start of a shift, then `step(obs, roles)` at 30 Hz. Keep any action history and recurrent state on the object.

```python
import numpy as np
from research.teamplay import FEATURES, decode
from research.teamplay.replay import smoke

class Line:
    def reset(self):
        self.last = np.zeros((4, 8), np.float32)

    def step(self, obs, roles):
        # Replace these two lines with a batched forward pass.
        prediction = self.last.copy()
        prediction[:, 6] = 30
        self.last = decode(prediction, roles)
        return self.last

print(smoke(Line))  # 66 active sides across 34 lineups
```

| Array | Meaning |
|---|---|
| `obs` float32 [4, 152] | Rows in a team's own slot order. The 152 [sensor fields](../../REFERENCE.md) are `phl_brains.FIELDS[:-8]`. The eight proposed house controls are excluded. |
| `roles` int32 [4] | 0 absent, 1 forward, 2 defence. Read the actual array. Uneven starts select nearby skaters and can change the order and mix of roles. |
| Return float32 [4, 8] | In `phl_brains.CONTROLS` order, strafe, drive, sprint, pivot, brake, roll, pitch, yaw. Strafe and drive are −1, 0 or 1. The next three are binary. Roll is an integer from −4 to 4. Pitch ranges from −25 to 80 degrees, yaw from −92.5 to 92.5. |

- Mask out absent rows, including in attention and losses. Their input and output are zero. A missing person **within** an active observation has a distance of 120. Active skater slots stay fixed. The individual view sorts other players by distance, so a label such as `rival1` can change identity.
- Each row has the current skater and puck. In that row, other bodies and sticks are delayed by three commands. The network can also see the other **current** rows of its own side. This is a shared team policy. The competing league entry still sees only its own row under the single-player rules.
- `decode` optionally rounds buttons and clamps angles. The runner rejects invalid outputs. For a categorical model, map classes back to button values before decoding. The skater controls all eight channels. The engine interpolates the stick between targets for 3, 4 and 3 ticks in turn. An assigned skater inherits no explicit house wrist override. Unassigned players and both goalies retain their original commands and wrist paths.
- Choose a style and a role from what the player can observe. Neither the final outcome nor the total recorded shift length is a feature. The remaining time is based on the scheduled cap.

**Working on blocked skaters?** [Try the original Relay 8 traffic predictors](TRAFFIC.md) on the same observations. They estimate what happens to a skater over the next 1.2 seconds of a route, including the risk of getting stuck by the net. The two networks and 37 proposals run offline with NumPy.

[Watch the two matched rushes](https://dalfan4puck.github.io/PHL-Brains/drive/escape.html) and [train a skating network with public replays](RECOVERY.md). The experiment includes recordings, a CPU example and the full CUDA training recipe.

## 3. Read actual training pairs

```python
from research.teamplay.replay import recorded, baseline, compare

play, duration, tape = recorded("s5-dev", leg=1, fetch=True)
x, y = baseline(play, duration, tape, side=0)
print(x.shape, y.shape)  # decisions × 4 × 152 and decisions × 4 × 8
print(compare(Line(), play, duration, tape, side=1))
```

Use 0 for red and 1 for blue. These are bot labels. The tape stores actual commands, which may have separate 100 Hz wrist paths in `tape["wrists"]`. A low error on the eight commands does not guarantee the same contacts. Use the [human replay archive](../../phl_brains/challenge/archive.py) to learn human motion. Split by game before taking windows. Keep G113–120 closed. Never use a target from the next decision to predict the current action.

## 4. Run both sides in Puck

On Windows, follow the [local CTU S5 setup](../../SANDBOX.md) with your own game and mod. The wiring test plays two 2-second shifts, once on each side. Every invocation needs a fresh output directory.

```sh
python -m research.teamplay.play local/probe --mode 4v1-g --seconds 2
```

Then call [play](play.py) from the same script as your controller.

```python
from research.teamplay.play import play

results = play("local/four-on-one", Line, mode="4v1-g", starts=("D01", "D02"), seconds=30)
print([r["teams"] for r in results])
```

The second factory defaults to the unchanged house. Pass `opponent=Line` for self play, or another factory for a challenger. Use `entry_only=True` to apply only the first row of each custom side. Both teams still observe the full lineup. Use `mode="5v5"` for four skaters and a goalie per side. Other [formats](../../phl_brains/ctu/drills.py) count skaters, with `-g` adding goalies. In solo trials the two controllers each take a turn as the only skater.

Each opening runs twice with controllers swapped. The initial physics states must match in each pair. The host saves `tape.npz` and checks the score and both clocks against it. `score.json` contains team and individual metrics, events, assigned slots, CTU checks and policy timing in milliseconds. Timing includes view preparation and both custom calls. `series.json` lists the pairs. Goal flags decide results. Report goals for and against with shots on target, completed transfers, controlled time and time in contact with the boards or net. Inspect the film of failures. The six development starts are small and frequently reused.

## What was checked

In B1692 with CTU S5 we ran eight 2-second legs on D01 across 4v1 with goalies, 1v4 with goalies, full lines and a single controlled skater in 5v5. A test controller sent distinct legal commands to the four slots. All 480 live decisions reproduced exactly from their recorded observations. Every assigned slot received the requested commands, each paired reset matched, and the existing score audit passed all 1,600 physics ticks. The [unit tests](../../tests/test_teamplay.py) also check masking, timing, role order, angle limits and untouched goalie paths.

This interface executes **trusted local Python**. Review code before using it. The research runner has no public upload path and cannot issue league results. Share numeric arrays, model source, hashes and commands. Keep native host directories, log files, credentials and licensed game content local.
