# Train a practice rink from physical matches

[Download the 100 Hz development tapes](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-practice-v1). These are **recorded responses** from 1v1 with both keepers, generated on B1692 with CTU S5. Use them to test a simulator, study the blade and train on the consequences of actions. An edited action needs a new simulation. The recorded future belongs to the original action.

## Start on Linux, macOS or Windows

Install NumPy (tested with 2.3.5 and Python 3.13) in your checkout. No Puck, Steam, .NET, GPU or PyTorch required to read and audit these tapes.

```sh
python -m examples.rink team-1v1-g --fetch --audit
python -m examples.rink all --fetch --audit
```

The first command is enough to get going. The second downloads the remaining packs. Together they use 119,298,492 bytes and contain 172,788 physics ticks. The loader retries an interrupted transfer once and hashes each ZIP before use. Rerun the command to reuse verified downloads. Copy a downloaded ZIP unopened to `local/rink/` to work offline. Omit `--fetch` to avoid any network use.

| Pack | Candidate | Opponent | Physical ticks |
|:--|:--|:--|--:|
| team-1v1-g | Edge | Rush | 34,567 |
| gather-1v1 | Gather | Rush | 32,320 |
| pickup-duel | Gather | Gather | 34,814 |
| route-gather | Route | Gather | 35,087 |
| route-duel | Route | Route | 36,000 |

All five packs are **development only**. Each has D01–D06 with both color assignments. Compare the first and second skaters in the same scene. Keep an opening and its swap together when splitting. Some swaps with identical brains follow the same path. Sixty legs are only six distinct starts. Use D01–D04 for fitting. D05–D06 are reserved for checks, in every pack and both colors. A public test or a new opponent needs fresh data.

```python
from examples.rink import readings
from phl_brains.ctu.geometry import blade
from phl_brains.ctu.score import custody, samples
from phl_brains.ctu.protocol import Frame

for j, result, tape in readings("team-1v1-g"):
    frames = [Frame(*v) for v in zip(*(tape[k] for k in ("f","spin","b","extra")), strict=True)]
    state, events = samples(frames, tape["ticks"])
    puck = tape["ticks"][:, 4:10]
    tip, velocity = blade(state)
    owner = custody(puck, state, events)
    a = 0 if j % 2 else 5
    print(j, result["start"], (owner == a).sum() / 100, "s in contact control")
```

The [split manifest](rink.csv) identifies the start, the candidate’s color, both named brains and their canonical digests, the initial state digest and `check`. The loader adds the same fields to the result. `house_seed=43` initializes the Python, NumPy and Torch generators. There is no separate per-leg game seed. Start from the supplied pose and spin. Engines can drift between runs.

## Array guide

All arrays are float32 numeric values. Distances are metres, time is seconds, linear velocities are m/s, angular velocities rad/s, quaternions xyzw. Team one attacks +Z. Player slots 0 and 5 are forwards, 4 and 9 keepers. Other slots are inactive. Each pack contains `leg-01.npz` through `leg-12.npz`. The corresponding [public records](../progress/runs) have outcomes, shift events, anonymous player slots and brain digests.

- `commands[N,10,12]` holds the controls applied at 30 Hz. First eight are strafe, drive, sprint, pivot, brake, blade notch, pitch and yaw. The last four are goalie channels. The exact input seen during a 100 Hz step can be interpolated.
- `wrists[M,10,4]` gives a mask, roll, pitch and yaw. Use its last three columns only when the mask is 1. Otherwise the ordinary decision applies.
- `f, spin, b, extra` are the initial state followed by N measured decision endpoints. Commands at index t follow state t. Never train a policy with the next state or its events as inputs. Keep opponents and teammates delayed per [the skater interface](../phl_brains/ctu/skater.py).
- `ticks[M,623]` contains the 100 Hz steps **after** each action. Decisions alternate 3, 4, 3 steps. Read the puck at 4–9, position then velocity. Index 11 is goal sign. Puck rotation and angular velocity occupy 12–18. Reshape `ticks[:,19:619]` to `(-1,10,60)`. Its first 48 channels are body and stick state. Last 12 are extra inputs and events. Use [samples](../phl_brains/ctu/score.py) to difference event counters inside each decision. Channels 619–622 are auxiliary collision flags.
- Per actor, columns 0–3 are team, hand, keeper, fallen. 4–16 are the body rigid pose and velocities. 17–21 report stamina, movement speed, sprint, slide and brake. 22–34 are stick pose and velocities. 35–37 are roll and movement axes. 42–45 are keeper pad controls and states. 46–47 are stick entry and exit counters. 48–49 are the measured aim (pitch and yaw in degrees). 50–57 are blade touch, impulse, wall, net, back face, fore face, body and pad. 58–59 are face alignment and laterality.
- The engine, game content, server configuration, logs and private league submissions are excluded. Use these derived practice trajectories to train and test Puck bots. Credit the [project](../guide/credits.md) and identify the pack and split you used.

[Public room](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) · [Stick calibration](stick/README.md) · [Run exact matches](../SANDBOX.md)
