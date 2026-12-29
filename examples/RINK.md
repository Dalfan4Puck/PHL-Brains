# Train a practice rink from physical matches

[Try one skater with a second brain on the stick](HANDOFF.md). Check the switch in a recording or compare both controllers together on practice ice.

[Download the 100 Hz development tapes](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-practice-v1). These are **recorded responses** from 1v1 with both keepers, generated on B1692 with CTU S5. Use them to test a simulator, study the blade and train on the consequences of actions. An edited action needs a new simulation. The recorded future belongs to the original action.

## Start on Linux, macOS or Windows

Install NumPy (tested with 2.3.5 and Python 3.13) in your checkout. No Puck, Steam, .NET, GPU or PyTorch required to read and audit these tapes.

```sh
python -m examples.rink team-1v1-g --fetch --audit
python -m examples.rink all --fetch --audit
```

The first command is enough to get going. The second downloads the remaining packs. Together they use 214,748,567 bytes and contain 311,105 physics ticks. The loader retries an interrupted transfer once and hashes each ZIP before use. Rerun the command to reuse verified downloads. Copy a downloaded ZIP unopened to `local/rink/` to work offline. Omit `--fetch` to avoid any network use.

| Pack | Candidate | Opponent | Physical ticks |
|:--|:--|:--|--:|
| team-1v1-g | Edge | Rush | 34,567 |
| gather-1v1 | Gather | Rush | 32,320 |
| pickup-duel | Gather | Gather | 34,814 |
| route-gather | Route | Gather | 35,087 |
| route-duel | Route | Route | 36,000 |
| bend-gather | Bend | Gather | 34,430 |
| advance-gather | Advance | Gather | 34,283 |
| tempo-gather | Tempo | Gather | 36,000 |
| patient-gather | Patient | Gather | 33,604 |

All nine packs are **development only**. Each has D01–D06 with both color assignments. Compare the first and second skaters in the same scene. Keep an opening and its swap together when splitting. Some swaps with identical brains follow the same path. These 108 legs are only six distinct starts. Use D01–D04 for fitting. D05–D06 are reserved for checks, in every pack and both colors. A public test or a new opponent needs fresh data.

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

## Team play and an extra 1v1 comparison

Use the [house decision table](BENCH.md) to see who called for a pass, which teammate was open and whether either entry changed its wrist in the next 12 commands. You can also reconstruct the bench on a recorded shift with CPU PyTorch.

The [second release](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/ctu-lines-v1) adds **108 shifts** across nine packs. Use it to see what happens to the same opening with a different forward, including skating and shooting by house teammates. [Split by start](lines.csv). As above, use only D01–D04 to fit. D05 and D06 go together with their color swaps in the check set. The extra recordings use the same six starts.

```sh
python -m examples.rink lines-full s5-dev --fetch --audit
python -m examples.rink lines --fetch --audit
python -m examples.mouse lines --rollout
```

| Pack | Format | Forward | Opponent | Physics ticks |
|:--|:--|:--|:--|--:|
| team-2v2-g | 2v2 with goalies | Edge | Rush | 31,543 |
| stride-2v2 | 2v2 with goalies | Stride | Rush | 31,543 |
| lines-rush | 2v2 with goalies | Gather Lines | Rush | 34,217 |
| cradle-lines | 2v2 with goalies | Cradle Lines | Rush | 34,217 |
| s5-dev | 5v5 | Edge | Rush | 34,736 |
| stride-dev | 5v5 | Stride | Rush | 34,736 |
| lines-full | 5v5 | Gather Lines | Rush | 36,000 |
| cradle-full | 5v5 | Cradle Lines | Rush | 36,000 |
| cradle-gather | 1v1 with goalies | Cradle | Gather | 36,000 |

The group called `all` keeps the original nine packs for existing scripts. The group called `lines` downloads 378,459,325 bytes with 308,992 physics ticks. To iterate across both from Python, use `for name in rink.MATCHES` after `from examples import rink`. Check the leg’s `roles` array before counting players or assigning teammates. Slot 0 is red’s custom forward and 5 is blue’s. The contender swaps color each leg. There are no T-series test shifts in these training packs.

## Reproduce mouse and wheel inputs without the engine

```sh
python -m examples.mouse gather-1v1 --fetch --rollout
python -m examples.mouse all --fetch --rollout
```

The [decoder](mouse.py) starts with the observed launch aim and roll. It reads only `commands` and `wrists` after that. On all 18 packs (216 shifts, 3,592,260 active player ticks including keepers), these inputs matched all three columns of the 100 Hz report exactly with NumPy 2.3.5 on the recording machine. Without `--rollout`, it restarts each decision from the measured aim. Comparing the two modes can help identify drift. This checks input reconstruction on recordings. Stick motion, player collisions, contact impulses and goals still require a physics model.

```python
from examples import rink, mouse

leg, meta, tape = next(x for x in rink.readings("gather-1v1") if x[0] == 6)
request = mouse.decode(tape, rollout=True)
print(meta["red"], request[:3, 0])  # 3 physics ticks, red forward, roll / pitch / yaw
```

The [launch](../phl_brains/ctu/protocol.py) estimates an angle from the current blade. For tape playback start at `extra[0,slot,:2]` and `b[0,slot,35]`. During an ordinary interval of n ticks, aim for 1/n through n/n of the line from the initial aim to the new command. A [wrist override](../phl_brains/ctu/host/Timing.cs) sets the requested angle for its tick instead. Round the **change** from the latest aim to tenths of a degree, ties to even. The [wheel](../phl_brains/ctu/host/Lineup.cs) can move at most one step per physics tick. Use float32 throughout. The host separately passes qualifying aim changes through [input compression](../phl_brains/ctu/host/Rink.cs) and stick controllers. The decoder stops at the measured aim before that processing.

In the [Rush example and experiments](https://github.com/Dalfan4Puck/PHL-Brains/issues/1#issuecomment-8178341834), holding the original aim for the first decision instead of moving it changed the first puck speed by less than 0.001 m/s. Switching that one decision cannot explain a 0.4 m/s mismatch. Check initial blade velocity and backhand contact next.

## Array guide

All arrays are float32 numeric values. Distances are metres, time is seconds, linear velocities are m/s, angular velocities rad/s, quaternions xyzw. Team one attacks +Z. Player slots 0 and 5 are forwards, 4 and 9 keepers. Other slots are inactive. Each pack contains `leg-01.npz` through `leg-12.npz`. The corresponding [public records](../progress/runs) have outcomes, shift events, anonymous player slots and brain digests.

- `commands[N,10,12]` holds the controls applied at 30 Hz. First eight are strafe, drive, sprint, pivot, brake, blade notch, pitch and yaw. The last four are goalie channels. The exact input seen during a 100 Hz step can be interpolated.
- `wrists[M,10,4]` gives a mask, roll, pitch and yaw. Use its last three columns only when the mask is 1. Otherwise the ordinary decision applies.
- `f, spin, b, extra` are the initial state followed by N measured decision endpoints. Commands at index t follow state t. Never train a policy with the next state or its events as inputs. Keep opponents and teammates delayed per [the skater interface](../phl_brains/ctu/skater.py).
- `ticks[M,623]` contains the 100 Hz steps **after** each action. Decisions alternate 3, 4, 3 steps. Read the puck at 4–9, position then velocity. Index 11 is goal sign. Puck rotation and angular velocity occupy 12–18. Reshape `ticks[:,19:619]` to `(-1,10,60)`. Its first 48 channels are body and stick state. Last 12 are extra inputs and events. Use [samples](../phl_brains/ctu/score.py) to difference event counters inside each decision. Channels 619–622 are auxiliary collision flags.
- Per actor, columns 0–3 are team, hand, keeper, fallen. 4–16 are the body rigid pose and velocities. 17–21 report stamina, movement speed, sprint, slide and brake. 22–34 are stick pose and velocities. 35–37 are roll and movement axes. 42–45 are keeper pad controls and states. 46–47 are stick entry and exit counters. 48–49 are the measured aim (pitch and yaw in degrees). 50–57 are blade touch, impulse, wall, net, back face, fore face, body and pad. 58–59 are face alignment and laterality.
- The engine, game content, server configuration, logs and private league submissions are excluded. Use these derived practice trajectories to train and test Puck bots. Credit the [project](../guide/credits.md) and identify the pack and split you used.

[Public room](https://github.com/Dalfan4Puck/PHL-Brains/issues/1) · [Stick calibration](stick/README.md) · [Test a shot decision](STRIKES.md) · [Run exact matches](../SANDBOX.md)
