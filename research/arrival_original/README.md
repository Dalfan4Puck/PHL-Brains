# Arrival · original wrist experiment

This branch freezes the 40-shift [wrist study](https://github.com/Dalfan4Puck/PHL-Brains/pull/35#issuecomment-8215347480) against the first skater at `75c5da3`. For reproducing one experiment only. The current team player has moved on.

Use the [first released weights](https://github.com/Dalfan4Puck/PHL-Brains/releases/tag/tonight-1). Download `tonight-1-brain.npz` and put it in `local/`. From this branch's root:

```python
from pathlib import Path
from research.arrival_original.reach_net import Arrival
from research.brain import player

def make(start):
    core = player.factory("local/tonight-1-brain.npz", hide=(start == "D01"))()
    return Arrival(core, Path("research/arrival_original/reach1.npz"))
```

Give each shift its own object. Call `reset()` exactly once at the beginning of that shift, including in a second rink. The CTU shift runner already makes this call. Then use `step(obs, roles)` at 30 Hz. The original player chooses the feet and roll and the learned head adjusts pitch and yaw only. Close-control and blade gap are available to the mixing gate. The angle head sees neither the current blade pose nor its last target. Every hand has the same weights.

The two reference checksums are SHA-256.

| File | Digest |
|---|---|
| tonight-1-brain.npz | `ab8b531379c0933da4ceda83b2e23e074ea611a7072f74c6e54ebe4c8ab1d15e` |
| reach1.npz | `c99b83490ae26b8aa1ce7530a4c2606a9897582c430a61f02135b3777fd9ba85` |

## Repeat in native CTU

With the local game installation already configured, unpack the original result and tape archives so `original-exam` has each shift JSON and its folder with score.json and tape.npz. Run the following from the root.

```sh
python -m research.arrival_original.play_d local/tonight-1-brain.npz local/original-exam local/arrival-exam --weights research/arrival_original/reach1.npz
```

Omit the weights and choose another output folder to replay the control arm. The runner checks the opening state, roster, mode and initial foot and grip choices. Read [the approach definition](https://github.com/Dalfan4Puck/PHL-Brains/tree/05dfdb0/research/loose_puck) when recounting. Compare both pickups per minute and pickups per approach. A skater can make fewer approaches after a change.
