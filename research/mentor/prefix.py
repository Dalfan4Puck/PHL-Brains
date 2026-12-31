"""Replay the one discordant student pair without letting either network change the inputs."""

from pathlib import Path
from hashlib import sha256
import json
import argparse
import numpy as np
from phl_brains.ctu.protocol import timing
from research.flight.local import open_ice
from .play import schedule
from .rewind import simulate


def different(a, b):
    diff = np.flatnonzero((a.view("uint32") != b.view("uint32")).reshape(len(a), -1).any(-1))
    return int(diff[0]) if len(diff) else None


def replay(root, dest):
    op, _, seat, _ = next(
        q for q in schedule("replication") if q[0].id == "1v1-G103-19102" and q[3] == 0
    )
    inputs = []
    for name in ["learner3", "learner5"]:
        with np.load(root / name / "replication" / seat / op.id / "tape.npz", allow_pickle=False) as z:
            inputs.append(dict(z))
    a, b = inputs
    n = 40
    end = sum(timing(i) for i in range(n))
    if (
        end != 133
        or different(a["commands"], b["commands"]) != n
        or different(a["ticks"], b["ticks"]) != 131
    ):
        raise ValueError("Unexpected comparison")
    if a["wrists"].tobytes() != b["wrists"].tobytes():
        raise ValueError("Different wrist paths")
    cmd = a["commands"][:n]
    wrist = a["wrists"][:end]
    dest.mkdir(parents=True, exist_ok=False)
    recordings = {
        name: t["ticks"][:end] for name, t in zip(["learner3", "learner5"], inputs, strict=True)
    }
    for j in (1, 2):
        with open_ice(dest / f"instance{j}") as ice:
            _, _, _, ticks = simulate(ice, op, a, cmd, n, 0)
        recordings[f"reset{j}"] = ticks
    notes = {}
    for name, r in recordings.items():
        notes[name] = dict(
            sha256=sha256(r.tobytes()).hexdigest(),
            differences={k: different(r, m) for k, m in recordings.items()},
        )
        print(name, notes[name]["differences"], flush=True)
    with (dest / "prefix.npz").open("xb") as f:
        np.savez_compressed(f, commands=cmd, wrists=wrist, **recordings)
    (dest / "prefix.json").write_text(json.dumps(notes, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    replay(a.packet, a.dest)
