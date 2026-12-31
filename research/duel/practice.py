"""Collect training shifts on both sides of a challenge. Never use this for scoring."""

from pathlib import Path
from contextlib import ExitStack
import argparse
import time
import numpy as np
import torch
from research.mentor import collect, opposed
from research.flight.local import open_ice
from research.brain import openings
from research.brain.level import Guest
from . import pool, run


class Capture:
    """Save the physical starting state of each practice decision for offline branching."""

    def __init__(self, ice):
        self.ice = ice
        self.frames = []

    def begin(self, *args, **kwargs):
        self.current = self.ice.begin(*args, **kwargs)
        return self.current

    def interval(self, *args, **kwargs):
        self.frames.append(self.current)
        self.current, t = self.ice.interval(*args, **kwargs)
        return self.current, t

    def recorded(self):
        return dict(
            rig=np.stack([s.b for s in self.frames]),
            disk=np.stack([s.f for s in self.frames]),
            aim=np.stack([s.extra[:, :2] for s in self.frames]),
        )


def play(a):
    torch.set_num_threads(1)
    if not 0 <= a.shard < a.parts:
        raise ValueError("Bad shard")
    d = pool.load(a.source, "learn")
    team = run.Team(a.brain, a.wrist)
    voices = [Guest("link"), Guest("link")]
    start = time.monotonic()
    ids = np.arange(len(d["game"]))[a.start : a.start + a.count][a.shard :: a.parts]
    folder = a.dest / f"ice-{a.version}-{a.shard}"
    folder.mkdir(parents=True, exist_ok=a.resume)

    # Reuse ice in training. Scored opponents use a fresh host and both active goalies.
    def fresh(stack):
        n = len(list(folder.glob("session-*")))
        return stack.enter_context(open_ice(folder / f"session-{n}"))

    with ExitStack() as stack, torch.inference_mode():
        ice = fresh(stack)
        for k in range(0, len(ids), 12):
            if (a.dest / "stop").exists():
                break
            file = folder / f"link-{k:04d}.npz"
            if a.resume and file.is_file():
                continue
            rows = []
            recording = Capture(ice) if a.rig else ice
            for ix in ids[k : k + 12]:
                op = openings.built(d, ix)
                slots = [a.attack, a.defense[ix % len(a.defense)]]
                actors = [
                    team.new(slots[s ^ (op.focus // 5)], int(a.seed + 2 * ix + s)) for s in range(2)
                ]
                for actor in actors:
                    actor.reset()
                key = [(int(d["game"][ix]), int(d["tick"][ix]), i) for i in (0, 5)]
                mark = len(recording.frames) if a.rig else 0
                try:
                    rows += opposed.play(recording, op, voices, key, actors, 3)
                except FloatingPointError as err:
                    if "Invalid team view" not in str(err):
                        raise
                    if a.rig:
                        del recording.frames[mark:]
                    print("invalid practice state", op.id, flush=True)
                    (folder / f"invalid-{ix}.txt").write_text(op.id + "\n")
                    stack.close()
                    ice = fresh(stack)
                    if a.rig:
                        recording.ice = ice
                    else:
                        recording = ice
            if not rows:
                raise ValueError("No usable practice clips")
            batch = collect.pack(rows)
            if a.rig:
                batch.update(recording.recorded())
                if len(batch["rig"]) * 2 != len(batch["obs"]):
                    raise ValueError("Lost frame")
            with file.with_suffix(".tmp").open("xb") as f:
                np.savez_compressed(f, **batch)
            file.with_suffix(".tmp").rename(file)
            print(
                k + len(rows) // 2,
                len(ids),
                round(time.monotonic() - start, 1),
                batch["trace"].sum(0),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for attr in ("source", "brain", "wrist", "dest"):
        p.add_argument(attr, type=Path)
    p.add_argument("defense", nargs="+")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--rig", action="store_true")
    p.add_argument("--attack", default="six")
    p.add_argument("--count", type=int, default=432)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--seed", type=int, default=16868)
    p.add_argument("--version", type=int, default=17)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    play(p.parse_args())
