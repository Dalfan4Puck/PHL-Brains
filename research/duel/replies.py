"""Capture all 49 branches of a close challenge on practice ice for an interactive review."""

import argparse
from pathlib import Path
import json
import numpy as np
import torch

from research.brain import openings
from . import run, pool, melee, practicefilm


@torch.inference_mode()
def record(args):
    from research.flight.local import open_ice

    team = run.Team(args.brain, args.wrist)
    q = pool.load(args.source, args.group)
    args.folder.mkdir(parents=True, exist_ok=False)
    for index in args.index:
        if index < 0 or index >= len(q["game"]):
            raise ValueError("Unknown opening")
        op = openings.built(q, index)
        seed = args.seed + index * 2
        stages = {}
        with open_ice(args.folder / ("ice-" + str(index))) as ice:
            r, status = melee.matrix(
                ice, op, team, str(args.player), seed, lambda i, sim: stages.update({i: sim})
            )
        print(index, status, flush=True)
        if not r:
            continue
        y = r["scores"]
        if op.focus != r["trigger"][0] or abs(y[0, :, 7] - y[-1, :, 7]).max() > 0.08:
            print("Wrong initial role or unstable control repeat", flush=True)
            continue
        side = "red" if op.focus == 0 else "blue"
        key = f"{index:04d}-{side}"
        dest = args.folder / key
        dest.mkdir()
        with (dest / "result.npz").open("xb") as f:
            np.savez_compressed(f, **r)
        meta = dict(
            key=key,
            kind=str(q["kind"][index]),
            seed=seed,
            source=int(q["game"][index]),
            frame=int(q["tick"][index]),
            clock=int(r["trigger"][1]),
            player=run.digest(args.player),
        )
        for cell in range(melee.N**2):
            practicefilm.cache(dest / str(cell), stages[cell], key, seed, cell, index)
        with (dest / "index.json").open("x", encoding="utf8") as f:
            json.dump(meta, f)
        print("Saved", key, "strips", y[:-1, 1, 1].sum(), "clearances", y[:-1, 1, 25].sum(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("brain", "wrist", "player", "source", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("index", type=int, nargs="+")
    p.add_argument("--group", choices=("learn", "angle"), default="angle")
    p.add_argument("--seed", type=int, default=911972)
    torch.set_num_threads(1)
    record(p.parse_args())
