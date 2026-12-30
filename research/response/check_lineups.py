"""Verify that the empty-ice correction leaves the same skater unchanged on a populated roster."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from research.teamplay.play import leg
from .__main__ import situations
from .deflections import controller


def main():
    import torch

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--brain", type=Path, required=True)
    parser.add_argument("--correction", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    for k, mode in enumerate(("1v1", "2v2", "3v3", "4v3", "5v5")):
        opening = situations(mode)[0]
        total = []
        for i, path in enumerate((None, args.correction)):
            actor = controller(Path("local/response"), "standalone", args.brain, path)
            actor.seed = 195914+k
            actor.shifts = 0
            dest = args.out / f"{mode}-{i}"
            result = leg(dest, opening, 6, red=actor)
            with np.load(dest / "tape.npz", allow_pickle=False) as q:
                total.append([q[key] for key in ("commands", "ticks", "b", "f")])
        diff = [float(np.max(np.abs(x-y))) for x, y in zip(*total, strict=True)]
        print(mode, opening.id, len(total[0][1]), [s["gf"] for s in result["teams"]], diff, flush=True)
        if diff[0] or max(diff) > 1e-4:
            raise ValueError("Difference in populated game")


if __name__ == "__main__":
    main()
