"""Ask the house player again on our recorded shifts and keep his own log of choices, for rows.py. NumPy and PyTorch, no game.

    python -m research.pass_moments.logs TAPES local/logs [--only NAME]        TAPES is a folder of packs as research/brain/house.py reads them

One file a shift: red and blue (n, 36: decision, seat, choice with 3 for a pass, ..., his forecast), first (the decision at which he starts to think) and
his (10, 12: the share of decisions in which the seat did what he said). The starts of the exams, D01 and D02, are left out.
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from research.brain import house


def ask(team, facts, tape):
    """What he would have done in every seat, and his logs."""
    play, first = house.opening(tape, facts["roles"], facts.get("start"), facts.get("mode"))
    said, _ = house.answers(team, tape, play, first)
    red, blue = (np.array(b.logs, float).reshape(-1, 36) for b in team.skating.benches)
    his = (np.abs(said[..., :8] - tape["commands"][:len(said), :, :8]).max(-1) < 1e-3).mean(0)
    return dict(red=red, blue=blue, first=first, his=his)


def main():
    p = ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("tapes", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--only", default="")
    a = p.parse_args()
    from phl_brains.ctu import cli, house as original
    cli.numerics()
    team = original.load()
    a.out.mkdir(parents=True, exist_ok=True)
    for name, facts, get in house.tapes(a.tapes):
        path = a.out / f"{name}.npz"
        if a.only not in name or path.exists() or facts.get("start") in house.CLEAN or "1v1" in name:
            continue
        log = ask(team, facts, get())
        np.savez_compressed(path, **log)
        print(name, facts.get("mode"), facts.get("start"), "his passes", [int((log[k][:, 2] == 3).sum()) for k in ("red", "blue")],
              "his seats", (log["his"] > .98).nonzero()[0].tolist(), flush=True)


if __name__ == "__main__":
    main()
