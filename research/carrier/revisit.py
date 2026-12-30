"""Revisit a reported miss, preserving identical native play until the chosen instant.

An exploratory intervention for debugging, never for match scores or for training.
"""

from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np
from phl_brains.ctu import openings
from phl_brains.ctu.protocol import timing
from research.teamplay.play import leg
from .player import factory


def fork(brain, weights, original, out, at, side):
    import torch

    torch.set_num_threads(1)
    result = json.loads((original / "score.json").read_bytes())
    if result["mode"] != "1v1-g" or result["controlled"] != [0, 5]:
        raise ValueError("Use a two-Carrier 1v1 recording")
    if result["start"] not in openings.DEV or not 1 <= at < result["frames"]:
        raise ValueError("Check the shift and decision number")
    make = factory(brain, weights, anticipate=False)
    agents = (make(), make())
    opening = openings.schedule([result["start"]], "1v1-g")[0]

    def record(t, k, *_):
        # This callback runs after an action. The motor never receives the branch time.
        if t + 1 == at and k == side:
            agents[k].feedback.anticipate = True

    report = leg(out, opening, result["duration"] // 30, *agents, record=record)
    cut = sum(timing(k) for k in range(at))
    with (
        np.load(original / "tape.npz", allow_pickle=False) as a,
        np.load(out / "tape.npz", allow_pickle=False) as b,
    ):
        for field, count in [("commands", at), ("wrists", cut), ("ticks", cut), ("b", at + 1), ("f", at + 1)]:
            if not np.array_equal(a[field][:count], b[field][:count]):
                raise ValueError("The prefix changed, reject this comparison: " + field)
        n = min(report["frames"], result["frames"])
        changed = np.flatnonzero(np.any(a["commands"][:n] != b["commands"][:n], axis=(1, 2)))
        note = dict(
            type="development intervention only",
            prefixTicks=cut,
            side=side,
            firstChange=int(changed[0]) if len(changed) else None,
        )
    (out / "intervention.json").write_text(json.dumps(note, indent=2), encoding="utf-8")
    print(note, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("brain", "weights", "original", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--at", type=int, required=True, help="First 30 Hz decision with anticipation")
    p.add_argument("--side", type=int, choices=[0, 1], required=True)
    a = p.parse_args()
    fork(a.brain, a.weights, a.original, a.out, a.at, a.side)
