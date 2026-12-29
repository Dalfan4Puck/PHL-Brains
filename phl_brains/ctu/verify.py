"""Check exported inference on real observations without loading any game code."""

from pathlib import Path

import numpy as np
import torch

from . import assets
from .openings import DEV, schedule
from .protocol import Frame, timing

REFERENCE = "92b148ba9e8dda8056d9bb5894c959658cdbf950787af1003569e1d076b673cb"


def compare(actual, expected, label):
    if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=0.0, atol=1e-4):
        raise ValueError(f"House command mismatch at {label}. Check CPU dependencies and source.")
    return float(np.max(np.abs(actual - expected)))


@torch.inference_mode()
def verify(team, full=False):
    file = Path(__file__).with_name("reference.npz")
    assets.require(file, REFERENCE)
    with np.load(file, allow_pickle=False) as blob:
        ref = dict(blob)
    total = targets = start = 0
    peak = 0.0
    for p, end in zip(schedule(DEV), ref["ends"], strict=True):
        team.skating.assign(1)
        team.begin(p)
        for t, i in enumerate(range(start, int(end) if full else start + 12)):
            frame = Frame(*(ref[k][i].copy() for k in ("f", "spin", "b", "extra")))
            command = team.step(frame)
            wrist = team.skating.wrists(frame, t, command)
            actual = np.zeros((10, 4, 4), "f")
            for actor, pose in wrist.items():
                if pose.shape != (timing(t), 3):
                    raise ValueError("Invalid substep pose")
                actual[actor, : len(pose), 0] = 1.0
                actual[actor, : len(pose), 1:] = pose
                targets += len(pose)
            peak = max(
                peak,
                compare(command, ref["commands"][i], f"{p.id}/{t}"),
                compare(actual, ref["wrists"][i], f"{p.id}/{t} wrist"),
            )
            total += 1
        if set(team.guards) != {4, 9}:
            raise ValueError("Missing keeper")
        start = int(end)
    print(
        f"House verified on {total:,} frames, {total * 10:,} player commands, "
        f"{targets:,} wrist targets. Max absolute difference {peak:.7g}."
    )
    return dict(frames=total, targets=targets, maxError=peak)
