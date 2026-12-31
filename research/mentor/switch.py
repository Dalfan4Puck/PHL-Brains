"""Change only the readout at a selected observation, with full feedback afterward.

This is a diagnosis of one play. No controller used in the comparison has a
clock-based substitution. Both teams and goalies react to the new state.
"""

from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import numpy as np
from phl_brains.ctu.protocol import timing
from .play import NIGHT3, schedule

SITUATION = "1v1-G051-13874"
CHANGE = 100


def verify(before, after, when=CHANGE):
    start = sum(timing(i) for i in range(when))
    assert start == 333
    for k in ("ticks", "wrists", "commands", "b", "f", "extra", "spin"):
        end = {"ticks": start, "wrists": start, "commands": when}.get(k, when + 1)
        if before[k][:end].tobytes() != after[k][:end].tobytes():
            raise ValueError(f"Different prefix in {k}")
    x = before["commands"][when]
    y = after["commands"][when]
    same = np.ones(x.shape, bool)
    same[0, 6:8] = False
    if not np.array_equal(x[same], y[same]) or not np.allclose(
        y[0, 6:8], [30.54967, 39.64066], atol=0.0002
    ):
        raise ValueError("Unexpected intervention")
    if not np.array_equal(
        before["wrists"][start : start + timing(when)], after["wrists"][start : start + timing(when)]
    ):
        raise ValueError("Other substeps changed")
    return x[0, 6:8], y[0, 6:8]


def trial(brain, original, edit, dest, mode):
    import torch
    from research.brain import player, apprentice, net
    from research.response.__main__ import play
    from .student import load, Student
    from .weightedit import THIRD

    class Switch(Student):
        def reset(self):
            super().reset()
            self.i = 0

        def step(self, obs, roles):
            new = self.i == CHANGE or (mode == "stay" and self.i > CHANGE)
            self.motor.model = revised if new else frozen
            self.i += 1
            return super().step(obs, roles)

    if (
        sha256(brain.read_bytes()).hexdigest() != NIGHT3
        or sha256(original.read_bytes()).hexdigest() != THIRD
    ):
        raise ValueError("Need Night and student 3")
    torch.set_num_threads(1)
    op, seed, seat, slot = next(z for z in schedule("challenge") if z[0].id == SITUATION and z[3] == 0)
    frozen, mu, sd, n = load(original)
    revised = load(edit)[0]
    for k, v in frozen.state_dict().items():
        mask = v != revised.state_dict()[k]
        if k == "motor.2.weight":
            mask[1:3] = False
        if mask.any():
            raise ValueError("Only pitch and yaw rows may change")
    base = player.Player(
        net.load(brain), seed=seed, style=apprentice.style("teacher"), **apprentice.NIGHT
    )
    actor = Switch(base, (frozen, mu, sd, n))
    actor.i = 0
    target = dest / mode / "challenge" / seat / op.id
    play(target, brain.parent, op, "red", 7, seed, "teacher", mode, actor=actor)
    return target


if __name__ == "__main__":
    a = ArgumentParser(description=__doc__)
    for name in ["brain", "original", "edit", "packet", "dest"]:
        a.add_argument(name, type=Path)
    a.add_argument("mode", choices=["once", "stay"])
    args = a.parse_args()
    _, _, seat, _ = next(z for z in schedule("challenge") if z[0].id == SITUATION and z[3] == 0)
    source = args.packet / "learner3" / "challenge" / seat / SITUATION / "tape.npz"
    target = trial(args.brain, args.original, args.edit, args.dest, args.mode)
    with np.load(source, allow_pickle=False) as x, np.load(target / "tape.npz", allow_pickle=False) as y:
        print(verify(x, y))
