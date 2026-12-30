"""Test whether the trained brain uses measured blade error. Run locally in CTU."""
from argparse import ArgumentParser
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import apprentice, net, player
from ..response import compare, deflections
from ..response.__main__ import loose, play


def zero(obs):
    return obs.new_zeros((len(obs), 16))


def compare_shifts(root):
    delta = []
    for seat in ("focus", "other"):
        a, b = [compare.series(root / name / seat) for name in ("muted", "feedback")]
        delta.extend(compare.paired(a, b).values())
        for name, result in (("muted", a), ("feedback", b)):
            totals = compare.total(result)
            print(seat, name, len(result), {k: totals[k] for k in (
                "controlledHitShift", "heldFromHitShift", "moving", "control", "back",
                "faceChanges", "jumps", "shots", "targets", "gf", "ga"
            )})
    print("Change in moving seconds", sum(delta) / 100, "ahead", sum(x > 0 for x in delta),
          "behind", sum(x < 0 for x in delta), "tied", delta.count(0))


def run(out, weights, brain, test, count):
    torch.set_num_threads(1)
    actor = player.Player(brain, seed=0, **apprentice.NIGHT)
    if not actor.brain.feedback:
        raise ValueError("Use a brain trained with --blade-gap")
    print("One checkpoint for both arms", sha256(brain.read_bytes()).hexdigest())
    out.mkdir(exist_ok=False, parents=True)
    for name in ("muted", "feedback"):
        # The old camera and all other sensors stay intact. Scope this to a
        # single-process diagnostic, never replace the function in a server.
        context = patch.object(net, "blade_gap", zero) if name == "muted" else nullcontext()
        with context:
            if test == "deflections":
                deflections.run(out / name, weights, "goalies-one", count, brain)
                continue
            for i, op in enumerate(loose()[:count]):
                for seat, slot in (("focus", op.focus), ("other", 5 - op.focus)):
                    actor.seed = 950 + i
                    actor.shifts = 0
                    play(out / name / seat / op.id, weights, op,
                         "red" if slot == 0 else "blue", 7, actor.seed, "stored", name, actor=actor)
    if test == "duels":
        compare_shifts(out)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("test", choices=["deflections", "duels"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--brain", default=Path("local/response/last-arm.npz"), type=Path)
    p.add_argument("--weights", default=Path("local/response"), type=Path)
    p.add_argument("--count", type=int)
    a = p.parse_args()
    limit = 30 if a.test == "deflections" else 15
    n = a.count if a.count is not None else limit
    if n < 1 or n > limit:
        p.error(f"Expected 1 to {limit} starts")
    run(a.out, a.weights, a.brain, a.test, n)


if __name__ == "__main__":
    main()
