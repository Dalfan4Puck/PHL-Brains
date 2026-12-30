"""Run one skater with one goalie or 1v1 on the same CTU starts."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import torch

from research.brain import apprentice, player
from research.response import deflections
from research.response.__main__ import loose, play

from . import NIGHT4
from .player import Catch


def main():
    arg = ArgumentParser(description=__doc__)
    arg.add_argument("mode", choices=["catch", "duel"])
    arg.add_argument("policy", choices=["raw", "soft", "mix"])
    arg.add_argument("--brain", type=Path, default=Path("local/response/night-4-brain.npz"))
    arg.add_argument("--weights", type=Path, default=Path("local/response"))
    arg.add_argument("--out", type=Path, required=True)
    arg.add_argument("--count", type=int, help="How many opening pairs, in the published order")
    arg.add_argument("--refit", action="store_true", help="Explicitly use your own local weights")
    args = arg.parse_args()
    torch.set_num_threads(1)
    if not args.refit and sha256(args.brain.read_bytes()).hexdigest() != NIGHT4:
        arg.error("Use the Night 4 weights, or explicitly select --refit")
    options = dict(seed=0, **apprentice.NIGHT)
    actor = (
        player.Player(args.brain, **options)
        if args.policy == "raw"
        else Catch(args.brain, args.weights, policy=args.policy, refit=args.refit, **options)
    )
    limit = 30 if args.mode == "catch" else len(loose()[:15])
    count = limit if args.count is None else args.count
    if not 1 <= count <= limit:
        arg.error(f"Choose between 1 and {limit} pairs")
    if args.mode == "catch":
        actor.goalies = deflections.Goalies("one")
        deflections.run(
            args.out, args.weights, "goalies-one-" + args.policy, count, args.brain, actor=actor
        )
        return
    args.out.mkdir(parents=True, exist_ok=False)
    for i, opening in enumerate(loose()[:count]):
        for name, slot in [("focus", opening.focus), ("other", 5 - opening.focus)]:
            actor.seed, actor.shifts = 950 + i, 0
            play(
                args.out / name / opening.id,
                args.weights,
                opening,
                ["red", "blue"][slot // 5],
                7,
                950 + i,
                "stored",
                args.policy,
                actor=actor,
            )


if __name__ == "__main__":
    main()
