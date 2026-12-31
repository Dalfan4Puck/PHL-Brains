"""Repeat the Student 6 loose-puck comparison against the house opponent."""

import argparse
import json
from pathlib import Path
import torch
from research.mentor.play import schedule
from research.response.__main__ import play
from .run import Team, digest


def repeat(a):
    torch.set_num_threads(1)
    if not 0 <= a.shard < a.parts:
        raise ValueError("Invalid worker number")
    team = Team(a.brain, a.wrist)
    identity = digest(a.player)
    for n, (op, seed, folder, slot) in enumerate(schedule("comparison")):
        if n % a.parts != a.shard:
            continue
        if (a.output / "stop").exists():
            return
        room = a.output / "comparison" / folder / op.id
        log = room / "response.json"
        if log.exists():
            old = json.loads(log.read_bytes())
            if not (
                old["variant"] == identity
                and old["seed"] == seed
                and old["opening"] == op.id
                and old["side"] == ("blue" if slot else "red")
                and old["seconds"] == 7
            ):
                raise ValueError("Wrong cached shift")
            continue
        if room.exists():
            raise FileExistsError(room)
        for attempt in range(3):
            try:
                play(
                    room,
                    a.brain.parent,
                    op,
                    "blue" if slot else "red",
                    7,
                    seed,
                    "teacher",
                    identity,
                    actor=team.new(str(a.player), seed),
                )
                break
            except RuntimeError as err:
                if (
                    not str(err).startswith("Offline host failed to start.")
                    or attempt == 2
                    or (room.is_dir() and any(room.iterdir()))
                ):
                    raise
                if room.is_dir():
                    room.rename(room.with_name(room.name + f".empty-{attempt}"))
                print("Retry empty host", op.id, slot, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("brain", "wrist", "player", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    repeat(p.parse_args())
