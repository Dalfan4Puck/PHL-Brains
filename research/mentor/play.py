"""Compare full neural players in the unmodified 1v1 CTU practice runner."""

import argparse
from pathlib import Path
from hashlib import sha256

from research.response.__main__ import situations, loose, rushes, play

NIGHT3 = "fb1832c3a18d1c218560aa6cde111050a6fa1ce806e726191f0e87ed96550989"


def schedule(group):
    if group in ("fresh", "challenge", "replication", "comparison"):
        from .fresh import games, GROUPS

        for j, p in enumerate(games(group=group)):
            for folder, i in [("focus", p.focus), ("other", 5 - p.focus)]:
                yield p, GROUPS[group][1] + j, folder, i
        return
    early = loose()
    rush = rushes()
    omit = {p.id for p in early + rush}
    last = [p for p in situations() if p.id not in omit]
    assert (len(early), len(rush), len(last)) == (15, 9, 16)
    entries, seed = {"loose": (early, 950), "rush": (rush, 7160), "transfer": (last, 31001)}[group]
    for j, p in enumerate(entries):
        for folder, i in [("focus", p.focus), ("other", 5 - p.focus)]:
            yield p, seed + j, folder, i


class SoloLink:
    """Give Link the only skater for the entire reference run via LEVEL."""

    brain = None

    def begin(self, side, roles, history):
        self.seat = 5 * side

    def decide(self, *args):
        return self.seat, "link"


def run(args):
    from contextlib import nullcontext
    import torch
    from research.brain import player, apprentice, net

    torch.set_num_threads(1)
    assert sha256(args.brain.read_bytes()).hexdigest() == NIGHT3
    model = net.load(args.brain)

    def base(seed):
        return player.Player(model, seed=seed, style=apprentice.style("teacher"), **apprentice.NIGHT)

    for group in args.groups:
        for n, (p, seed, folder, slot) in enumerate(schedule(group)):
            home = args.output / group / folder / p.id
            if n % args.parts != args.shard or (home / "response.json").is_file():
                continue
            if (args.output / "stop").exists():
                return
            ctx = nullcontext()
            if args.link:
                from research.brain.level import line

                actor = SoloLink()
                ctx = line()
            elif args.student:
                from .student import Student

                actor = Student(base(seed), args.student)
            else:
                actor = base(seed)
            with ctx:
                play(
                    home,
                    args.brain.parent,
                    p,
                    "blue" if slot else "red",
                    7,
                    seed,
                    "teacher",
                    args.output.name,
                    actor=actor,
                )


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("brain", type=Path)
    a.add_argument("output", type=Path)
    mode = a.add_mutually_exclusive_group()
    mode.add_argument("--link", action="store_true")
    mode.add_argument("--student", type=Path)
    a.add_argument(
        "--groups",
        nargs="+",
        choices=["loose", "rush", "transfer", "fresh", "challenge", "replication", "comparison"],
        default=["loose", "rush"],
    )
    a.add_argument("--parts", type=int, default=1)
    a.add_argument("--shard", type=int, default=0)
    args = a.parse_args()
    if not 0 <= args.shard < args.parts:
        a.error("Invalid worker")
    run(args)


if __name__ == "__main__":
    main()
