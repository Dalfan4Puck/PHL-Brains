"""Record real CTU play. No league or network access."""

import argparse
import json
from pathlib import Path

import torch

from phl_brains.ctu import openings
from research.teamplay.play import leg
from .player import factory


def start_list(names):
    """Take specific learning starts without reading any held-out matches."""
    from research.brain.openings import finished, stored
    from .lessons import training_start

    d = stored("learn")
    rows = {
        f"{line}-G{g:03d}-{t}": i
        for i, (line, g, t) in enumerate(zip(d["line"], d["game"], d["tick"], strict=True))
    }
    out = []
    for name in names:
        if name.startswith("D"):
            out.extend(openings.schedule([name], "1v1-g"))
        elif training_start(name) in rows:
            out.append(finished(rows[name], "learn"))
        else:
            raise ValueError(f"Unknown practice opening {name}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("brain", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--stride", type=Path)
    p.add_argument("--one-step", action="store_true")
    p.add_argument("--feedback", type=Path)
    p.add_argument("--starts", nargs="+", default=["1v1-G059-4842"])
    p.add_argument("--seconds", type=int, choices=range(1, 31), default=30)
    p.add_argument("--against", choices=("house", "self"), default="self")
    args = p.parse_args()
    torch.set_num_threads(1)
    lineup = start_list(args.starts)
    make = factory(args.brain, args.feedback, anticipate=not args.one_step, stride=args.stride)
    args.out.mkdir(parents=True, exist_ok=False)
    for i, opening in enumerate(lineup, 1):
        solo = opening.id.startswith("1v0-")
        for pair in ["solo"] if solo else ["both"] if args.against == "self" else ["blue", "red"]:
            red = make() if pair != "blue" else None
            blue = make() if pair not in ("red", "solo") else None
            folder = args.out / f"{i:02d}-{pair}"
            result = leg(folder, opening, args.seconds, red, blue)
            offers = [who.motor.offers if who else [] for who in (red, blue)]
            (folder / "windows.json").write_text(json.dumps(offers, indent=2), encoding="utf8")
            if args.stride:
                print("Changed feet", [x.stride.changes for x in (red, blue) if x])
            if args.feedback:
                progress = [
                    {
                        k: getattr(who.feedback, k)
                        for k in ("checks", "shot_checks", "adjusted", "cancelled", "intercepts")
                    }
                    if who
                    else {}
                    for who in (red, blue)
                ]
                (folder / "tracking.json").write_text(json.dumps(progress), encoding="utf8")
                print(progress)
            print(opening.id, pair, result["frames"], flush=True)
            for side, (team, windows) in enumerate(zip(result["teams"], offers)):
                print(
                    ("red", "blue")[side],
                    "possession",
                    team["controlTicks"] / 100,
                    "releases",
                    sum(a["fired"] for a in windows),
                    "shots",
                    team["shots"],
                    "on frame",
                    team["targets"],
                    "goals",
                    team["gf"],
                    flush=True,
                )


if __name__ == "__main__":
    main()
