"""Arm e of hands.py: Read carries the puck, and our imagining shooter makes him offers. The brain of night 2, Read and the starts are those of arm d in DUET-2.

    python -m research.brain.offers local/offers-1 --weights local/response --brain local/night-2-brain.npz       # in the real game (Windows), 50 starts, about 40 minutes
    python -m research.brain.hands table local/duet-2 local/offers-1                                             # against arm d, which has played them already
    python -m research.brain.offers local/smoke --starts 2 --seconds 3 --no-game                                 # in our pond, only to see that it runs

In every decision in which Read looks after the puck and is in no swing of his own, shooter.Offers is asked for that one man. It says None, and Read goes on as if nobody had asked. Or it
gives a whole swing, and its twelve decisions are played as they are (research/response/PRACTICE.md). It vetoes no swing of Read. It asks the house player's launch model while it plays, a
picture of the world and no command.

Each mark says in `began` when he began, who, how many points the launch model gave and which swing of the book it was. After a stop the same line goes on."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import exam, hands, shooter


def signature():
    """The fingerprint of everything that plays beside the brain: Read with his weights (duet.signature), the shooter's code and its numbers."""
    from research.response import duet
    code = Path(shooter.__file__).read_text(encoding="utf8").encode()
    return sha256(f"{duet.signature()} {sha256(code).hexdigest()} {exam.sha(shooter.FILE)}".encode()).hexdigest()


def team(weights, brain):
    """(name, leg) for hands.play, as research.response.duet.rule makes them for arm d."""
    from research.response import duet, team as read
    from research.teamplay import play as stage
    from .apprentice import pond_leg
    make = read.training_factory(weights, read.verified_brain(brain), shooter_factory=shooter.Offers)

    def leg(where, opening, side, seconds, game, seed):
        line = make(seed=seed)
        result = (stage.leg if game else pond_leg)(where, opening, seconds, *((None, line) if side else (line, None)))
        trace = line.trace()
        with np.load(where / "tape.npz", allow_pickle=False) as tape:      # every order outside the one man at the puck is the brain's own
            duet.validate(trace | dict(hybrid=np.array(read.NAME)), tape["commands"], opening.roles, side)
        result["gave"] = duet.controller_mask(trace)
        result["began"] = sorted((b for one in line.offers.call for b in one.began), key=lambda b: (b["t"], b["who"]))
        if [[b["t"], b["who"]] for b in result["began"]] != trace["offered"].tolist():
            raise ValueError("The shooter and the team do not agree on who began")
        with (where / "hybrid.npz").open("xb") as f:
            np.savez_compressed(f, **trace, seed=np.array(seed), side=np.array(side))
        return result

    return f"READ + OFFERS of the imagining shooter, night 2 {read.BRAIN} {signature()}", leg


def main(argv=None):
    from .fixed import fixed
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out", type=Path, help="a folder of its own")
    p.add_argument("--weights", type=Path, default=Path("local/response"), help="the folder with Read's weights")
    p.add_argument("--brain", type=Path, default=Path("local/night-2-brain.npz"))
    p.add_argument("--minutes", type=float, default=60)
    p.add_argument("--starts", type=int, default=50, help="so many of the list hands, from its first one on")
    p.add_argument("--seconds", type=int, default=30)
    p.add_argument("--no-game", action="store_true", help="in our pond, a model of the game")
    a = p.parse_args(argv)
    whole = hands.play(a.out, {"e": team(a.weights, a.brain)}, starts=fixed("hands", a.starts), seconds=a.seconds, minutes=a.minutes, game=not a.no_game)
    for row in hands.lines([a.out]):
        print(f"SUMMARY {row}")
    path = hands.pack(a.out)
    print(f"SUMMARY {path.name} SHA-256 {exam.sha(path)}")
    if whole:
        print(f"SUMMARY ALL {a.starts} STARTS ARE THERE")


if __name__ == "__main__":
    main()
