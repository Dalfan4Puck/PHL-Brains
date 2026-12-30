"""Pair the two assisted teams on the HANDS practice list, using the common referee."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import CHECKSUMS, JOINT, RECOVERY, RELEASE
from .team import BRAIN, NAME, WAY, factory, verified_brain


def validate(trace, commands, roles, side):
    """Check that every unselected row is the order given by the underlying brain."""
    if int(side) not in (0, 1) or str(trace["hybrid"]) != NAME:
        raise ValueError("Wrong side or controller")
    first = 5 * side
    present = np.asarray(roles[first : first + 4]) > 0
    given = commands[:, first : first + 4, :8]
    seats, base, begins = (trace[k] for k in ("selected", "base", "begins"))
    if len(given) == 0 or seats.shape != (len(given),) or base.shape != given.shape:
        raise ValueError("Missing orders")
    if not np.isfinite(base).all() or not np.isfinite(given).all():
        raise ValueError("Invalid orders")
    if not np.isin(seats, [-1, *np.flatnonzero(present)]).all():
        raise ValueError("Selected an absent skater")
    still = (seats[:, None] != np.arange(4)) & present
    if not np.array_equal(base[still], given[still]):
        raise ValueError("An order outside the selected seat changed")
    if begins.ndim != 2 or begins.shape[1] != 2:
        raise ValueError("Missing release decisions")
    for when, seat in begins:
        if not 0 <= when < len(given) or seat < 0 or seats[when] != seat:
            raise ValueError("Release attributed to the wrong seat")
    changed = (given != base).any(-1) & present
    return np.array(
        [
            int(changed.sum()),
            int((seats >= 0).sum()),
            int(present.sum() * len(given)),
            len(begins),
        ]
    )


def controller_mask(trace):
    """HANDS uses 1 for a shot/pass, 2 for other outside orders, 0 for the original brain."""
    seats = trace["selected"]
    swings = trace["swings"]
    if (
        swings.shape != seats.shape
        or swings.dtype != np.bool_
        or np.any(swings & (seats < 0))
    ):
        raise ValueError("A swing is attributed to an unselected skater")
    return ((seats[:, None] == np.arange(4)) * np.where(swings, 1, 2)[:, None]).astype(
        "i1"
    )


def signature():
    """Fingerprint of the exact Read bundle plus this seat adapter, independent of line endings."""
    assets = CHECKSUMS | RECOVERY | JOINT | RELEASE
    digest = sha256()
    for path, key in sorted(assets.items()):
        digest.update((path + " " + key + "\n").encode())
    for path in sorted(Path(__file__).parent.glob("*.py")):
        if path.name in {"assisted.py", "compare.py", "pickups.py", "__main__.py"}:
            continue
        digest.update(
            (
                path.name
                + " "
                + sha256(path.read_text(encoding="utf8").encode()).hexdigest()
                + "\n"
            ).encode()
        )
    return digest.hexdigest()


def rule(weights, brain):
    from research.brain.apprentice import NIGHT
    from research.teamplay import play as stage

    if NIGHT != WAY:
        raise ValueError("Use Night 2's original team settings")
    make = factory(weights, brain)

    def leg(where, opening, side, seconds, game, seed):
        if not game or side not in (0, 1):
            raise ValueError("Read plays in native CTU with one side of the rink")
        line = make(seed=seed)
        result = stage.leg(
            where, opening, seconds, *((None, line) if side else (line, None))
        )
        trace = line.trace()
        with np.load(where / "tape.npz", allow_pickle=False) as tape:
            validate(trace, tape["commands"], opening.roles, side)
        result["gave"] = controller_mask(trace)
        with (where / "hybrid.npz").open("xb") as f:
            np.savez_compressed(f, **trace, seed=np.array(seed), side=np.array(side))
        return result

    return f"{NAME} {BRAIN} {signature()}", leg


def pair(weights, brain):
    from research.brain import hands

    brain = verified_brain(brain)
    return {"c": hands.ours(brain, helped=True), "d": rule(weights, brain)}


def audit(folder):
    """Recheck the private order traces against every exported row from team d."""
    from research.brain import hands

    entries = hands.marks([folder])
    counts = np.zeros(4, dtype=np.int64)
    for number, mark in entries.get("d", {}).items():
        if not mark["game"] or mark["who"] != f"{NAME} {BRAIN} {signature()}":
            raise ValueError("Wrong team")
        path = folder / "d"
        paths = list(path.glob(f"{number:03d}-*/hybrid.npz"))
        if len(paths) != 1:
            raise ValueError(f"Expected one local trace for {number}")
        with (
            np.load(paths[0], allow_pickle=False) as trace,
            np.load(paths[0].parent / "tape.npz", allow_pickle=False) as tape,
            np.load(path / f"{number:03d}.npz", allow_pickle=False) as sheet,
        ):
            side = mark["side"]
            if int(trace["seed"]) != number or int(trace["side"]) != side:
                raise ValueError("Different dice or team")
            given = tape["commands"][:, 5 * side : 5 * side + 4, :8]
            if not np.array_equal(
                given, sheet["played"][:, side]
            ) or not np.array_equal(controller_mask(trace), sheet["gave"]):
                raise ValueError("The exported actions disagree with the local tape")
            counts += validate(trace, tape["commands"], sheet["roles"], side)
    if not entries.get("d"):
        raise ValueError("No Read shifts available")
    return counts


def main():
    from research.brain import exam, hands

    p = ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--weights", type=Path, default=Path("local/response"))
    p.add_argument("--brain", type=Path, default=Path("local/night-2-brain.npz"))
    p.add_argument("--minutes", type=float, default=75.0)
    p.add_argument(
        "--table", action="store_true", help="verify existing shifts without playing"
    )
    args = p.parse_args()
    if not np.isfinite(args.minutes) or args.minutes <= 0:
        p.error("Use positive minutes")
    if not args.table:
        hands.play(args.out, pair(args.weights, args.brain), minutes=args.minutes)
    for row in hands.lines([args.out]):
        print(f"SUMMARY {row}")
    print("SUMMARY changed / selected / active rows / release plans", *audit(args.out))
    if not args.table:
        path = hands.pack(args.out)
        print(f"SUMMARY {path.name} SHA-256 {exam.sha(path)}")


if __name__ == "__main__":
    main()
