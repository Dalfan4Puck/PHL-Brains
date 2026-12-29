"""Which wrist holds up in the turn? NumPy on any computer. Local CTU optional."""

from pathlib import Path
import argparse
import numpy as np
from examples.craft import pairs


def check_wrist(d, count):
    """Replay the observed requests with both new wrists. First frame through last.
    Feed each controller the observed skating but allow it to carry its own memory.
    No outcome or later sensor enters the actor.
    """
    from examples.craft.wrist import Wrist, start
    from phl_brains import FIELDS

    for name in ("reach", "touch"):
        actor = Wrist(name)
        diff = []
        for i in range(count):
            for j in np.flatnonzero(d["test"][:, 2] == pairs.NAMES.index(name)):
                arm = start(d["pre"][i], d["arm"][i, j])
                for obs, m in zip(d["obs"][i, j], d["move"][i, j]):
                    x = dict(zip(FIELDS[:41], map(float, obs)))
                    v, arm = actor.step(x, m[:5], arm)
                    diff.append(abs(m[5:] - v).max())
        print(
            name,
            len(diff),
            "decisions,",
            int((np.asarray(diff) > 0.001).sum()),
            "differ by over .001, max",
            round(float(max(diff)), 5),
        )


def main():
    flags = argparse.ArgumentParser(description=__doc__)
    flags.add_argument("--away", action="store_true", help="Turn away from the net")
    flags.add_argument("--solo", action="store_true", help="Remove the rival")
    flags.add_argument("--all-resets", action="store_true", help="Include resets outside tolerance")
    flags.add_argument(
        "--check-wrist", type=int, metavar="STARTS", help="Run Reach and Touch on saved observations"
    )
    flags.add_argument(
        "--play",
        type=Path,
        metavar="DEST",
        help="Use your own CTU to rerun all four wrists into a new local folder",
    )
    flags.add_argument("--offset", type=int, default=0, help="First zero-based local start")
    flags.add_argument("--count", type=int, default=1, help="How many local starts to play")
    args = flags.parse_args()
    d = pairs.data()
    options = dict(rival=not args.solo, toward=not args.away, strict=not args.all_resets)
    pairs.report(d, **options)
    if args.check_wrist is not None:
        if not 1 <= args.check_wrist <= len(d["game"]):
            flags.error("Use 1 to 243 starts")
        check_wrist(d, args.check_wrist)
    if args.play:
        from examples.craft.practice import play

        r = play(d, args.play, args.offset, args.count)
        print("Local CTU")
        pairs.report(r, **options)
        for k in ("obs", "move", "custody", "tap"):
            error = abs(r[k] - d[k][args.offset : args.offset + args.count])
            changed = (error > 0.0001).reshape(*error.shape[:2], -1).any(-1)
            print(
                k,
                "different trials above .0001",
                int(changed.sum()),
                "of",
                changed.size,
                "max error",
                round(float(error.max()), 6),
            )


if __name__ == "__main__":
    main()
