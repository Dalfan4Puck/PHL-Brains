"""Paired 1v0 measurements on eight additional replay games. NumPy only unless --play is used."""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from examples.release import _read
from examples.pulse import approach
from examples.drive import check

SHA = "193d89e07acb80312ac478696b656066949c0661777fbec985e76fb17b539779"


def data():
    n = 492
    return _read(
        Path(__file__).with_name("starts.npz"),
        SHA,
        {
            "game": ("<i4", (n,)),
            "body": ("<f4", (n, 48)),
            "puck": ("<f4", (n, 6)),
            "previous": ("<f4", (n, 2)),
            "moves": ("<f4", (n, 26, 5)),
            "results": ("<f4", (n, 2, 10)),
            "starts": ("<i4", (n, 2)),
        },
    )


def measure(y, starts):
    hit = y[:, 7]
    latency = hit - np.rint(starts * 10 / 3)
    on = y[:, 2] > 0.5
    issued = (starts >= 0) & (latency > 0)
    hard = on & (y[:, 5] >= 32)
    quick = hard & issued & (latency <= 18)
    flags = np.column_stack(
        [on, y[:, 3] > 0.5, hard, hard & (y[:, 3] > 0.5), quick, on & (y[:, 5] >= 36), hard & (hit <= 45)]
    )
    strike = issued & on
    medians = np.array([np.median(y[on, 5]), 10 * np.median(latency[strike]), 10 * np.median(hit[strike])])
    return flags, medians


def report(games, results, starts):
    print("Player · on / placed / hard / hard placed / quick hard / 36+ on / hard in 450 ms from entry")
    print("Then median on-target speed, swing and entry times for on-target strikes")
    flags = []
    for j, name in enumerate(("Pulse", "Drive")):
        row, stats = measure(results[:, j], starts[:, j])
        print(name, *row.sum(0), stats.round(2))
        flags.append(row)
    a, b = flags
    print("Gained", *np.sum(b & ~a, axis=0))
    print("Lost", *np.sum(a & ~b, axis=0))
    print("Game, starts, quick hard before and after")
    for game in np.unique(games):
        ix = games == game
        print(game, int(ix.sum()), int(a[ix, 4].sum()), int(b[ix, 4].sum()))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--play", type=Path, help="Also replay both players in your local CTU sandbox")
    args = p.parse_args()
    d = data()
    report(d["game"], d["results"], d["starts"])
    if args.play:
        args.play.mkdir(parents=True, exist_ok=False)
        a, u = approach.local(d, "quick", args.play / "pulse")
        b, v = approach.local(d, "quick", args.play / "drive", actor=check.practice())
        print("Local repeat")
        report(d["game"], np.stack((a, b), axis=1), np.column_stack((u, v)))


if __name__ == "__main__":
    main()
