"""Recount Snap's released CTU results or reproduce the shot-lab recordings."""

from argparse import ArgumentParser
from pathlib import Path
import json
from examples.drive.duels import verified
from examples.release import _read
from research.flight import run, score, web, bank

TABLE = {
    "snap-dev-hold.npz": (
        4152894,
        "670fdb426f0b7fff52a1a89b6d366dddbdca2e51c5bee033ffddfe9db25cd253",
        7726,
        29771,
    ),
    "snap-dev-linear.npz": (
        4145349,
        "837b63499d0bdf8cdb51e4506c52b38e662091c9cd1f956b70053c944b638d9a",
        7837,
        29569,
    ),
}
TARGET = Path(__file__).resolve().parents[2] / "docs" / "flight" / "snap.js"


def load(mode, folder=bank.DEFAULT, fetch=False):
    name = "snap-dev-" + mode + ".npz"
    if name not in TABLE:
        raise ValueError("Choose hold or linear")
    _, h, n, t = TABLE[name]
    verified(folder, name, fetch, assets={name: TABLE[name][:2]}, base=bank.BASE)
    return run.check(_read(Path(folder) / name, h, run.schema(317, n, t)), run.sources("dev"))


def render(folder=bank.DEFAULT, fetch=False):
    rows = {
        key: list(web.lane(load(mode, folder, fetch)))
        for key, mode in [("snap", "hold"), ("glide", "linear")]
    }
    return "window.PHL_SNAP=" + json.dumps(rows, allow_nan=False, separators=(",", ":")) + ";\n"


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=bank.DEFAULT)
    p.add_argument("--fetch", action="store_true")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--web", action="store_true")
    g.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.web or args.check:
        data = render(args.folder, args.fetch)
        if args.web:
            TARGET.write_bytes(data.encode("ascii"))
        elif TARGET.read_text(encoding="ascii") != data:
            raise ValueError("Web trajectories differ")
        print("Checked all 634 trajectories")
        return
    for mode in ("hold", "linear"):
        a = run.load("drive", "dev", mode, args.folder, args.fetch)
        b = load(mode, args.folder, args.fetch)
        print(mode, *score.COLUMNS)
        print("Drive", *score.flags(a).sum(0))
        print("Snap", *score.flags(b).sum(0))
        run.compare(a, b)


if __name__ == "__main__":
    main()
