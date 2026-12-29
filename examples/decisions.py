"""Read the original 30 Hz bench decisions and 100 Hz wrist plans without a game or PyTorch."""

from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
from . import bench, rink
from .drive.duels import verified
from .release import _read

BASE = "https://github.com/Dalfan4Puck/PHL-Brains/releases/download/ctu-bench-v1/"
FILES = {
    "cradle-full.npz": [
        190065,
        "6e4d4ff6dc20955a54978d69b3bb3d6b4219948fc64ba6495e0c58fe774658b8",
        193,
        265,
        10800,
        36000,
    ],
    "cradle-lines.npz": [
        176155,
        "a447ad57cc4b4d45284044fc6f0714f4300db7a75891d6986f0c6e7d99b7a486",
        200,
        168,
        10265,
        34217,
    ],
    "lines-full.npz": [
        191048,
        "d35ecab8136b770661d8e51acb37900c71f40936cf1092bcf4b43f34aeb1ca58",
        217,
        302,
        10800,
        36000,
    ],
    "lines-rush.npz": [
        176571,
        "047bf77fb2d3b33b1aa6524cb41357b3b7c8080a23333b1004b8d41856ff182f",
        226,
        199,
        10265,
        34217,
    ],
    "s5-dev.npz": [
        178578,
        "36ff095b4195dd3c14e6f78a52dcccc1b4ef062e02ce6845a64cf0b4b4ed4765",
        213,
        237,
        10421,
        34736,
    ],
    "stride-2v2.npz": [
        136903,
        "0875632d91cb8cb2fec8f96acc88fd6e4aa04e8b89cba62ec5fd5f2f7dd53360",
        130,
        117,
        9463,
        31543,
    ],
    "stride-dev.npz": [
        173762,
        "f99a85d5f38291e23b0d541e627354a3c8cd78686a3a50a9fafbe25504cf5349",
        201,
        239,
        10421,
        34736,
    ],
    "team-2v2-g.npz": [
        136105,
        "40236fe72159c16d4b27e0ff827219f4113820841da52502f638fbdb98479d4c",
        129,
        120,
        9463,
        31543,
    ],
}
DEFAULT = Path("local/bench")


def schema(r, b, c, w):
    return dict(
        counts=("<i4", (12, 4)),
        red=("<f8", (r, 36)),
        blue=("<f8", (b, 36)),
        coach=("<f4", (c, 2, 12)),
        wrist=("<f4", (w, 2, 4)),
        peak=("<f8", (12, 2)),
    )


def split(data, legs):
    """Slice by leg, validating the action and physics clocks independently."""
    size = data["counts"]
    if len(legs) != 12 or size.shape != (12, 4) or np.any(size < 0):
        raise ValueError("Expected 12 bench recordings")
    edges = np.cumsum(np.vstack([np.zeros((1, 4), "<i8"), size]), axis=0)
    if any(len(data[k]) != end for k, end in zip(bench.KEYS[:4], edges[-1], strict=True)):
        raise ValueError("Inconsistent end of recording")
    for j, leg in enumerate(legs):
        part = {k: data[k][edges[j, a] : edges[j + 1, a]] for a, k in enumerate(bench.KEYS[:4])}
        part["peak"] = data["peak"][j]
        bench.validate(part, leg)
        yield j + 1, leg, part


def plans(name, folder=DEFAULT, *, fetch=False):
    """Yield (leg number, public result, proposed controls and choices)."""
    filename = name + ".npz"
    n, h, *shape = FILES[filename]
    verified(folder, filename, fetch, assets={filename: (n, h)}, base=BASE)
    data = _read(Path(folder) / filename, h, schema(*shape))
    meta = json.loads((rink.ROOT / "progress" / "runs" / (name + ".json")).read_bytes())
    yield from split(data, meta["legs"])


def check(name, folder=DEFAULT, rink_dir=rink.DEFAULT, *, fetch=False):
    """Recreate the CSV by joining the bench and game at the same decision."""
    rows = []
    for (j, _, log), (idx, info, tape) in zip(
        plans(name, folder, fetch=fetch), rink.readings(name, rink_dir, fetch=fetch, audit=True), strict=True
    ):
        if j != idx or log["peak"].any():
            raise ValueError("Mismatch between game and bench")
        rows.extend(bench.format_row(x) for x in bench.fields(name, j, info, log, tape))
    return len(rows), bench.compare(rows, list(bench.choices(name)))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("name", choices=(*bench.PACKS, "all"))
    p.add_argument("--folder", type=Path, default=DEFAULT)
    p.add_argument("--rink", type=Path, default=rink.DEFAULT)
    p.add_argument("--fetch", action="store_true")
    p.add_argument(
        "--check",
        action="store_true",
        help="Also read the larger physics tapes and re-create every table row",
    )
    args = p.parse_args()
    for name in bench.PACKS if args.name == "all" else [args.name]:
        if args.check:
            n, delta = check(name, args.folder, args.rink, fetch=args.fetch)
            print(name, n, "bench choices, max CSV difference", delta)
        else:
            logs = [v for _, _, v in plans(name, args.folder, fetch=args.fetch)]
            print(
                name,
                sum(len(d["red"]) + len(d["blue"]) for d in logs),
                "choices",
                sum(len(d["coach"]) for d in logs),
                "commands",
                sum(len(d["wrist"]) for d in logs),
                "physics ticks",
            )


if __name__ == "__main__":
    main()
