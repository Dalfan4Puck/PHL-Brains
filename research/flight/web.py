"""Write anonymous shot paths for the frame-by-frame comparison."""

from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
from .run import DEFAULT, load, sources
from .score import flags, readings

OUT = Path(__file__).resolve().parents[2] / "docs" / "flight" / "paths.js"


def hundredths(x):
    return np.rint(np.asarray(x, dtype=float) * 100).astype(int).tolist()


def lane(d):
    starts, shots, results, offset = readings(d)
    tally = flags(d)
    for i, (a, b) in enumerate(zip(d["ticks"], d["ticks"][1:])):
        q = d["data"][a:b]
        puck = q[:, :3]
        blade = q[:, 10:13]
        right = q[:, [22, 21]] * [1.0, -1.0]
        head = q[:, 21:23]

        def here(x):
            side = (x - q[:, 18:21])[:, [0, 2]]
            return np.column_stack(((side * right).sum(1), (side * head).sum(1)))

        points = np.column_stack(
            [
                q[:, :3],
                np.linalg.norm(q[:, 3:6], axis=1),
                q[:, 18],
                q[:, 20],
                q[:, 10],
                q[:, 12],
                here(blade),
                here(puck),
                (q[:, 7] > 0.003).astype(float),
            ]
        )
        old = d["y"][i]
        hit = int(old[7])
        release = int(offset[i] + shots[i, 7]) if starts[i] >= 0 and shots[i, 1] else -1
        old_frame = min(hit + 3, int(d["stats"][i, 1])) if hit > 0 else -1
        while old_frame > hit and old_frame > 0 and q[old_frame - 1, 2] >= 40.259:
            old_frame -= 1
        trigger = np.flatnonzero(q[:, 16] > 0.5)
        yield dict(
            swing=int(offset[i]) if starts[i] >= 0 else -1,
            impact=hit,
            estimate=old_frame,
            early=hundredths(old[8:10]) if old[1] else [],
            aimed=int(old[2]),
            last=release,
            score=int(trigger[0] + 1) if len(trigger) else -1,
            pace=round(100 * float(shots[i, 5])) if release > 0 else 0,
            flags=tally[i].astype(int).tolist(),
            samples=hundredths(points),
        )


def build(folder):
    d = sources("dev")
    rows = [
        dict(game=int(g), hand=int(d["body"][i, 1]), human=hundredths(d["human"][i][:, [0, 1, 3, 4]]))
        for i, g in enumerate(d["game"])
    ]
    for key, player, mode in [
        ("pulse", "pulse", "hold"),
        ("drive", "drive", "hold"),
        ("linear", "drive", "linear"),
    ]:
        for row, q in zip(rows, lane(load(player, "dev", mode, folder)), strict=True):
            row[key] = q
    return "window.PHL_FLIGHT=" + json.dumps(rows, allow_nan=False, separators=(",", ":")) + ";\n"


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--dir", type=Path, default=DEFAULT)
    args = p.parse_args()
    payload = build(args.dir)
    if args.check:
        if payload != OUT.read_text(encoding="ascii"):
            raise ValueError("Rebuild the viewing data")
    else:
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_bytes(payload.encode("ascii"))


if __name__ == "__main__":
    main()
