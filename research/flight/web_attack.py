"""Export first attacks at 100 Hz for the side-by-side viewer."""

import json
from pathlib import Path
from argparse import ArgumentParser
import numpy as np
from . import attack, attack_check, bank, keeper, web_keeper

DEST = Path(__file__).resolve().parents[2] / "docs" / "flight" / "runs.js"


def frames(q):
    # The two drills log the same geometry in different layouts.
    packed = np.zeros((len(q), 44), dtype=q.dtype)
    packed[:, :13] = q[:, :13]
    packed[:, 18:21] = q[:, 26:29]
    packed[:, 35:42] = q[:, 32:39]
    packed[:, 42:44] = q[:, [18, 20]]
    return web_keeper.frames(packed)


def records(runs):
    first = runs[0]
    stable = attack_check.pairs(first, runs[1])[1]
    for r in runs:
        if any(not np.array_equal(r[k], first[k]) for k in ("row", "game")):
            raise ValueError("Unpaired attacks")
    outcomes = [attack.outcomes(d) for d in runs]
    rows = []
    for i, number in enumerate(first["row"]):
        arms = []
        for d, m in zip(runs, outcomes):
            shot = d["shot"][i]
            a, b = d["ticks"][i : i + 2]
            phys = d["data"][a:b]
            goal = np.flatnonzero(phys[:, 16] > 0)
            req = int(d["first"][i])
            arms.append(
                dict(
                    first=round(10 * req / 3) if req >= 0 else -1,
                    release=int(shot[1]),
                    speed=round(float(shot[3]), 1),
                    end=int(shot[11]),
                    result=keeper.RESULTS[int(shot[7])],
                    target=bool(shot[4]),
                    placed=bool(shot[5]),
                    corner=bool(shot[6]),
                    goal=int(goal[0]) if goal.size else -1,
                    direct=bool(m["direct"][i]),
                    quickHard=bool(m["quickHard"][i]),
                    track=frames(phys),
                )
            )
        p = first["obs"][first["pos"][i]]
        rows.append(
            dict(
                row=int(number),
                game=int(first["game"][i]),
                distance=round(float(np.hypot(p[30], p[31])), 1),
                start=0,
                pick=0,
                steady=bool(stable[i]),
                arms=arms,
            )
        )
    return rows


def render(folder=bank.DEFAULT, fetch=False):
    runs = [attack_check.read(name, folder, fetch) for name in ("drive", "same", "wait25")]
    return "window.PHL_ATTACK=" + json.dumps(records(runs), allow_nan=False, separators=(",", ":")) + ";\n"


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=bank.DEFAULT)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    buf = render(args.folder, args.fetch).encode("ascii")
    if args.check:
        if DEST.read_bytes() != buf:
            raise ValueError("Regenerate runs.js")
    else:
        DEST.write_bytes(buf)
    print("Checked 468 starts and 1,404 attacks", len(buf), "bytes")


if __name__ == "__main__":
    main()
