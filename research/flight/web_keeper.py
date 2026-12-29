"""Publish compact 100 Hz positions for the first 64 goalie matchups."""

import json
from pathlib import Path
from argparse import ArgumentParser
import numpy as np
from . import bank, finalists, keeper

DEST = Path(__file__).resolve().parents[2] / "docs" / "flight" / "pairs.js"


def frames(q):
    # At each step, x and z pairs in cm for puck, shooter blade, goalie,
    # goalie blade and shooter. Then puck height and two contact bits.
    xyz = q[:, [0, 2, 10, 12, 18, 20, 35, 37, 42, 43, 1]]
    cm = np.rint(xyz * 100).astype(int)
    if np.max(abs(cm)) >= 10000:
        raise ValueError("Bad position")
    dif = np.diff(cm, axis=0, prepend=np.zeros_like(cm[:1]))

    def hit(i):
        a = q[:, i : i + 4]
        return (a[:, 0] > 0) | (a[:, 1] > 0.002) | (a[:, 2:] > 0).any(1)

    return np.column_stack([dif, hit(6) * 1 + hit(38) * 2]).ravel().tolist()


def records(d, menu):
    f = keeper.measures(d)
    t = keeper.triggers(d)
    good = keeper.common(d)
    rows = []
    for j, k in enumerate(d["index"]):
        order = menu["order"][k]
        arms = []
        for i, shot in enumerate(d["shot"][j]):
            q = keeper.clip(d, j, i)
            arms.append(
                dict(
                    id=int(order[i]),
                    release=int(shot[1]),
                    speed=round(float(shot[3]), 1),
                    end=int(shot[11]),
                    result=keeper.RESULTS[int(shot[7])],
                    target=bool(shot[4]),
                    placed=bool(shot[5]),
                    corner=bool(shot[6]),
                    goal=int(t[j, i]),
                    direct=bool(f["direct"][j, i]),
                    track=frames(q),
                )
            )
        rows.append(
            dict(
                row=int(d["row"][j]),
                distance=round(float(d["distance"][j]), 1),
                start=round(10 * int(menu["decision"][k]) / 3),
                pick=int(menu["pick"][k]),
                steady=bool(good[j]),
                arms=arms,
            )
        )
    return rows


def render(folder=bank.DEFAULT, fetch=False):
    d = keeper.data(64, folder, fetch=fetch)
    menu = finalists.data(folder, fetch=fetch)
    keeper.inputs(d, menu)
    return "window.PHL_KEEPER=" + json.dumps(records(d, menu), allow_nan=False, separators=(",", ":")) + ";\n"


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=bank.DEFAULT)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    buf = render(args.folder, args.fetch)
    if args.check:
        if DEST.read_text(encoding="ascii") != buf:
            raise ValueError("Regenerate pairs.js")
    else:
        DEST.write_bytes(buf.encode("ascii"))
    print("Checked 64 starts and 1,024 choices")


if __name__ == "__main__":
    main()
