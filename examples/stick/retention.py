"""Test a fixed roll against an upright face on paired starting poses."""

import numpy as np

from . import COL, GUIDED, STILL, load

COUNT = 144


def design(j):
    """Adjacent trios differ in assigned roll. Both policies start at the same pose."""
    if not 0 <= j < COUNT:
        raise ValueError("Unknown hold")
    group = j // 6
    hand = 1 if group % 2 == 0 else -1
    face = 1 if (group // 2) % 2 == 0 else -1
    speed = 3 * ((group // 4) % 3)
    repeat = group // 12
    style = STILL if (j // 3) % 2 == 0 else GUIDED
    notch = 1 + repeat
    roll = (j % 3 - 1) * notch * hand * face
    return group, hand, face, speed, style, roll


def measure(rows, *, horizontal=False):
    """Seconds close in total and without a break. Include misses, omit launch and tail."""
    starts = np.flatnonzero(rows[:, COL["tick"]] == 0)
    if len(starts) != COUNT:
        raise ValueError("Expected the complete set of matched trials")
    axes = "xz" if horizontal else "xyz"
    a = [COL["blade_" + axis] for axis in axes]
    b = [COL["puck_" + axis] for axis in axes]
    out = []
    for j, (start, stop) in enumerate(zip(starts, [*starts[1:], len(rows)], strict=True)):
        trial = rows[start + 1 : stop]
        active = trial[trial[:, COL["tail"]] == 0]
        if len(active) != 200 or not np.all(active[:, COL["episode"]] == j):
            raise ValueError("Each trial needs two seconds")
        dist = np.linalg.norm(active[:, a] - active[:, b], axis=1)
        near = dist < 0.40
        first = np.flatnonzero(~near)
        out.append((near.sum(), first[0] if len(first) else len(near)))
    # Group by pose, then by policy, then over / upright / open.
    return np.asarray(out).reshape(-1, 2, 3, 2) / 100.0


def main():
    rows = load("holds")
    for planar in (False, True):
        paired = measure(rows, horizontal=planar)
        print("Horizontal" if planar else "3D", "· mean seconds under 0.40 m · over / upright / open")
        for label, sample in (("all", paired), ("still", paired[:, :1]), ("guided", paired[:, 1:])):
            total, first = sample.mean(axis=(0, 1)).T
            print(label, "total", total.round(3), "unbroken", first.round(3))
        delta = paired[:, :, 0, 0] - paired[:, :, 1, 0]
        print(
            "Over vs upright, longer / same / shorter",
            (delta > 0).sum(),
            (delta == 0).sum(),
            (delta < 0).sum(),
        )


if __name__ == "__main__":
    main()
