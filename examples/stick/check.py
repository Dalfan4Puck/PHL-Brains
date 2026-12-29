"""Test the three-aim approximation proposed in the public collaboration thread.

Uses the recorded skater motion and actual endpoint aims. This is a diagnostic
of blade kinematics, not a forward policy or a model of contact.
"""

from argparse import ArgumentParser

import numpy as np

from phl_brains.ctu.geometry import flat, length, rot, unit, vector

from . import COL, STYLES, load


def error(rows):
    """Return endpoint rows and horizontal error in metres at 30 Hz."""
    end = (rows[:, COL["steps"]] == rows[:, COL["substep"]]) & (rows[:, COL["tick"]] > 0)
    data = rows[end]

    def get(k):
        return data[:, COL[k]]

    def xyz(prefix):
        return np.column_stack([get(prefix + axis) for axis in "xyz"])

    rotation = np.column_stack([get("body_q" + q) for q in "xyzw"])
    face = unit(flat(rot(rotation, [0, 0, 1.0])))
    right = face[:, [1, 0]] * np.array([1, -1])
    velocity = flat(xyz("body_v"))
    speed = (velocity * face).sum(1)
    f = 0.016 * speed
    r = 0.0075 * speed * get("body_wy")
    pitch, yaw = np.radians(get("actual_pitch")), np.radians(get("actual_yaw"))
    across = 2.5 * np.cos(pitch) * np.sin(yaw) - 0.50 * get("hand")
    ahead = 2.5 * np.cos(pitch) * np.cos(yaw) + 0.30
    height = 1.50 - 2.50 * np.sin(pitch)
    front = ahead * np.cos(f) + height * np.sin(f)
    up = height * np.cos(f) - ahead * np.sin(f)
    lateral = across * np.cos(r) + up * np.sin(r)
    target = np.column_stack([lateral, front])
    pos = vector(flat(xyz("blade_") - xyz("body_")), right, face)
    estimate = 0.30 * target[2:] + 0.50 * target[1:-1] + 0.20 * target[:-2]
    mask = (get("decision")[2:] >= 2) & (get("episode")[2:] == get("episode")[:-2]) & (get("tail")[2:] == 0)
    return data[2:][mask], length(estimate - pos[2:])[mask]


def stats(kind):
    data = load(kind)
    rows, residual = error(data)
    # Both decisions must be scored endpoints within the same episode.
    dyaw = np.abs(np.diff(rows[:, COL["actual_yaw"]], prepend=0))
    moving = (dyaw >= 5) & (np.diff(rows[:, COL["episode"]], prepend=-1) == 0)
    for style in np.unique(rows[:, COL["style"]]).astype(int):
        keep = (rows[:, COL["check"]] == 1) & (rows[:, COL["style"]] == style)
        for label, mask in (("all", keep), ("fast", keep & moving)):
            q = residual[mask]
            if not len(q):
                continue
            med, p90 = np.percentile(q * 100, [50, 90])
            print(
                f"{kind} {STYLES[style]} {label} · {len(q)} check endpoints · horizontal error {med:.2f} cm median, {p90:.2f} cm P90"
            )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("tables", nargs="*", default=["free", "contact"])
    for kind in parser.parse_args().tables:
        stats(kind)
