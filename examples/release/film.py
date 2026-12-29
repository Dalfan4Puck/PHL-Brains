"""Inspect 100 Hz recordings from three shots at each synthetic starting pose.

Each row gives a measurement. Only row zero is available at the start.
"""

from argparse import ArgumentParser
from . import ROOT, _read, load, measure

SHA256 = "9a3a85bc76db0c698f127060f52808e78e02bca297e12e54fcf34a9daeedd6b8"
TABLE = {
    "ids": ("<i2", (105,)),
    "arms": ("<f4", (3, 105, 13, 3)),
    "outcomes": ("<f4", (3, 105, 13)),
    "starts": ("<i4", (316,)),
    "tape": ("<f4", (13860, 23)),
}
NAMES = ("Repeat", "Power", "Quick")
COLUMNS = (
    "x", "z", "vx", "vz", "forward_x", "forward_z", "roll",
    "blade_x", "blade_y", "blade_z", "blade_vx", "blade_vy", "blade_vz",
    "puck_x", "puck_y", "puck_z", "puck_vx", "puck_vy", "puck_vz",
    "contacts", "impulse", "backhand", "forehand",
)


def recordings():
    import numpy as np

    data = _read(ROOT / "film.npz", SHA256, TABLE)
    clock = data["starts"]
    if clock[0] != 0 or clock[-1] != len(data["tape"]) or not np.all((np.diff(clock) >= 4) & (np.diff(clock) <= 44)):
        raise ValueError("Bad shot boundaries")
    return data


def clip(data, name, index):
    """Look up a setup in development order. Tick zero is the reset observation."""
    if not 0 <= index < len(data["ids"]):
        raise IndexError("Use the zero-based development index")
    j = NAMES.index(name) * len(data["ids"]) + index
    a, b = data["starts"][j:j + 2]
    return data["tape"][a:b]


def local(tape, hand=1):
    """Puck and blade points in the moving skater frame. Hand -1 mirrors x."""
    import numpy as np

    if hand not in (-1, 1):
        raise ValueError("Choose hand 1 or -1")
    front = tape[:, 4:6]
    right = front[:, ::-1] * np.array([hand, -hand])

    def project(point):
        delta = point[:, [0, 2]] - tape[:, :2]
        return np.column_stack(((delta * right).sum(1), (delta * front).sum(1), point[:, 1]))

    return np.column_stack((project(tape[:, 7:10]), project(tape[:, 13:16])))


def main():
    import numpy as np

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--range", type=float, nargs=2, dest="band", metavar=("MIN", "MAX"))
    parser.add_argument("--from-puck", action="store_true", help="Measure from puck instead of skater")
    args = parser.parse_args()
    shots, data = load(), recordings()
    obs = shots["obs"][data["ids"]]
    distance = obs[:, 32]
    if args.from_puck:
        distance = np.hypot(obs[:, 30] - obs[:, 15], obs[:, 31] - obs[:, 16])
    rows = np.ones(len(obs), dtype=bool)
    if args.band:
        rows = (distance >= args.band[0]) & (distance <= args.band[1])
    if not rows.any():
        parser.error("No development starts in this range")
    print("Initial distance from", "puck" if args.from_puck else "skater", "to goal")
    for name, outcomes in zip(NAMES, data["outcomes"]):
        print(name, measure(outcomes[rows]))


if __name__ == "__main__":
    main()
