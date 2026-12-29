"""Extract short blade transfers from the public PHL training games.

The travel direction in 'clips' aligns training targets. It is never read by a
live entry, which estimates the face from the current puck and blade instead.
"""

import hashlib
from argparse import ArgumentParser
from itertools import groupby
from pathlib import Path

import numpy as np

from phl_brains.challenge.archive import blocks
from phl_brains.ctu import reference
from phl_brains.ctu.geometry import length, vector
from progress.form import ROLES, carries
from progress.windows import games

FILE = Path(__file__).with_name("transfers.npz")
COLUMNS = tuple(
    """hand vr vf turn puck_right puck_ahead stick_right stick_ahead puck_vr puck_vf
stick_vr stick_vf stick_height sprint slide stop roll stamina""".split()
)


def load():
    """Read only the numeric bundle matching this recipe."""
    with FILE.open("rb") as f:
        if (
            hashlib.sha256(f.read()).hexdigest()
            != "88687e1a68d558dcdfe21e189143efab214d533bdae111f0af2b394d86b7e6ca"
        ):
            raise ValueError("Restore examples/hands/transfers.npz from this commit")
        f.seek(0)
        with np.load(f, allow_pickle=False) as data:
            if data.files != ["clips", "motion"]:
                raise ValueError("Expected clip identifiers and motion")
            ids, q = data["clips"], data["motion"]
    if (
        ids.shape != (4264, 2)
        or ids.dtype != np.dtype("i1")
        or q.shape != (len(ids), 21, len(COLUMNS))
        or q.dtype != np.dtype("<f4")
        or not np.isfinite(q).all()
    ):
        raise ValueError("Invalid transfers")
    return ids, q


def possessions(p, b, hands):
    for first, end, index in carries(p, b, ROLES):
        if end - first < 21:
            continue
        skater = b[first:end, index]
        disk = p[first:end]
        hand = hands[index]
        right = skater[:, [5, 4]] * [1, -1]
        front = skater[:, 4:6]

        def orient(v):
            return vector(v, right, front) * [hand, 1]

        def local(v):
            return orient(v - skater[:, :2])

        change = np.arctan2((right[:-1] * front[1:]).sum(1), (front[:-1] * front[1:]).sum(1)) * 30 * hand
        turn = np.r_[change[0], change]
        enemy = (np.arange(10) // 5 != index // 5) & (ROLES < 3)
        pressure = length(skater[:, None, :2] - b[first:end, enemy, :2]).min(1)
        pose = np.column_stack(
            [
                np.full(len(skater), hand),
                orient(skater[:, 2:4]),
                turn,
                local(disk[:, [0, 2]]),
                local(skater[:, [7, 9]]),
                orient(disk[:, [3, 5]]),
                orient(skater[:, [10, 12]]),
                skater[:, [8, 16, 17, 18, 22, 6]],
                disk[:, 1],
                pressure,
            ]
        )
        yield pose.astype("<f4")


def transfers(b):
    # Estimate which side of the blade contains the puck, relative to the stick hand.
    angle = np.arctan2(b[:, 6] + 0.5, b[:, 7] - 0.3)
    gap = (b[:, 4] - b[:, 6]) * np.cos(angle) - (b[:, 5] - b[:, 7]) * np.sin(angle)
    side = np.sign(gap)
    for k in np.flatnonzero(np.diff(side) != 0) + 1:
        if k < 10 or k + 11 > len(b):
            continue
        if not np.all(side[k - 8 : k] == side[k - 1]) or not np.all(side[k : k + 9] == side[k]):
            continue
        if b[k, 2] < 3.8 or b[k, 19] < 1.8 or b[k, 14]:
            continue
        if np.min(abs(gap[[k - 5, k + 5]])) < 0.13 or np.max(b[k - 7 : k + 7, 18]) > 0.30:
            continue
        direction = side[k - 1]
        clip = b[k - 10 : k + 11, : len(COLUMNS)]
        if direction * (clip[13, 6] - clip[7, 6]) < 0.46 or not 0.14 <= clip[:, 12].max() <= 0.92:
            continue
        yield direction, clip


def extract(folder):
    marks = []
    rows = []
    index = games()
    for number in sorted(set(index.values())):
        for key, g in groupby(blocks(number, folder), key=lambda block: block.game):
            if key not in index:
                continue
            for roster, stream in groupby(g, key=lambda block: block.roster):
                hands = [v[1] for v in roster]
                for section in reference.intervals(stream):
                    if len(section) < 21:
                        continue
                    p, b = reference.arrays(section)
                    for body in possessions(p, b, hands):
                        for side, clip in transfers(body):
                            marks.append((int(key[1:]), side))
                            rows.append(clip.copy())
    return np.asarray(marks, dtype="i1"), np.asarray(rows, dtype="<f4")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-from", type=Path, metavar="PACKS", help="Rebuild from local PHL training packs"
    )
    args = parser.parse_args()
    ids, q = load()
    if args.verify_from:
        marks, rows = extract(args.verify_from)
        np.testing.assert_array_equal(ids, marks)
        np.testing.assert_allclose(q, rows, atol=1e-5, rtol=1e-6)
        print("Matched bundled transfers.")
    valid = ids[:, 0] >= 115
    print(
        f"{len(q)} transfers from {len(np.unique(ids[:, 0]))} games. Fit {(~valid).sum()}, check {valid.sum()}."
    )
    print(
        "Peak blade height p10, median, p90 (m)", np.percentile(q[:, :, 12].max(1), [10, 50, 90]).round(3)
    )


if __name__ == "__main__":
    main()
