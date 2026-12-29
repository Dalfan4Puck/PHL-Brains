"""Build synchronized excerpts from three verified native runs."""

from argparse import ArgumentParser
from pathlib import Path
import base64
import json
import numpy as np
from phl_brains.ctu import geometry
from . import recovery

DEST = Path(__file__).resolve().parents[2] / "docs" / "drive" / "escapes.js"


def beginning(mask, start, count):
    indices = np.flatnonzero(np.convolve(mask[start:].astype(int), np.ones(count, int), "valid") == count)
    return int(indices[0]) if len(indices) else None


def sequence(tape, slot, first):
    raw = tape["ticks"]
    team = 1 if slot == 0 else -1
    b = raw[:, 19:619].reshape(-1, 10, 60)
    actor = b[:, slot]
    speed = np.linalg.norm(actor[:, [11, 13]], axis=1)
    gap = np.linalg.norm(actor[:, [4, 6]] - raw[:, [4, 6]], axis=1)
    flags = recovery.events(tape, slot)
    stalled = flags["atNet"]

    def pose(i):
        a = b[:, i, :48]
        tip = geometry.blade(a)[0]
        face = geometry.body_axes(a)[1]
        return team * np.column_stack([a[:, [4, 6]], tip[:, [0, 2]], face])

    controls = tape["commands"][:, slot, :5]
    u = np.repeat(controls, np.resize([3, 4, 3], len(controls)), axis=0)[: len(raw)]
    # Bit flags for left, right, forward, reverse, sprint, slide, stop.
    bits = np.column_stack([u[:, 0] < 0, u[:, 0] > 0, u[:, 1] > 0, u[:, 1] < 0, u[:, 2:]]) @ (
        1 << np.arange(7)
    )
    points = np.column_stack(
        [
            pose(slot),
            pose(9 - slot),
            pose(5 - slot),
            team * raw[:, [4, 6]],
            speed,
            gap,
            bits,
            stalled.cumsum() / 100.0,
        ]
    )
    # Keep the first common skating change aligned in the 25 Hz presentation.
    idx = points[first - 200 :: 4]
    q = np.round(idx * 100)
    if not np.isfinite(q).all() or np.abs(q).max() > 32767 or q.shape[1] != 24:
        raise ValueError("Nonphysical path")
    return dict(
        frames=base64.b64encode(q.astype("<i2").tobytes()).decode("ascii"),
        regain=beginning(speed > 3.0, first, 25),
        near=beginning(gap < 2.8, first, 1),
        net=int(stalled.sum()),
    )


def render(folder, fetch=False):
    scenes = []
    sources = [recovery.shifts(n, folder, fetch=fetch) for n in recovery.NAMES]
    for sets in zip(*sources, strict=True):
        j = sets[0][0]
        if j not in recovery.PAIRS:
            continue
        slot = 0 if j % 2 else 5
        legs = [q[2] for q in sets]
        changes = [recovery.divergence(legs[0], t, slot) for t in legs[1:]]
        if changes[0] != changes[1] or changes[0][0] != "skating":
            raise ValueError("Expected identical starts and a shared change of skating")
        first = round(changes[0][1] * 10 / 3)
        for key, end in [
            ("commands", changes[0][1]),
            ("b", changes[0][1] + 1),
            ("ticks", first),
            ("wrists", first),
        ]:
            if any(not np.array_equal(legs[0][key][:end], t[key][:end]) for t in legs[1:]):
                raise ValueError("Lead-ins differ")
        scenes.append(dict(leg=j, first=first, runs=[sequence(t, slot, first) for t in legs]))
        if len(scenes) == len(recovery.PAIRS):
            break
    return "const escaping = " + json.dumps(scenes, separators=(",", ":"), allow_nan=False) + ";\n"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=recovery.DEFAULT)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    text = render(args.folder, args.fetch)
    if args.verify:
        if DEST.read_text(encoding="ascii") != text:
            raise ValueError("Published clips differ")
    else:
        DEST.write_text(text, encoding="ascii", newline="\n")
    print("Two rushes, three skaters", len(text), "bytes")


if __name__ == "__main__":
    main()
