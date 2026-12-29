"""A paired roll intervention, low initial slip and two seconds of active play."""

import hashlib
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from examples.retrieval.calibrate import TrainingIce, seed
from phl_brains.ctu import geometry, install, series
from phl_brains.ctu.protocol import timing

from . import CONTACT, GUIDED
from .calibrate import controller, encode
from .retention import COUNT, design


def position(ice, j):
    group, hand, face, speed, style, roll = design(j)
    rng = np.random.default_rng([292884, group])
    p = seed(ice, hand)
    u = p.hold()
    u[0, 5:8] = [0, rng.uniform(40, 47), hand * rng.uniform(-13, 32)]
    for _ in range(6):
        p, _ = ice.interval(10, u)
    b = p.b.copy()
    b[0, [11, 12, 13, 29, 30, 31]] = [0, 0, speed] * 2
    b[0, 17] = 0.83
    b[0, 35] = roll
    # Place on the same unrolled face normal for the three treatments.
    direction = geometry.rot(b[0, 25:29], [1.0, 0, 0]) * hand * face
    direction[1] = 0
    direction /= max(geometry.length(direction), 0.0001)
    f = p.f.copy()
    f[4:7] = geometry.blade(b[:1])[0][0] + direction * rng.uniform(0.175, 0.205)
    f[5] = 0.076
    f[7:10] = [0, 0, speed] - direction * rng.uniform(0.16, 0.46)
    return ice.begin(f, b, p.spin, p.aim), hand, style, roll


def episode(ice, j):
    p, hand, style, roll = position(ice, j)
    start = np.r_[p.f, p.spin, p.b[0], p.extra[0]].copy()
    start[19 + 46 : 19 + 48] = 0
    start[19 + 50 :] = 0
    samples = [start[None]]
    actions = [np.array([[-1, 0, 0, 0] + [0] * 8], "f")]
    team = controller(p) if style == GUIDED else None
    still = p.hold()
    still[0, :6] = [0, 0, 0, 0, 0, roll]
    elapsed = last = 0
    for k in range(130):
        tail = k >= 60
        n = timing(k)
        if tail:
            u = p.hold()
            u[0, :7] = [0, 0, 0, 0, 0, roll, -12]
        elif team is not None:
            u = team.step(p).copy()
            team.skating.wrists(p, k, u)
            u[0, 5] = roll
        else:
            u = still.copy()
        p, raw = ice.interval(n, u)
        controls = np.tile(np.r_[k, 0, n, int(tail), u[0, :8]], (n, 1)).astype("f")
        controls[:, 1] = np.arange(1, n + 1)
        samples.append(raw[:, :79])
        actions.append(controls)
        contact = np.flatnonzero(np.diff(raw[:, 69], prepend=0) > 0)
        if len(contact):
            last = elapsed + int(contact[-1]) + 1
        elapsed += n
        if k >= 59 and elapsed >= last + 50:
            break
    if elapsed < last + 50:
        raise ValueError("A touch too late in the trial")
    # A quarter of the matched starting positions are reserved as a group.
    check = ((j // 6) % 4) == ((j // 24) % 4)
    return encode(samples, actions, j, style, hand, CONTACT, check)


def collect(dest, count):
    import torch

    version = series.cached_version("B1692")
    runtime, _ = install.installed(version)
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / "holds.npz"
    if out.exists():
        raise ValueError("Choose a new output folder.")
    parts = []
    with TemporaryDirectory(dir=dest) as tmp:
        with TrainingIce(runtime, version.ctu, Path(tmp) / "physics") as ice, torch.inference_mode():
            for j in range(count):
                parts.append(episode(ice, j))
                if (j + 1) % 12 == 0:
                    print("holds", j + 1, flush=True)
    data = np.concatenate(parts).astype("<f4", copy=False)
    with out.open("xb") as stream:
        np.savez_compressed(stream, rows=data)
    print(len(data), hashlib.sha256(data.tobytes()).hexdigest())


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=COUNT)
    args = p.parse_args()
    if args.count not in range(6, COUNT + 1, 6):
        p.error("Use a positive multiple of 6 up to 144.")
    out = args.out.resolve()
    if out.is_relative_to(install.CACHE) or out.is_relative_to(series.ROOT):
        p.error("Use a folder outside the package and runtime.")
    collect(out, args.count)


if __name__ == "__main__":
    main()
