"""Practice puck approaches near the net in a one-skater CTU sandbox.

The first three positions were supplied by Claude in the PHL Brains room.
Other positions are synthetic. This is an isolated movement check. It never
reads a scheduled start, private game or other player's controller.
"""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from phl_brains import CONTROLS, compile_brain
from phl_brains.ctu import geometry, install, score, series, skater
from phl_brains.ctu.protocol import timing

from .calibrate import TrainingIce, seed


def turn(q, t):
    a, b, c, d = q
    s = np.sin(t / 2)
    co = np.cos(t / 2)
    return [co * a + s * c, co * b + s * d, co * c - s * a, co * d - s * b]


def netcases(n, key=4281):
    cases = [(6.8, 41.6, -3.9, 41.5), (2.5, 39.4, -2.3, 39.9), (-6.9, 41.8, 3.8, 40.0)]
    for x, z, a, b in cases:
        yield (x, z, a, b, 0, 0, 1)
    if n <= 3:
        return
    rng = np.random.default_rng(key)
    for j in range(n - 3):
        s = rng.choice([-1, 1])
        end = rng.choice([-1, 1])
        if j % 4 < 2:
            x = s * rng.uniform(3.0, 8.0)
            tx = -s * rng.uniform(2.5, 6.0)
            z = end * rng.uniform(38.9, 42.8)
            tz = end * rng.uniform(39.3, 42.15)
        elif j % 4 == 2:
            x = rng.uniform(-3.4, 3.4)
            tx = rng.uniform(-3.8, 3.8)
            z = end * rng.uniform(30.8, 38.2)
            tz = end * rng.uniform(43.0, 46.0)
            if rng.random() < 0.36:
                x, z, tx, tz = tx, tz, x, z
        else:
            x = rng.uniform(-6.8, 6.8)
            tx = rng.uniform(-6.4, 6.4)
            z = end * rng.uniform(33.8, 38)
            tz = end * rng.uniform(34, 38.5)
            if abs(x - tx) < 3.5:
                tx = (-1 if x > 0 else 1) * 5.1
        yield (x, z, tx, tz, rng.uniform(-0.82, 0.82), rng.uniform(0.0, 5.5), rng.choice([-1, 1]))


def setup(ice, c):
    x, z, a, b, offset, speed, hand = c
    angle = np.arctan2(a - x, b - z) + offset
    p = seed(ice, hand)
    u = p.hold()
    for _ in range(4):
        p, _ = ice.interval(10, u)
    s = p.b.copy()
    # Rotate the skater and stick together. Keep them on the same forehand.
    for pos in [4, 22]:
        dx, dz = s[0, [pos, pos + 2]]
        s[0, [pos, pos + 2]] = [
            x + np.cos(angle) * dx + np.sin(angle) * dz,
            z + np.cos(angle) * dz - np.sin(angle) * dx,
        ]
        s[0, pos + 3 : pos + 7] = turn(s[0, pos + 3 : pos + 7], angle)
        s[0, [pos + 7, pos + 9]] = [np.sin(angle) * speed, np.cos(angle) * speed]
    f = p.f.copy()
    f[4:10] = [a, 0.076, b, 0, 0, 0]
    return ice.begin(f, s, p.spin, p.aim)


roles = np.array([1] + [0] * 9)


def run_case(ice, player, c, seconds=5):
    p = setup(ice, c)
    m = (0.0,) * 8
    frames = [p]
    tape = []
    # Outside an entry's explicit overrides, hold a low blade and coast.
    for j in range(seconds * 30):
        u = p.hold()
        u[0, :8] = [0, 0, 0, 0, 0, 0, 51, 12 * c[-1]]
        v = skater.view(p.b, p.b, p.f[4:10], roles, 0, u[0], j, seconds * 30)
        a = player.step(v, m)
        for k, key in enumerate(CONTROLS):
            if key in a.assigned:
                u[0, k] = a.controls[key]
        m = a.memory
        p, r = ice.interval(timing(j), u)
        tape.append(r)
        frames.append(p)
        if p.f[11] or p.extra[0, 3] > 0.003:
            break
    raw = np.concatenate(tape)
    b, h = score.samples(frames, raw)
    stick = geometry.blade(b[:, 0])[0]
    dist = geometry.length(stick - raw[:, 4:7])
    ix = np.flatnonzero((h[:, 0, 0] > 0) & (h[:, 0, 1] > 0.003))
    # time, net ticks before first touch, closest, traveled
    t = int(ix[0]) + 1 if len(ix) else len(raw)
    xy = b[:t, 0][:, [4, 6]]
    return [
        int(len(ix) > 0),
        t * 0.01,
        (h[:t, 0, 3] > 0).sum() * 0.01,
        dist[:t].min(),
        geometry.length(np.diff(xy, axis=0)).sum(),
    ]


def probe(ice, player, extra, key):
    scores = []
    for j, c in enumerate(netcases(extra + 3, key)):
        row = run_case(ice, player, c)
        if j < 3:
            print(
                f"{player.name} example {j + 1} · touch {row[0]} · {row[1]:.2f} s elapsed · {row[2]:.2f} s on net"
            )
        else:
            scores.append(row)
    if not scores:
        return
    q = np.asarray(scores)
    kind = np.arange(len(q)) % 4
    for label, s in [
        ("all", q),
        ("across", q[kind < 2]),
        ("behind", q[kind == 2]),
        ("in front", q[kind == 3]),
    ]:
        if len(s):
            print(
                f"{player.name} {label} · {int(s[:, 0].sum())}/{len(s)} reached · {(s[:, 2] > 0).sum()} with net contact · mean {s[:, 1].mean():.3f} s · mean {s[:, 4].mean():.3f} m"
            )
    return q


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("entries", nargs="+", type=Path)
    p.add_argument(
        "--extra", type=int, default=96, help="Additional randomized starts after three examples."
    )
    p.add_argument("--seed", type=int, default=4281)
    a = p.parse_args()
    if a.extra < 0 or a.seed < 0:
        p.error("Supply a nonnegative count and seed.")
    players = [compile_brain(path.read_bytes()) for path in a.entries]
    version = series.cached_version("B1692")
    runtime, _ = install.installed(version)
    with TemporaryDirectory() as tmp:
        with TrainingIce(runtime, version.ctu, Path(tmp) / "physics") as ice:
            for player in players:
                probe(ice, player, a.extra, a.seed)


if __name__ == "__main__":
    main()
