"""Optional CTU S5 skating practice for fitting the local motion predictor.

Uses synthetic skating exercises with no replay, team policy, or public bench start.
Keep fresh calibration and match scores separate. The official match runner always
starts its own engine for each shift and never uses this training-only class.
"""

import gzip
import time
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from phl_brains.ctu import geometry as geo
from phl_brains.ctu import install, series
from phl_brains.ctu.rink import Ice


class TrainingIce(Ice):
    """This local fitting drill measures every warmup and arbitrary command interval.
    Official comparisons always run in a fresh, single-leg Ice."""

    total = 0

    def begin(self, *a, **kw):
        p = super().begin(*a, **kw)
        self.total += 55
        return p

    def interval(self, n, *a, **kw):
        p = super().interval(n, *a, **kw)
        self.total += n
        return p

    def certify(self):
        import re

        text = self.log.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"CTU done s5 (\d+) ticks, (\d+)/(\d+) mass pairs, .*? cage ([\d.]+)", text)
        if (
            self.proc.returncode
            or "Exception:" in text
            or not m
            or any(
                s not in text
                for s in (
                    f"CTU {self.version} s5 hooks 19, server physics True, listening False",
                    "CTU registry meshes 40 puck 2",
                    "CTU tick 25",
                )
            )
        ):
            raise ValueError("Check practice physics log")
        if int(m[1]) != self.total or m[2] != m[3] or m[4] != "1.05000":
            raise ValueError("Unexpected practice totals")
        print("Training physics validated", self.total, "ticks")
        return self.total


def seed(ice, hand=1, virtual=(13, 0.077, 0), speed=0):
    b = np.zeros((10, 48), "f")
    b[0, [0, 1, 5, 10, 13, 17, 22, 23, 24, 25, 28]] = [
        1,
        hand,
        0.037,
        1,
        speed,
        1,
        -0.2 * hand,
        0.72,
        0.5,
        0.29,
        0.957026,
    ]
    b[0, 31] = speed
    f = np.zeros(12, "f")
    f[4:7] = virtual
    spin = np.array([0, 0, 0, 1.0, 0.0, 0.0, 0.0], "f")
    aim = np.zeros((10, 2), "f")
    aim[0] = [51, 12 * hand]
    return ice.begin(f, b, spin, aim)


def local(a):
    r, f = geo.body_axes(a)
    v = geo.vector(geo.flat(a[..., 11:14]), r, f)
    return np.column_stack((v, a[:, 15], a[:, 17], a[:, 19:22]))


def interval_rows(b, u):
    before, after = local(b[:, 0]), local(b[:, -1])
    rows = np.column_stack(
        (
            before / np.array([3, 6, 2, 1, 1, 1, 1]),
            u[:, :5],
            (after[:, :3] - before[:, :3]) * np.array([1.0, 2.0, 2.0]),
        )
    ).astype("f")
    if not np.isfinite(rows).all() or np.abs(rows).max() >= 30:
        raise ValueError("Unexpected movement")
    return rows


def collect(ice, fit):
    episodes = 480 if fit else 112
    rng = np.random.default_rng(2151 if fit else 1467)
    start = time.perf_counter()
    saved = []
    for k in range(episodes):
        p = seed(ice, 1)
        u = p.hold()
        for i in range(5):
            p, _ = ice.interval(10, u)
        b = p.b.copy()
        if fit:
            b[0, 13] = b[0, 31] = rng.uniform(-4.5, 8.4) if k % 3 else rng.uniform(5.0, 8.8)
            b[0, 11] = b[0, 29] = rng.uniform(-1.7, 1.7) if k % 4 else rng.uniform(-4.0, 4.0)
        else:
            b[0, 13] = b[0, 31] = rng.uniform(-4, 8)
            b[0, 11] = b[0, 29] = rng.uniform(-1.7, 1.7)
        b[0, 15] = rng.uniform(-2.8, 2.8)
        b[0, 17] = rng.random()
        p = ice.begin(p.f, b, p.spin, p.aim)
        next_action = 0
        for i in range(43):
            if i >= next_action:
                u[0, :5] = [
                    rng.integers(-1, 2),
                    rng.choice([-1, 0, 1], p=[0.24, 0.22, 0.54]),
                    rng.integers(2),
                    rng.random() < (0.21 if fit else 0.11),
                    rng.random() < (0.23 if fit else 0.12),
                ]
                next_action = i + rng.integers(1, 11)
            after, w = ice.interval(10, u)
            states = np.concatenate([p.b[None, 0], w[:, 19 : 19 + 48]])
            if np.max(np.abs(states[:, [4, 6]])) >= 19 or states[:, 3].max() > 0:
                break
            saved.append((states, u[0].copy()))
            p = after
        if k % 100 == 0:
            print(k, len(saved), round(time.perf_counter() - start, 1))
    d, t = map(np.stack, zip(*saved))

    return interval_rows(d, t)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, required=True, help="New directory. Never overwrite the released tables."
    )
    a = parser.parse_args()
    dest = a.out.resolve()
    if dest.exists() or dest.is_relative_to(install.CACHE) or dest.is_relative_to(series.ROOT):
        parser.error("Use a fresh folder outside the game cache and package.")
    version = series.cached_version("B1692")
    runtime, _ = install.installed(version)
    dest.mkdir(parents=True)
    for name in ("fit", "check"):
        with TemporaryDirectory(dir=dest) as scratch:
            with TrainingIce(runtime, version.ctu, Path(scratch) / "physics") as ice:
                rows = collect(ice, name == "fit")
        with (
            (dest / (name + ".csv.gz")).open("xb") as track,
            gzip.GzipFile(filename="", mode="wb", fileobj=track, mtime=0) as out,
        ):
            np.savetxt(out, rows, fmt="%.9g", delimiter=",")
        print(name, len(rows), "intervals")


if __name__ == "__main__":
    main()
