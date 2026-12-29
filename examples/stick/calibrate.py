"""Measure wrist response in synthetic single-skater CTU drills.

Training only. No match starts, replays, other people's entries or account data.
All samples are numerical. Tick zero is the initial observation and has no action.
"""

import hashlib
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from examples.retrieval.calibrate import TrainingIce, seed
from phl_brains.ctu import geometry, install, series
from phl_brains.ctu.protocol import timing

from . import (
    ACTIVE,
    COL,
    CONTACT,
    FREE,
    HEADER,
    HOUSE,
    RANDOM,
    RECEPTION,
    STYLES,
    SWEEP,
)


def unit(x):
    return x / np.maximum(np.linalg.norm(x), 1e-5)


def pose(ice, rng, j, style, kind):
    hand = 1 if j % 2 == 0 else -1
    direction = -1 if (j // 2) % 2 == 0 else 1
    speed = float(rng.uniform(0, 8))
    if j % 31 == 0:
        speed = 0.0
    if j % 31 == 1:
        speed = 8.0
    duration = int(rng.integers(3, 13))
    span = rng.uniform(40, 120)
    original = -direction * span / 2 if style == SWEEP else float(rng.uniform(-44, 44))
    pitch = float(rng.uniform(35, 54))
    roll = int(rng.integers(-3, 4))
    p = seed(ice, hand)
    u = p.hold()
    u[0, 5:8] = [roll, pitch, hand * original]
    for _ in range(6):
        p, _ = ice.interval(10, u)
    b = p.b.copy()
    b[0, [11, 12, 13, 29, 30, 31]] = [0, 0, speed] * 2
    b[0, 17] = rng.uniform(0.36, 1)
    center = geometry.blade(b[:1])[0][0].copy()
    # Local horizontal normal to the blade, using its actual scroll notch.
    theta = np.deg2rad(12.5 * b[0, 35])
    face = geometry.rot(b[0, 25:29], [np.cos(theta), np.sin(theta), 0.0]) * hand
    face[1] = 0
    face = unit(face)
    target = center.copy()
    target[1] = 0.076
    # Free puck stays parked far from the controlled skater.
    f = p.f.copy()
    f[4:10] = [16, 0.076, -9, 0, 0, 0]
    if kind == CONTACT:
        side = direction if style == SWEEP else rng.choice([-1, 1])
        approach = side * face
        if style == RECEPTION:
            incoming = float(rng.uniform(2, 15))
            dt = float(rng.uniform(0.10, 0.33))
            approach = unit(approach + [rng.uniform(-0.35, 0.35), 0, rng.uniform(-0.45, 0.45)])
            f[4:7] = target + (incoming * dt + 0.16) * approach + [0, 0, speed * dt]
            f[7:10] = -incoming * approach
        else:
            f[4:7] = target + approach * rng.uniform(0.145, 0.215)
            f[7:10] = np.array([0, 0, speed]) - rng.uniform(0.05, 1.6) * approach
    p = ice.begin(f, b, p.spin, p.aim)
    return p, [original, direction * span, duration, pitch, roll, speed]


def controller(p):
    from phl_brains.ctu import house
    from phl_brains.ctu.openings import Opening

    # Synthetic, straight-line prehistory. No published test poses or footage.
    rows = np.arange(-33, 1, dtype="f")
    dt = rows[:, None] / 30
    f = np.repeat(p.f[None], 34, axis=0)
    b = np.repeat(p.b[None], 34, axis=0)
    f[:, 0] = f[:, 2] = rows
    f[:, 4:7] += dt * f[:, 7:10]
    for xyz in [4, 22]:
        b[:, 0, xyz : xyz + 3] += dt * b[:, 0, 11:14]
    history = Opening("training", "carry", 0, f, b, np.array([1] + [0] * 9), p.spin, "1v0")
    team = house.load()
    team.skating.assign(1)
    team.begin(history)
    return team


def trial(ice, j, kind, style):
    rng = np.random.default_rng([37271, j, style, 1 if kind == CONTACT else 0])
    p, params = pose(ice, rng, j, style, kind)
    begin, span, duration, pitch, roll, speed = params
    hand = p.b[0, 1]
    if style == HOUSE:
        team = controller(p)
    # Reading input from this row would look ahead. Zero has no preceding action.
    initial = np.r_[p.f, p.spin, p.b[0], p.extra[0]].copy()
    initial[19 + 46 : 19 + 48] = 0
    initial[19 + 50 :] = 0
    samples = [initial[None]]
    actions = [np.array([[-1, 0, 0, 0] + [0] * 8], "f")]
    u = p.hold()
    n = 0
    last = 0
    delta = np.zeros(2)
    target = np.array([pitch, begin])
    release = float(rng.uniform(18, 51))
    sweep_roll = rng.integers(-4, 5)
    wait = int(rng.integers(0, 5))
    next_wrist = 0
    slide = rng.random() < 0.09
    for k in range(ACTIVE + 75):
        tail = k >= ACTIVE
        count = timing(k)
        if tail:
            u[0, :8] = [0, 0, 0, 0, 0, 0, -12, u[0, 7]]
        elif style == HOUSE:
            # Closed loop. Re-evaluate the current house player after the noisy action.
            u = team.step(p).copy()
            # Keep the decision state current, including any planned fine wrist path.
            team.skating.wrists(p, k, u)
            delta = delta * 0.72 + rng.normal(0, [0.86, 1.55])
            u[0, 6:8] = np.clip(u[0, 6:8] + delta, [-25, -92.5], [80, 92.5])
        else:
            if k % 8 == 0:
                u[0, :5] = [
                    rng.choice([-1, 0, 1], p=[0.14, 0.72, 0.14]),
                    rng.choice([-1, 0, 1], p=[0.07, 0.31, 0.62]),
                    rng.random() < 0.45,
                    slide and k < 15,
                    rng.random() < 0.085,
                ]
            if style == SWEEP:
                progress = np.clip((k + 1 - wait) / duration, 0, 1)
                yaw = begin + span * progress
                u[0, 5:8] = [
                    sweep_roll if progress > 0.25 else roll,
                    pitch + (release - pitch) * progress,
                    hand * yaw,
                ]
            elif style == RECEPTION and k < 12:
                u[0, 5:8] = [roll, pitch, hand * begin]
            else:
                if k >= next_wrist:
                    target = rng.uniform([18, -83], [63, 83])
                    if rng.random() < 0.09:
                        target[0] = rng.uniform(-10, 20)
                    roll = int(rng.integers(-4, 5))
                    next_wrist = k + int(rng.integers(2, 12))
                aim = u[0, 6:8] * np.array([1, hand])
                aim = aim + np.clip(target - aim, [-9, -17], [9, 17])
                u[0, 5:8] = [roll, aim[0], aim[1] * hand]
        p, raw = ice.interval(count, u)
        controls = np.tile(np.r_[k, 0, count, int(tail), u[0, :8]], (count, 1)).astype("f")
        controls[:, 1] = np.arange(1, count + 1)
        samples.append(raw[:, :79])
        actions.append(controls)
        touching = np.flatnonzero(np.diff(raw[:, 69], prepend=0) > 0)
        if len(touching):
            last = n + int(touching[-1]) + 1
        n += count
        if k + 1 >= ACTIVE and n >= last + 50:
            break
    if n < last + 50:
        raise ValueError("A touch too close to the end of the episode")
    return encode(samples, actions, j, style, hand, kind, (j // 4) % 5 == 4)


def encode(samples, actions, j, style, hand, kind, check):
    """Save measured physics and per-tick action deltas in the stick table schema."""
    state = np.concatenate(samples)
    control = np.concatenate(actions)
    b = state[:, 19:]
    actual = b[:, [35, 48, 49]]
    blade, v = geometry.blade(b)
    impulse = b[:, [50, 51, 54, 55, 56, 46, 47]].copy()
    middle = control[:, 1] > 1
    impulse[middle] -= impulse[np.flatnonzero(middle) - 1]
    if impulse.min() < -1e-5:
        raise ValueError("Invalid collision difference")
    constant = np.tile([j, check, style, hand], (len(b), 1))
    data = np.column_stack(
        (
            constant,
            np.arange(len(b)),
            control,
            b[:, 4:18],
            b[:, [19, 20, 21, 3]],
            b[:, 22:35],
            actual,
            blade,
            v,
            state[:, 4:10],
            state[:, 12:19],
            impulse.clip(0),
        )
    ).astype("f")
    if data.shape[1] != len(HEADER) or not np.isfinite(data).all():
        raise ValueError("Bad calibration data")
    if kind == FREE and impulse.any():
        raise ValueError("Unexpected free contact")
    return data


def inspect(data, kind):
    if data.ndim != 2 or data.shape[1] != len(HEADER) or not np.isfinite(data).all():
        raise ValueError("Invalid shape or values")

    def c(k):
        return data[:, COL[k]]

    starts = np.flatnonzero(c("tick") == 0)
    if not np.array_equal(c("episode")[starts], np.arange(len(starts))):
        raise ValueError("Expected consecutive episodes")
    for a, e in zip(starts, [*starts[1:], len(data)], strict=True):
        rows = data[a:e]
        ix = slice(a, e)
        if np.any(rows[:, :4] != rows[0, :4]) or not np.array_equal(c("tick")[ix], np.arange(e - a)):
            raise ValueError("Broken split or clock")
        contact = np.flatnonzero(c("touch")[ix] > 0)
        if len(contact) and (kind == FREE or e - a - 1 - contact[-1] < 50):
            raise ValueError("Unexpected or truncated contact")
        if len(rows) < 121:
            raise ValueError("Short calibration")
    for style in np.unique(c("style")):
        mask = c("style") == style
        opportunities = c("episode")[mask & (c("tick") == 0)]
        hits = np.unique(c("episode")[mask & (c("touch") > 0)])
        print(
            kind,
            STYLES[int(style)],
            len(opportunities),
            "episodes",
            len(hits),
            "with contact",
            int(c("back")[mask].sum()),
            "back",
            int(c("fore")[mask].sum()),
            "fore",
            flush=True,
        )
    print(
        kind, data.shape, hashlib.sha256(data.astype("<f4", copy=False).tobytes()).hexdigest(), flush=True
    )


def collect(dest, kind, count):
    import torch

    version = series.cached_version("B1692")
    runtime, _ = install.installed(version)
    dest.mkdir(parents=True, exist_ok=True)
    output = dest / (kind + ".npz")
    if output.exists():
        raise ValueError("Choose a new destination")
    groups = [RANDOM, SWEEP] if kind == FREE else [RANDOM, SWEEP, RECEPTION, HOUSE]
    with TemporaryDirectory(dir=dest) as temp:
        pieces = []
        with TrainingIce(runtime, version.ctu, Path(temp) / "train") as ice, torch.inference_mode():
            for style in groups:
                for k in range(count):
                    result = trial(ice, len(pieces), kind, style)
                    pieces.append(result)
                    if (k + 1) % 20 == 0:
                        print(kind, STYLES[style], k + 1, flush=True)
    data = np.concatenate(pieces, axis=0)
    inspect(data, kind)
    with output.open("xb") as stream:
        np.savez_compressed(stream, rows=data.astype("<f4", copy=False))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-style", type=int, default=160)
    parser.add_argument("--kind", choices=[FREE, CONTACT, "both"], default="both")
    a = parser.parse_args()
    dest = a.out.resolve()
    if (
        dest.is_relative_to(install.CACHE)
        or dest.is_relative_to(series.ROOT)
        or not 1 <= a.per_style <= 2000
    ):
        parser.error(
            "Use an output folder outside the game cache and package, 1 to 2000 episodes per style."
        )
    for kind in [FREE, CONTACT] if a.kind == "both" else [a.kind]:
        collect(dest, kind, a.per_style)


if __name__ == "__main__":
    main()
