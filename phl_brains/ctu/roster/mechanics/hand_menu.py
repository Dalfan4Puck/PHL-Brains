from __future__ import annotations

import numpy as np

import phl_brains.ctu.roster.mechanics.motions as motions
import phl_brains.ctu.roster.team.giving as giving
from phl_brains.ctu.roster.contact import physical

FADE = np.array(
    [
        0.0181760024279356,
        0.06860800832509995,
        0.1451520025730133,
        0.24166402220726013,
        0.35200002789497375,
        0.4700160026550293,
        0.5895680785179138,
        0.7045120596885681,
        0.8087040185928345,
        0.8960000276565552,
        0.960256040096283,
        0.9953279495239258,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
    ],
    dtype="<f4",
)

RATE = np.array([1.0, 4.900000095367432, 6.699999809265137], dtype="<f4")

STEPS = 40

T = np.array(
    [
        0.30000001192092896,
        0.6000000238418579,
        0.9000000357627869,
        1.2000000476837158,
        1.5,
        1.8000000715255737,
        2.1000001430511475,
        2.4000000953674316,
        2.700000047683716,
        3.0,
        3.3000001907348633,
        3.6000001430511475,
        3.9000000953674316,
        4.200000286102295,
        4.5,
        4.800000190734863,
        5.100000381469727,
        5.400000095367432,
        5.700000286102295,
        6.0,
        6.300000190734863,
        6.600000381469727,
        6.900000095367432,
        7.200000286102295,
        7.500000476837158,
        7.800000190734863,
        8.100000381469727,
        8.40000057220459,
        8.700000762939453,
        9.0,
        9.300000190734863,
        9.600000381469727,
        9.90000057220459,
        10.200000762939453,
        10.5,
        10.800000190734863,
        11.100000381469727,
        11.40000057220459,
        11.700000762939453,
        12.0,
    ],
    dtype="<f4",
)

WEIGHT = np.array(
    [
        0.6200000047683716,
        0.6000000238418579,
        0.5199999809265137,
        0.07000000029802322,
        0.14000000059604645,
        0.25,
        0.12999999523162842,
        4.0,
        4.0,
        0.6499999761581421,
        0.3400000035762787,
        0.3400000035762787,
        0.28999999165534973,
        2.25,
        2.25,
        0.5,
        1.2999999523162842,
        1.2999999523162842,
        0.4300000071525574,
        0.3400000035762787,
        0.5199999809265137,
        2.0999999046325684,
    ],
    dtype="<f4",
)


def rows(lib, x, k, ex):
    d = np.sum(np.square(lib["obs"] - x) * WEIGHT, axis=1)
    d[lib["source"] == ex] = 1000000.0
    direction = lib["direction"]

    def pull(mask):
        v = np.where(mask, d, 10000000.0)
        ids = np.argpartition(v, k)[:k]
        return ids[np.argsort(v[ids], kind="stable")]

    sample = np.column_stack(
        [pull(direction < -0.32), pull(direction > 0.32), pull(np.abs(direction) <= 0.32)]
    )
    chosen = sample.reshape(-1)[:k]
    if np.any(d[chosen] >= 1000000.0):
        raise ValueError("Excluded game leaked into proposed motions")
    return chosen


def retime(poses, time):
    """Bounded piecewise cubic between observed poses without overshoot at a reversal."""
    interval = np.diff(poses, axis=1)
    d = np.zeros_like(poses)
    a, b = (interval[:, :-1], interval[:, 1:])
    same = a * b > 0
    d[:, 1:-1] = np.divide(2 * a * b, a + b, out=np.zeros_like(a), where=same)
    d[:, 0] = interval[:, 0]
    d[:, -1] = interval[:, -1]
    at = time.clip(0.0, poses.shape[1] - 1.0)
    lo = np.minimum(at.astype(int), poses.shape[1] - 2)
    t = (at - lo)[..., None]
    mix = t * t * (3.0 - 2.0 * t)
    n = np.arange(len(poses))[:, None]
    return (
        (1.0 - mix) * poses[n, lo]
        + mix * poses[n, lo + 1]
        + t * (1.0 - t) * ((1.0 - t) * d[n, lo] - t * d[n, lo + 1])
    ).astype("f")


def changes(poses, grip):
    source = poses[:, :13].copy()
    ahead = poses[:, 2:15] - source
    p = np.repeat(source, 4, axis=0)
    lead = np.repeat(ahead, 4, axis=0)
    style = np.arange(len(p)) % 4
    coefficient = np.array([0.0, 0.56, 0.83, 0.34], "f")[style]
    p[:, :, 1:] += coefficient[:, None, None] * lead[:, :, 1:]
    rate = np.array([1.0, 1.0, 1.17, 0.89], "f")[style, None]
    curve = retime(p, rate * T)
    curve[:, :, 0] = np.rint(curve[:, :, 0])
    relative = (grip - p[:, 0])[:, None, :]
    follow = np.array([0.2, 0.9, 0.64, 0.1], "f")[style, None]
    w = 1.0 - follow * np.minimum(1.0, T[None, :] / 6.0)
    curve += relative * w[..., None]
    return curve


def candidates(z, u, lib, phase, n=12, ex=-1):
    if u.shape != (4, 8) or z.shape != (76,):
        raise ValueError("Need current state and only the four committed skating controls")
    f, b = (z[:12], z[12:60])
    h = b[1]
    base = motions.grip(z) * np.array([h, 1.0, h], "f")
    x = giving.context(f, b, base)
    ids = rows(lib, x, n, ex)
    paths = changes(lib["pose"][ids], base)
    canon = physical(u, h)
    nominal = np.vstack([canon, np.repeat(canon[-1:], 4, axis=0)])
    predicted = motions.clock(base, nominal, phase, STEPS)
    original = predicted[:, 5:]
    blend = np.tile(np.array([0.14, 0.24, 0.5, 0.79], "f"), n)[:, None]
    correction = FADE[None, :] * (1.0 - blend * np.exp(-T[None, :] / 7.0))
    paths = original[None] + correction[..., None] * (paths - original[None])
    k = np.broadcast_to(base, (1, STEPS, 3))
    paths = np.concatenate([original[None], k, paths], axis=0)
    paths = np.clip(paths, *motions.LIMITS)
    paths[:, :, 0] = np.rint(paths[:, :, 0])
    prev = base
    for t in range(STEPS):
        paths[:, t] = np.clip(paths[:, t], prev - RATE, prev + RATE)
        prev = paths[:, t]
    out = np.broadcast_to(predicted, (len(paths), STEPS, 8)).copy()
    out[:, :, 5:] = paths
    return (physical(out, h), ids)
