from __future__ import annotations

from functools import lru_cache

import numpy as np

ALPHA = 0.3009027081243734

COUNT = 160

DRAG = 0.3

FRONT = 39.846

GAIN = 0.0014

GRAVITY = 9.81

H_MAX = 68.0

H_STEP = 0.25

KEEP = 0.997

STEP = 0.01

V_MAX = 26.0

V_MIN = -14.0

V_STEP = 0.5


@lru_cache(maxsize=1)
def _table():
    h = np.arange(0.0, H_MAX + H_STEP / 2.0, H_STEP, dtype="f")
    v = np.arange(V_MIN, V_MAX + V_STEP / 2.0, V_STEP, dtype="f")
    horizontal, vertical = (np.repeat(h, len(v)), np.tile(v, len(h)))
    distance = np.zeros((len(horizontal), COUNT + 1), dtype="f")
    height = np.zeros_like(distance)
    for j in range(COUNT):
        air = np.where(height[:, j] < -0.18, 0.0, vertical)
        speed = np.sqrt(horizontal**2 + air**2)
        excess = np.maximum(0.0, speed - 20.0)
        damping = DRAG * (1.0 + GAIN * excess * excess * excess)
        keep = np.maximum(0.0, 1.0 - damping * STEP)
        horizontal *= keep
        vertical = (vertical - STEP * GRAVITY) * keep
        distance[:, j + 1] = distance[:, j] + STEP * horizontal
        height[:, j + 1] = height[:, j] + STEP * vertical
    return (distance, height, horizontal, vertical, len(v))


def _travel(radial, speed, lift):
    """Return raw vertical displacement, seconds and horizontal feasibility."""
    d, y, end_speed, end_lift, nv = _table()
    u = np.clip(speed, 0.0, H_MAX) / H_STEP
    v = (np.clip(lift, V_MIN, V_MAX) - V_MIN) / V_STEP
    i, j = (u.astype(int), v.astype(int))
    i = np.minimum(i, int(H_MAX / H_STEP) - 1)
    j = np.minimum(j, nv - 2)
    a, b = (u - i, v - j)
    weights = np.stack([(1.0 - a) * (1.0 - b), a * (1.0 - b), (1.0 - a) * b, a * b], -1)
    keys = (i * nv + j)[:, None] + np.array([0, nv, 1, nv + 1])

    def sample(tab, step):
        return (weights * tab[keys, step[:, None]]).sum(-1)

    lo = np.zeros(len(radial), dtype=int)
    hi = np.full_like(lo, COUNT)
    last = sample(d, hi)
    for _ in range(COUNT.bit_length()):
        mid = (lo + hi) // 2
        move = sample(d, mid) < radial
        lo = np.where(move, mid, lo)
        hi = np.where(move, hi, mid)
    left, right = (sample(d, lo), sample(d, hi))
    f = ((radial - left) / np.maximum(1e-08, right - left)).clip(0.0, 1.0)
    height = (1.0 - f) * sample(y, lo) + f * sample(y, hi)
    time = (lo + f) * STEP
    gap = np.maximum(0.0, radial - last)
    after = (end_speed[keys] * weights).sum(-1)
    scale = gap / np.maximum(after, 1e-06)
    reachable = (
        (scale * ALPHA < 1.0)
        & (speed > 0.0)
        & (speed <= H_MAX)
        & (lift >= V_MIN)
        & (lift <= V_MAX)
        & (radial >= 0.0)
    )
    scale = np.minimum(scale, 0.9999 / ALPHA)
    tail = STEP * np.log1p(-ALPHA * scale) / np.log(KEEP)
    height += (end_lift[keys] * weights).sum(-1) * scale - GRAVITY * (tail - scale) / ALPHA
    return (height, time + tail, reachable)


def plane(origin, velocity, side, z=FRONT):
    """Batched world XYZ -> world x, raw y, seconds, direct reachability.

    z is the desired attack-aligned plane, e.g. 39.846 for either goal.
    Pass arrays shaped (N,3), (N,3), (N,). z may be a scalar or shape (N,).
    Negative y means probable ice contact. Clamp it only for rolling shots.
    """
    p = np.asarray(origin, dtype="f")
    v = np.asarray(velocity, dtype="f")
    team = np.asarray(side, dtype="f")
    depth = np.asarray(z, dtype="f") - p[:, 2] * team
    forward = v[:, 2] * team
    travel = np.maximum(0.0, depth) / np.maximum(1e-05, forward)
    speed = np.hypot(v[:, 0], v[:, 2])
    height, eta, valid = _travel(speed * travel, speed, v[:, 1])
    x = p[:, 0] + v[:, 0] * travel
    return (x, p[:, 1] + height, eta, valid & (depth >= 0.0) & (forward > 0.0))


def vertical(origin, target, speed):
    """Batched low-arc solution for a world XYZ target and horizontal speed.

    Returns velocity (N,3), seconds and feasibility. Solving y uses the
    exact horizontal travel factor as a derivative and corrects for changing
    drag each iteration. A failure flag means the direct solution is outside
    the modeled velocity domain or the residual exceeds 4 cm.
    """
    p = np.asarray(origin, dtype="f")
    target = np.asarray(target, dtype="f")
    pace = np.broadcast_to(np.asarray(speed, dtype="f"), (len(p),))
    delta = target - p
    distance = np.hypot(delta[:, 0], delta[:, 2])
    scale = np.maximum(0.001, distance / np.maximum(pace, 0.01))
    lift = (delta[:, 1] / scale + 0.5 * GRAVITY * scale).clip(V_MIN, V_MAX)
    slope = scale
    old, base = lift, delta[:, 1]
    for iteration in range(7):
        rise, _, _ = _travel(distance, pace, lift)
        if iteration:
            change = lift - old
            secant = (rise - base) / np.where(abs(change) < 1e-05, 1.0, change)
            slope = np.where(abs(change) < 1e-05, slope, secant.clip(0.18 * scale, 1.5 * scale))
        old, base = (lift, rise)
        lift = (lift + (delta[:, 1] - rise) / slope).clip(V_MIN, V_MAX)
    rise, eta, valid = _travel(distance, pace, lift)
    velocity = np.stack([delta[:, 0] / scale, lift, delta[:, 2] / scale], -1).astype("f")
    valid &= (distance > 0.001) & (abs(delta[:, 1] - rise) <= 0.04)
    return (velocity, eta, valid)
