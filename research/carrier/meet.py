"""Test a skating action against the visible trajectory of the puck, net and skaters."""

import numpy as np

from examples.flow import forecast
from examples.flow.course import surface, space
from research.teamplay.traffic import skating


def puck_path(o, t):
    """In the current skater's frame. Decay on the ice and rebound at the round end boards."""
    dt = -np.expm1(-0.30 * t) / 0.30 if o[18] < 0.2 else t
    x = o[15] + o[19] * dt
    z = o[16] + o[20] * dt
    # Convert to rink coordinates for the boards. The same transform works at either end.
    a, b = o[13], o[14]
    X = o[11] + b * x - a * z
    Z = o[12] + a * x + b * z
    depth = np.maximum(0, 0.13 - surface(X, Z))
    dx = X - np.clip(X, -9.0, 9.0)
    dz = Z - np.clip(Z, -33.0, 33.0)
    corr = 1.75 * depth / np.maximum(0.1, np.hypot(dx, dz))
    return x - corr * (b * dx + a * dz), z - corr * (-a * dx + b * dz)


def project(o, heading, previous, options):
    """Feed each possible key combination through the learned skating model."""
    phase = int(round(o[0] * 30)) % 3
    step = (0.03, 0.03, 0.04)[phase]
    spin = np.clip((heading[0] * o[14] - heading[1] * o[13]) / step, -5.5, 5.5)
    n = len(options)
    q = np.broadcast_to(np.array([o[3], o[4], spin, o[5], *previous[:2], *o[6:9]], "f"), (n, 9))
    # Compare continuing the turn with coming out of it in a glide.
    keys = np.repeat(options, 2, axis=0)
    u = keys.copy()
    q = np.repeat(q, 2, axis=0)
    x, z, angle = np.zeros((3, 2 * n), "f")
    points = []
    t = 0.0
    for i in range(4):
        if i == 1:
            u[1::2] = [0, 1, 0, 0, 0]
        if i == 2:
            u[::2, 4] = 0
        f = (phase + i) % 3
        q, d, turn = forecast.update(
            skating(), q, np.full(2 * n, f), np.broadcast_to(u[:, None], (2 * n, 4, 5))
        )
        c, s = np.cos(angle), np.sin(angle)
        x = x + c * d[:, 0] + s * d[:, 1]
        z = z + c * d[:, 1] - s * d[:, 0]
        angle = angle + turn
        t += 0.14 if f == 1 else 0.13
        points.append(np.column_stack([np.full(2 * n, t), x, z, np.sin(angle), np.cos(angle), q[:, :3]]))
    return np.asarray(points)


def evaluate(o, paths):
    """Prefer skating through a catch with room to push again and to turn up ice."""
    t, x, z, s, c, r, f, w = paths.transpose(2, 0, 1)
    px, pz = puck_path(o, t)
    h = o[10]
    rx = (c * (px - x) - s * (pz - z)) * h + 0.50
    rz = s * (px - x) + c * (pz - z) - 0.30
    distance = np.hypot(rx, rz)
    radial = np.maximum(0.0, distance - 2.35) + np.maximum(0.0, 1.1 - distance)
    side = np.maximum(0.0, 0.60 - rz)
    reachable = np.exp(-1.3 * radial**2 - 1.6 * side**2)
    pocket = np.exp(-0.5 * ((rx - 0.25) / 1.17) ** 2 - 0.5 * ((rz - 1.32) / 0.88) ** 2)
    gap = np.minimum(4.0, radial + side)
    speed = np.hypot(r, f)
    A, B = o[13], o[14]
    mx = o[11] + B * x - A * z
    mz = o[12] + A * x + B * z
    up = A * s + B * c
    dist = np.minimum(surface(mx, mz), space(mx, mz))
    penalty = 4.0 * np.maximum(0.0, 0.73 - dist) + 1.15 * np.maximum(0.0, 1.25 - dist)
    for j in (80, 128, 140):
        if 0.0 < o[j + 2] < 10.0:
            clearance = np.hypot(o[j] + t * o[j + 4] - x, o[j + 1] + t * o[j + 5] - z)
            penalty += 1.8 * np.maximum(0.0, 1.20 - clearance)
    # After a hit the free trajectory is unreliable. Shorten the reception horizon
    # and favour skating out with the puck, with enough room for another touch.
    possession = np.clip((0.94 - o[29]) / 0.55, 0.0, 1.0) * np.clip((7.0 - abs(o[22] - o[2])) / 4.0, 0.0, 1.0)
    contact = 1.35 * reachable + 1.2 * pocket - 0.56 * gap
    context = 1 - np.array([[0.06], [0.32], [0.64], [0.86]]) * possession
    meet = (context * contact).sum(0) / context.sum()
    mobility = np.minimum(6.0, np.maximum(f, 0)) + 0.12 * np.minimum(6.0, speed)
    lane = o[32] - np.hypot(mx, 40.26 - mz)
    out = (0.23 + 0.22 * possession) * up + (0.13 + 0.08 * possession) * lane + 0.15 * mobility
    value = 2.5 * meet + out[-2:].mean(0) - 0.07 * np.abs(w[-1]) - penalty.max(0)
    return value.reshape(-1, 2).max(axis=1)
