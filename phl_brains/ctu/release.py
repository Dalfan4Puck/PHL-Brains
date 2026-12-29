"""Velocity right after release, regardless of the distance to either net."""

import numpy as np

from .geometry import blade, flat, length

# Fixed projection plane from the house shot lab, used only for diagnostics.
PLANE = 39.846


def detect(q):
    """Definition frozen before branch collection. Never an inference input.

    A real impulse, lasting separation, acceleration and a speed advantage
    over the skater distinguish a shot from carrying the puck or a flyby.
    Angles toward the net and minimum distance are *separate* measurements.
    """
    if q.shape[-1] != 76 or q.shape[-2] < 13:
        raise ValueError("Expected a trace with a complete release window")
    speed = length(flat(q[..., 7:10]))
    gap = length(blade(q[..., 12:60])[0] - q[..., 4:7])
    pace = length(flat(q[..., 23:26]))
    J = q[..., 58]
    J = np.where(J > 0.002, J, 0.0)
    G = q[..., 11] != 0
    total = np.cumsum(J, -1)
    delta = np.diff(speed, axis=-1, prepend=speed[..., :1])
    gain = np.cumsum(np.maximum(0.0, delta) * (J > 0), -1)
    t = np.arange(1, q.shape[-2] - 8)
    start = np.maximum(0, t - 13)
    window = t[:, None] + np.arange(-12, 1)[None]
    window = np.maximum(0, window)
    played = np.cumsum(G, -1)
    valid = (
        (J[..., t] > 0)
        & (played[..., t + 8] == 0)
        & (total[..., t + 8] == total[..., t])
        & (gap[..., t + 8] >= 0.90)
    )
    enough = (total[..., t] - total[..., start] >= 0.12) & (J[..., window].max(-1) >= 0.03)
    energy = (gain[..., t] - gain[..., start] > 2.1) & (
        speed[..., t + 4] - speed[..., np.maximum(0, window - 1)].min(-1) > 2.1
    )
    strong = (
        valid & enough & energy & (speed[..., t + 4] >= 14.0) & (speed[..., t + 4] - pace[..., t] > 3.1)
    )
    hit = np.where(strong, t, -1).max(-1)
    best = np.where(valid, t, -1).max(-1)
    choice = np.where(hit > 0, hit, best)
    return choice, hit > 0


def describe(q):
    shape = q.shape[:-2]
    z = q.reshape(-1, *q.shape[-2:])
    chosen, strong = detect(z)
    idx = np.arange(len(z))
    # A failed try has no measured free release. Preserve the actual
    # final puck motion to penalize predicting launch on a miss.
    k = np.where(chosen > 0, chosen + 3, z.shape[1] - 1)
    points = z[idx, k]
    v = points[:, 7:10]
    r = points[:, 4:7]
    sig = z[:, 0, 12]
    forward = sig * v[:, 2]
    depth = PLANE - sig * r[:, 2]
    eta = depth / np.maximum(forward, 0.10)
    wide = r[:, 0] + eta * v[:, 0]
    towards = strong & (forward > 7.0) & (depth > 1.8) & (eta < 3.15) & (np.abs(wide) <= 2.0)

    def view(a):
        return a.reshape(*shape, *a.shape[1:]) if shape else a[0]

    return dict(
        time=view(k),
        separated=view(chosen > 0),
        strong=view(strong),
        position=view(r),
        velocity=view(v),
        depth=view(depth),
        towards=view(towards),
    )
