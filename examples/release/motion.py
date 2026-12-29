"""Propose feasible full wrist paths, then let the network rank them.

The generated commands are intentions. Only a CTU rollout can show what happens.
"""

import numpy as np

from . import predict, value


def _family(obs, noise, wide):
    hand = obs[10]
    px, pz = obs[15] * hand + 0.5, obs[16] - 0.30
    phi = np.degrees(np.arctan2((obs[30] - obs[15]) * hand, obs[31] - obs[16]))
    theta = np.degrees(np.arctan2(px, pz))
    reach = np.hypot(px, pz)
    sign = 1 if phi < 0 else -1
    # The puck and net define a shooting plane. Vary the loading distance,
    # timing, contact face, and follow-through within human-scale rate limits.
    a = [noise[:, i:i + 1] for i in range(9)]
    phase = np.clip(np.arange(13)[None] + 1.0 - (6.2 + 0.72 * a[0]), -10, 9)
    offset = sign * (phi + sign * 90 - theta)
    target = theta + sign * (a[1] * 6 + np.clip(offset * 0.26, -9, 9))
    if wide:
        width = 30 + 7 * a[2]
        wind = [0.59, 0.85, 1, 0.98, 0.64, 0.10, 0, 0, 0, 0, 0]
        swing = [0, 0, 0, -3, -15, -39, -64, -74, -76, -59]
        press = [40, 41, 43, 45, 46, 37, 23, 12, 10, 19, 28]
        bend = np.clip(1.90 - reach, -0.6, 0.5) * 23
    else:
        width = 22 + 6 * a[2]
        wind = [0.61, 0.82, 1, 0.85, 0.57, 0.16, 0, 0, 0, 0, 0]
        swing = [0, 0, 0, -2, -12, -32, -53, -68, -72, -56]
        press = [42, 41, 44, 45, 44, 39, 28, 16, 13, 20, 30]
        bend = np.clip(1.82 - reach, -0.6, 0.5) * 29
    load = np.interp(phase, [-10, -6, -4, -3, -2, -1, 0, 1, 2, 4, 9], wind)
    follow = np.interp(phase, [-10, -4, -3, -2, -1, 0, 1, 2, 4, 9], swing)
    yaw = target + sign * (width * load + follow)
    pitch = np.interp(phase, [-10, -6, -4, -3, -2, -1, 0, 1, 2, 4, 8], press)
    drop = 1 / (1 + np.exp(-(phase + 1.35) * 2))
    pitch += bend * (1 - drop)
    pitch += a[3] * 4 + a[4] * drop * 7 + a[5] * np.exp(-0.35 * (phase + 2) ** 2) * 4
    yaw += sign * a[6] * 13 * drop
    roll = np.interp(phase, [-10, -4, -1, 0, 1, 4, 9], [0, 0, 0, -1, -1, 0, 0])
    roll = sign * (roll + a[7] * 1.12 + a[8] * drop * 0.94)
    out = np.stack((roll * hand, pitch, yaw * hand), axis=-1)
    old = np.asarray(obs[157:160], dtype=float)
    for k in range(13):
        request = old + np.clip(out[:, k] - old, [-1, -14, -27], [1, 14, 27])
        request[:, 0] = np.rint(request[:, 0])
        out[:, k] = np.clip(request, [-4, -10, -92.5], [4, 70, 92.5])
        old = out[:, k]
    return out.astype("f")


def proposals(obs, n=384, seed=10052):
    """Generate 2*n motions for a single observation, without looking at outcomes.

    Slots 157:160 must hold the previous roll, pitch, yaw actually commanded.
    Here the skater keeps the same skating input during the swing.
    """
    if not 1 <= n <= 4096:
        raise ValueError("Use 1 to 4096 proposals per family")
    obs = np.asarray(obs, dtype=float)
    if obs.shape != (160,) or not np.isfinite(obs).all():
        raise ValueError("Use one finite sensor row")
    noise = np.random.default_rng(seed).normal(size=(n, 9))
    noise[0] = 0
    return np.concatenate([_family(obs, noise, wide) for wide in (True, False)])


def rank(obs, paths, nets, quick=False):
    """Reward hard shots on target and discount disagreement between models.

    The faster version also favors contact within 150 ms and penalizes sudden
    reversals of yaw. The scores are preferences, not calibrated probabilities.
    """
    z = predict(obs[None], paths[None], nets)[:, 0]
    scores = value(z)
    result = scores.mean(0) - 0.4 * scores.std(0)
    if quick:
        prediction = z.mean(0)
        time, peak = prediction[:, 10], prediction[:, 14]
        result -= 0.50 * np.maximum(-1, time) + 0.20 * np.maximum(0, peak - 1.5)
        yaw = np.column_stack((np.full(len(paths), obs[159]), paths[:, :9, 2]))
        velocity = np.diff(yaw, axis=1)
        before, after = velocity[:, :-1], velocity[:, 1:]
        reversals = (before * after < 0) * np.minimum(abs(before), abs(after))
        result -= 0.028 * np.maximum(0, reversals - 1.25).sum(1)
        result -= 0.15 * np.maximum(peak - 1.6, 0)
        result -= 0.22 * abs(time + 0.75)
    return result
