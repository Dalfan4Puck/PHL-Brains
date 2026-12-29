"""Rank whole strokes under both held and interpolated wrist timing."""

import numpy as np
from examples.drive import features, choose
from examples.pulse import release
from examples.release import moving
from phl_brains import FIELDS


def filtered(o, arms, lag):
    t = np.rint(o[:, 0] * 30.0).astype(int) % 3
    s = np.arange(14)[None]
    sizes = np.diff(np.rint((t[:, None] + s) * 10 / 3), axis=1)
    drift = (1.0 - 1.0 / sizes) * 0.50
    delay = drift * (s[:, :13] < np.broadcast_to(lag, (len(o),))[:, None])
    # The first position is the last actual pointing angle. On the ice the runner
    # applies one endpoint at 100Hz or interpolates in three or four steps.
    result = arms.copy().astype("f")
    prev = np.broadcast_to(o[:, None, None, 157:160], (len(o), arms.shape[1], 1, 3))
    delta = np.diff(np.concatenate([prev, arms], axis=2), axis=2)
    result[..., 1:] -= delay[:, None, :, None] * delta[..., 1:]
    return result, delta


def vector(o, arms, spin, lag):
    size, k = arms.shape[:2]
    effective, delta = filtered(o, arms, lag)
    base = features.features(o, effective, spin)
    s = features.signs(o)[:, None, None]
    # Terminal position and requested direction are both given. Velocity is in
    # command space and never the measured velocity after contact.
    v = delta[:, :, :8].copy()
    v[..., 2] *= s
    v[..., 0] *= s
    delay = np.broadcast_to(
        np.arange(8)[None, None, :] < np.broadcast_to(lag, (len(o),))[:, None, None], (size, k, 8)
    ).astype("f")
    speed = np.deg2rad(v[..., 2]) * np.cos(np.deg2rad(effective[:, :, :8, 1]))
    aim = arms[:, :, :8, 2] * s
    pitch = arms[:, :, :8, 1]
    adj = effective[:, :, :8, 1] - pitch
    return np.concatenate(
        [base, v.reshape(size, k, 24), delay, aim, pitch, adj, speed, speed * delay], axis=-1
    ).astype("f")


def prediction(nets, x):
    vals = []
    for d in nets:
        q = np.clip((x - d["mu"]) / d["sd"], -5.0, 5.0)
        for j in (0, 2, 4, 6):
            q = q @ d[f"{j}.weight"].T + d[f"{j}.bias"]
            if j < 6:
                q *= 1.0 / (1.0 + np.exp(-q.clip(-36, 36)))
        q[..., :36] = 1.0 / (1.0 + np.exp(-q[..., :36].clip(-36, 36)))
        vals.append(q)
    return np.stack(vals)


def intention(pred):
    """Strike quality plus goals, speed, placement and early separation."""
    m = pred.mean(0)
    v = choose.value(np.concatenate((pred[..., :24], pred[..., 36:44]), axis=-1))
    plus = (
        0.57 * m[..., 30]
        + 0.58 * m[..., 31]
        + 0.42 * m[..., 32]
        + 0.44 * m[..., 35]
        + 0.28 * m[..., 33]
        - 0.24 * m[..., 27]
        - 0.16 * m[..., 29]
    )
    extra = (
        1.12 * m[..., 8]
        + 0.57 * m[..., 7]
        + 1.05 * m[..., 9]
        + 0.69 * m[..., 11]
        + 0.68 * m[..., 6]
        + 0.52 * m[..., 13]
        + 0.56 * m[..., 15]
    )
    return v + plus + extra


def scores(o, w, arms, pred, nets, base):
    """Score all candidates without looking at the resulting play."""
    prior = choose.refine(pred, o, arms)
    y = choose.predict(base, features.features(o, arms, w))
    old = choose.value(y) + 0.81 * prior
    k = arms.shape[1]
    a = vector(o, arms, w, 0)
    b = vector(o, arms, w, 10)
    p = prediction(nets, np.concatenate((a, b), axis=1))
    direct = intention(p[:, :, :k])
    linear = intention(p[:, :, k:])
    mix = 0.415
    both = (1.0 - mix) * direct + mix * linear
    penalty = 0.08 * abs(direct - linear)
    return both - penalty + 0.27 * old


def rank(obs, arms, spin, base, nets, models):
    """Apply the same scorer to precomputed choices. No tracking labels."""
    o = np.asarray(obs, dtype="f")
    w = np.asarray(spin, dtype="f")
    if (
        o.ndim != 2
        or o.shape[1] != 160
        or arms.ndim != 4
        or arms.shape[:1] != o.shape[:1]
        or arms.shape[2:] != (13, 3)
        or w.shape != (len(o),)
    ):
        raise ValueError("Expected current observations, feasible paths and turn rates")
    pred = moving.predict(release.inputs(o, arms, w), base.nets)
    return scores(o, w, arms, pred, nets, models)


def selection(x, old, base, models, clock):
    """Preserve Drive's decision time and first round of candidate generation."""
    obs = np.array([x[k] for k in FIELDS], float)
    obs[157:] = [old[7], old[3], old[4]]
    spin = 30 * (old[0] * x["attack_ahead"] - old[1] * x["attack_right"])
    paths = choose.offer(obs)[None]
    o = obs[None].astype("f")
    w = np.array([spin], "f")
    pred = moving.predict(release.inputs(o, paths, w), base.nets)
    order, m = choose.top(pred, obs[None], paths, 16)
    ready = m[0, 0]
    if ready[2] < base.style.threshold and ready[4] < 0.20:
        return None
    arms = paths[:, order[0]]
    track = pred[:, :, order[0]]
    best = scores(o, w, arms, track, clock, models).argmax(1)
    return arms[0, int(best[0])]
