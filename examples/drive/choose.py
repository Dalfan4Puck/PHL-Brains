"""Pick a swing under the same acceptance gate as Pulse quick.

No simulator calls or future inputs. Only one candidate reaches the stick.
"""

import numpy as np
from phl_brains import FIELDS
from examples.pulse import release
from examples.release import moving
from examples.release.motion import _family
from .features import features


def short(o, n=256, seed=9444):
    rng = np.random.default_rng(seed)
    # Test a stronger, earlier load with the same limits at the actuator.
    a = rng.normal(size=(n, 9))
    a[:, 0] = 0.77 * a[:, 0] - 2.26
    a[:, 1] *= 1.31
    a[:, 2] = 0.74 * a[:, 2] + 0.50
    a[:, 3] *= 1.09
    # Vary the pitch and direction of the extension.
    a[:, 4] *= 0.80
    a[:, 6] *= 0.76
    return np.vstack([_family(o, a, wide) for wide in (True, False)])


def offer(o):
    return np.concatenate([moving.proposals(o), short(o)])


def top(pred, obs, paths, n=16):
    # Pre-screened on the previous power model. Include several different shot styles.
    old = release.rank(pred, obs, paths, 2)
    m = pred.mean(0)
    v = pred.std(0)
    on = m[..., 2]
    snappy = m[..., 11] + 0.65 * m[..., 4] + 0.17 * on - 0.39 * v[..., 11]
    power = m[..., 23] + 0.47 * m[..., 10] + m[..., 4] + 0.39 * on - 0.21 * v[..., 23]
    early = -np.clip(m[..., 22], -1.9, 0.6)
    high = m[..., 14] + m[..., 3] + 0.6 * m[..., 10] + 0.55 * on - 0.85 * m[..., 17]
    short = np.arange(m.shape[1]) >= 768
    all_scores = [
        np.where(short, -999, old),
        np.where(~short, -999, old),
        old + 0.72 * early + 1.2 * snappy,
        power + 0.5 * old,
        old + high * 2.1,
        1.45 * snappy + 0.32 * old + early,
        old + 2 * m[..., 12] + high,
        old + 2 * m[..., 13] + high,
        old + 2.1 * m[..., 10] + m[..., 18] + high * 0.45,
        old + 3.1 * m[..., 4] + 2.0 * m[..., 11],
        old + 0.85 * early + 1.47 * power,
        old + 1.45 * high + 0.7 * early,
    ]
    pool = np.stack([np.argsort(-q, axis=-1)[:, :96] for q in all_scores], 1)
    order = []
    for row in pool:
        out = []
        for q in row:
            for j in q:
                if j not in out:
                    out.append(j)
                    break
        for j in [row[0, 17], row[1, 33], row[4, 43], row[3, 60], *row[0]]:
            if len(out) >= n:
                break
            if j not in out:
                out.append(j)
        order.append(out[:n])
    idx = np.array(order)
    return idx, m[np.arange(len(idx))[:, None], idx]


def utility(y):
    v = (
        1.52 * y[..., 2]
        + 0.84 * y[..., 3]
        + 1.4 * y[..., 5]
        + 0.96 * y[..., 6]
        + 1.14 * y[..., 7]
        + 1.1 * y[..., 8]
        + 0.89 * y[..., 9]
        + 0.71 * y[..., 10]
        + 0.36 * y[..., 11]
        + 0.37 * y[..., 12]
        + 0.32 * y[..., 13]
        + 0.24 * y[..., 14]
        + 0.27 * y[..., 15]
        + 0.17 * y[..., 19]
        + 0.34 * y[..., 20]
        - 0.26 * y[..., 23]
        - 0.15 * y[..., 24]
        + 0.2 * y[..., 25]
        - 0.18 * np.maximum(0, y[..., 28] - 1.2)
    )
    return v


def predict(nets, x):
    out = []
    for d in nets:
        z = np.clip((x - d["mu"]) / d["sd"], -5, 5)
        for j in (0, 2, 4, 6):
            z = z @ d[f"{j}.weight"].T + d[f"{j}.bias"]
            if j < 6:
                z *= 1 / (1 + np.exp(-np.clip(z, -36, 36)))
        z[..., :24] = 1 / (1 + np.exp(-np.clip(z[..., :24], -36, 36)))
        out.append(z)
    return np.stack(out)


def value(y):
    s = utility(y)
    return s.mean(0) - 0.34 * s.std(0)


def refine(pred, o, paths):
    old = release.rank(pred, o, paths, 2)
    m = pred.mean(0)
    v = pred.std(0)
    snappy = m[..., 11] + 0.65 * m[..., 4] + 0.17 * m[..., 2] - 0.39 * v[..., 11]
    early = -np.clip(m[..., 22], -1.9, 0.6)
    power = m[..., 23] + 0.47 * m[..., 10] + m[..., 4] + 0.39 * m[..., 2] - 0.21 * v[..., 23]
    return old + 0.57 * early + 0.91 * snappy + 0.33 * power


def selection(x, old, base, models):
    """Return a feasible 13-pose plan, or None to continue the carry."""
    obs = np.array([x[k] for k in FIELDS], float)
    obs[157:] = [old[7], old[3], old[4]]
    spin = 30 * (old[0] * x["attack_ahead"] - old[1] * x["attack_right"])
    paths = offer(obs)[None]
    o = obs[None].astype("f")
    w = np.array([spin], "f")
    pred = moving.predict(release.inputs(o, paths, w), base.nets)
    order, m = top(pred, obs[None], paths)
    ready = m[0, 0]
    if ready[2] < base.style.threshold and ready[4] < 0.20:
        return None
    # Evaluate different tradeoffs between speed, timing and where the puck arrives.
    arms = paths[:, order[0]]
    prior = refine(pred[:, :, order[0]], o, arms)
    outcomes = predict(models, features(o, arms, w))
    score = value(outcomes) + 0.81 * prior
    return arms[0, int(np.argmax(score[0]))]
