"""A human motion prior for the 1v1 Incoming skater.

The network proposes blade positions 100, 200 and 300 ms ahead using the
measured puck and current blade. A CTU inverse model converts each path
into wrist orders. The contact models in together.py compare the proposals
with ordinary pushes and pulls. Only the first order is played.
"""

from hashlib import sha256
from pathlib import Path

import numpy as np

from .around import clamp
from .course import Cover
from .incoming import InPlay, Receive

WEIGHTS = {
    "motion1.npz": "d5528dc88f078951c0b2907133c88ed1f2396bc7d8d90810002d306b0de59a25",
    "inverse1.npz": "c8aea36716e6be618eaa3c107d3d8ec55878b220dadea48d6055c5a4c210c638",
}


def load_motion(folder):
    model = {}
    for name, expected in WEIGHTS.items():
        path = Path(folder) / name
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Expected {name} from motion-1 in the weights folder")
        with np.load(path, allow_pickle=False) as z:
            model.update(dict(z))
    return model


def state(puck, blade, disk, tip, speed, omega, advance, pressure, wall, bh):
    """Build the same 49 features for replay supervision and current play.
    Locations use the torso frame. Turn and stick side follow handedness.
    """
    x, z = puck.T
    a, b = blade.T
    lateral = x - a
    fore = z - b
    swing = disk - tip
    change = np.column_stack((-omega * z, omega * x))
    current = disk + change
    blade_rate = tip + np.column_stack((-omega * b, omega * a))
    # Relative position projected along and across a line from the top hand.
    R = np.clip(np.hypot(0.5 + a, b - 0.3), 0.45, 3.75)
    side = (lateral * (b - 0.3) - fore * (0.5 + a)) / R
    normal = (fore * (b - 0.3) + lateral * (a + 0.5)) / R
    base = [
        puck,
        blade,
        disk,
        tip,
        bh,
        speed,
        omega,
        advance,
        pressure,
        wall,
        lateral,
        fore,
        side,
        normal,
        R,
        current,
        blade_rate,
        swing,
        np.hypot(lateral, fore),
        np.linalg.norm(swing, axis=1),
    ]
    for t in [0.04, 0.12, 0.24]:
        base.extend([puck + t * current, blade + t * blade_rate, (puck - blade) + t * swing])
    return np.column_stack(base).astype("f")


def from_eye(o, spin):
    h = o[10]
    flip = np.array([h, 1.0])
    here = np.array([o[2], o[4], o[3] * h])
    threat = np.clip([o[82], o[88]], 0.0, 8.0)
    return state(
        (o[15:17] * flip)[None],
        (o[24:26] * flip)[None],
        ((o[19:21] - o[3:5]) * flip)[None],
        ((o[27:29] - o[3:5]) * flip)[None],
        here[None],
        np.array([spin * h]),
        (o[13:15] * flip)[None],
        threat[None],
        np.minimum(o[36:37], 7.0),
        o[26:27],
    )


def angles(g):
    x = g[..., 0] + 0.50
    z = g[..., 1] - 0.30
    return np.degrees(np.stack([np.arccos((np.hypot(x, z) / 2.5).clip(0.18, 0.98)), np.arctan2(x, z)], -1))


def inputs(initial, delta, velocity, skates, spin, prior, samples):
    """The 59 features for the inverse wrist fit. samples is a proposed path."""
    a = angles(initial)
    path = angles(samples) - a[:, None]
    dh = samples[:, :, 2] - initial[:, None, 2]
    derivative = angles(initial + 0.024 * velocity) - a
    parts = [
        np.ones(len(initial)),
        a,
        prior - a,
        delta,
        initial,
        velocity,
        derivative,
        skates,
        spin,
        spin[:, None] * initial[:, :2],
        skates[:, 1] * spin,
        path.reshape(len(path), -1),
        np.abs(path.reshape(len(path), -1)),
        dh,
        dh.clip(0, None),
    ]
    for g in (initial, samples[:, 0], samples[:, 1], samples[:, 2]):
        h = angles(g)
        parts.extend([g[:, :2], g[:, 2].clip(0.0, 0.2), np.sin(np.radians(h[:, 1])), h[:, 1] * spin])
    return np.column_stack(parts).astype("f")


def predict(net, o, spin):
    z = np.clip((from_eye(o, spin) - net["mean"]) / net["std"], -5, 5)
    for j in range(4):
        z = z @ net[f"w{j}"].T + net[f"b{j}"]
        if j != 3:
            z = z / (1 + np.exp(-z.clip(-42.0, 42.0)))
    v = z.reshape(-1, 16)
    mu = (net["centres"] + v[:, 1:].clip(-1.8, 1.8)) * net["scale"]
    p = np.exp(v[:, 0] - v[:, 0].max())
    return p / p.sum(), mu


def proposals(model, o, spin, p, rate):
    probs, mu = predict(model, o, spin)
    order = np.argsort(-probs)
    mus = mu[order]
    N = len(mus)
    h = o[10]
    a = np.array([o[24] * h, o[25], o[26]], "f")
    planned = mus[:, 6:].reshape(-1, 3, 3).copy()
    planned[:, :, :2] += a[:2]
    planned[:, :, 2] = planned[:, :, 2].clip(0.027, 0.58)
    vel = np.array([(o[27] - o[3]) * h - spin * h * a[1], (o[28] - o[4]) + spin * h * a[0], 0.0], "f")
    skates = np.array([o[3] * h, o[4]], "f")

    def many(x):
        return np.broadcast_to(np.asarray(x), (N, len(x)))

    convert = np.array([1.0, h], "f")
    # No vertical velocity sensor. Use measured stick height and a causal estimate
    # of the rate of change of height, supplied by the caller if it has one.
    vel[2] = float(np.clip(rate[3], -3.0, 3.0)) if len(rate) > 3 else 0.0
    f = inputs(
        many(a),
        many(rate[1:3] * convert),
        many(vel),
        many(skates),
        np.full(N, h * spin, "f"),
        many(p[1:] * convert),
        planned,
    )
    delta = (f @ model["weight"]).reshape(N, 9, 2)
    cmd = np.empty((N, 9, 3), "f")
    cmd[:, :, 1:] = p[1:] + delta * convert
    cmd[:, :, 0] = p[0]
    return clamp(p, cmd), probs[order], mus


def evidence(o, prior, y):
    # The decision still has to keep the puck. Compare the predicted result
    # of a candidate with the likely human moves for this particular moment.
    mass, mu = prior
    h = o[10]
    current = o[15:17] * [h, 1.0]
    x, z, bx, bz, rx, rz, high = y[:, :, [8, 9, 14, 15, 17, 18, 16]].mean(0).T
    actual = np.column_stack(
        [x - current[0], z - current[1], bx - x, bz - z, rx, rz, bx - o[24] * h, bz - o[25], high]
    )
    width = np.array([0.37, 0.32, 0.33, 0.30, 2.0, 1.5, 0.42, 0.29, 0.14])
    mu = mu[:, [0, 1, 2, 3, 4, 5, 12, 13, 14]] / width
    v = actual / width
    d = (v**2).sum(1)[:, None] + (mu**2).sum(1)[None, :] - 2 * (v @ mu.T)
    density = np.exp(-0.5 * d.clip(0.0, 32.0)) @ mass
    score = np.log(density + 0.014)
    # Relative support only amongst plausible decisions.
    return np.maximum(-2.1, score - score.max())


class Motion(Receive):
    """Add human movement to a carry after the initial approach."""

    def __init__(self, base, folder, model):
        super().__init__(base, folder)
        self.flow = model

    def clear(self):
        super().clear()
        self.motion = 0
        self.eligible = 0
        self.bh = None
        self.bv = 0.0
        self.reranked = 0

    def step(self, obs, roles):
        i = int(np.flatnonzero(roles)[0])
        height = obs[i, 26]
        self.bv = 0.0 if self.bh is None else (height - self.bh) * 30
        self.bh = height
        return super().step(obs, roles)

    def motion_options(self, o, p, spin):
        if self.firm < 4 or not o[40] or o[2] <= 2.0 or self.in_stroke:
            return None
        return proposals(self.flow, o, spin, p, np.r_[self.rate, self.bv])

    def motion_scores(self, o, options, y, score, n):
        _, mass, mus = options
        self.eligible += 1
        prior = int(np.argmax(score))
        score += 0.125 * evidence(o, (mass, mus), y)
        bonus = 0.090 * np.sqrt(mass / (mass[0] + 1e-6))
        score.reshape(-1, n)[:, : len(mass)] += bonus
        best = int(np.argmax(score))
        self.motion += int(best % n < len(mass))
        self.reranked += int(best != prior)


def skater(base, folder, model=None):
    """Wrap a single-seat brain. Pass fitted arrays to try a custom prior."""
    from . import verify

    root = verify(folder, incoming=True)
    return InPlay(Motion(Cover(base), root, load_motion(root) if model is None else model), root)
