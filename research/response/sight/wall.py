"""Human success probabilities near the rail. The skater has neither a
scripted angle to the boards nor a prescribed direction or speed of turn.
"""

import numpy as np

from . import weights


def inputs(x):
    r, f, vr, vf, pr, pf, nr, nf, d, a, mr, mf = x.T
    v = np.hypot(vr, vf)
    puck = np.hypot(pr, pf)
    er, ef = pr - vr, pf - vf
    diff = np.hypot(er, ef)
    closing = vr * nr + vf * nf
    along = vr * nf - vf * nr
    pn = pr * mr + pf * mf
    pt = pr * mf - pf * mr
    gap = np.hypot(r, f)
    cross = nr * f - nf * r
    cols = [
        x,
        v,
        puck,
        diff,
        closing,
        pn,
        along,
        pt,
        along - pt,
        closing - pn,
        along * pt,
        cross,
        abs(cross),
        gap,
        abs(r),
        abs(vr),
        abs(nf),
        (er * r + ef * f) / np.maximum(0.2, gap),
        (vr * r + vf * f) / np.maximum(0.2, gap),
        vr * nr,
        vf * nf,
        closing / np.maximum(1.0, v),
        vr / np.maximum(v, 1.0),
        vf / np.maximum(v, 1.0),
        np.abs(along),
        np.hypot(r + 0.5, f - 0.30),
        r + 0.5,
    ]
    for t in (0.10, 0.25, 0.55):
        b = d - closing * t
        s = a - pn * t
        i, j = r + t * er, f + t * ef
        start = np.hypot(i + 0.5, j - 0.30)
        cols += [
            np.maximum(0.0, 1.0 - b),
            np.maximum(0.0, 0.1 - s),
            np.hypot(i + 0.24, j - 1.70),
            start,
            np.maximum(0.0, start - 2.15),
            np.maximum(0.0, 0.82 - j),
            np.abs(i),
            np.abs(b - np.maximum(s, 0.1)),
        ]
    return np.column_stack(cols).astype("f")


def target(y):
    return np.column_stack(
        (
            y[:, 2],
            y[:, 4:10],
            np.clip(y[:, 10] / 8.0, 0.0, 1.0),
            np.clip(y[:, 11] / 3.5, 0.0, 1.0),
            np.clip(y[:, 7] - 0.5 * y[:, 9] - 0.5 * y[:, 8], 0.0, 1.0),
            y[:, 5] * np.clip(y[:, 10] / 7.0, 0.0, 1.0),
        )
    ).astype("f")


def project(o, x, z, s, c, r, f, px, pz, pr, pf):
    from phl_brains.ctu import geometry

    a, b = o[13:15]

    def wall(u, v):
        world = np.stack((o[11] + b * u - a * v, o[12] + a * u + b * v), axis=-1)
        d, n = geometry.board(world.reshape(-1, 2))
        nx, nz = n.T
        return d.reshape(x.shape), (b * nx + a * nz).reshape(x.shape), (-a * nx + b * nz).reshape(x.shape)

    h = o[10]

    def local(dx, dz):
        return (c * dx - s * dz) * h, s * dx + c * dz

    d, nr, nf = wall(x, z)
    pd, mr, mf = wall(px, pz)
    return np.stack(
        [*local(px - x, pz - z), h * r, f, *local(pr, pf), *local(nr, nf), d, pd, *local(mr, mf)], axis=-1
    )


class Wall:
    def __init__(self, file, refit=False):
        z = weights(file, "wall-1.npz", refit)
        self.mean, self.scale = z["mean"], z["scale"]
        self.layers = [(z[f"w{i}"].transpose(0, 2, 1).copy(), z[f"b{i}"][:, None, :]) for i in range(4)]

    def __call__(self, q):
        x = ((inputs(q.reshape(-1, 12)) - self.mean) / self.scale).clip(-5.0, 5.0)[None]
        for i, (w, b) in enumerate(self.layers):
            x = x @ w + b
            if i < 3:
                x /= 1 + np.exp((-x).clip(-20.0, 20.0))
        p = 1 / (1 + np.exp((-x).clip(-20.0, 20.0)))
        return p.reshape((len(p), *q.shape[:-1], 11))


def scene_features(pd, normal, tangent):
    return np.stack(
        [
            pd,
            normal,
            tangent,
            abs(normal),
            abs(tangent),
            np.tanh(tangent * 0.8),
            np.exp(-pd),
            pd * np.tanh(tangent * 0.6),
            np.tanh(0.5 * normal),
        ],
        axis=-1,
    ).astype("f")


class Lane:
    def __init__(self, file, refit=False):
        z = weights(file, "lane1.npz", refit)
        self.mu, self.sd = z["mu"], z["sd"]
        self.net = [(z[f"{i}.weight"].T, z[f"{i}.bias"]) for i in (0, 2, 4)]

    def __call__(self, d, normal, tangent):
        head = ((scene_features(d, normal, tangent) - self.mu) / self.sd).clip(-4.0, 4.0)
        for i, (w, b) in enumerate(self.net):
            head = head @ w + b
            if i < 2:
                head /= 1 + np.exp((-head).clip(-18.0, 18.0))
        return head
