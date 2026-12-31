"""Read the two blades without an oracle. No time inputs, contact sensor, opponent commands or ID."""

from pathlib import Path
import json
import numpy as np
import torch
from torch import nn

HORIZONS = (3, 6, 12, 18, 27)
SCALES = np.array([0.45, 0.83, 1.7, 2.55, 3.9], "f")


def norm(x):
    return np.sqrt((x * x).sum(-1, keepdims=True))


def limit(x, n=6.0):
    return x.clip(-n, n)


def rot(back, now, v):
    c = (back[..., 13:15] * now[..., 13:15]).sum(-1, keepdims=True)
    s = now[..., 13:14] * back[..., 14:15] - now[..., 14:15] * back[..., 13:14]
    return c * v + s * v[..., [1, 0]] * np.array([1, -1], "f")


def relative(o):
    r = o[..., 80:82]
    stick = o[..., 86:88]
    v = o[..., 84:86]
    # The rival pose is delayed. Compare that pose both to the previous puck
    # estimate and to the observed puck at this instant.
    return r + 0.10 * v, stick + 0.10 * v, v


def perception(o, one, three):
    p = o[..., 15:17]
    v = o[..., 19:21]
    b = o[..., 24:26]
    bv = o[..., 27:29]
    me = o[..., 3:5]
    r, tip, rv = relative(o)
    dg = p - b
    slip = v - me
    opening = v - bv
    ds = tip - p
    rs = v - rv
    last = one[..., 15:17] - one[..., 24:26]
    before = three[..., 15:17] - three[..., 24:26]
    db = (dg - rot(one, o, last)) * 30
    drift = (dg - rot(three, o, before)) * 10
    v0 = rot(one, o, one[..., 19:21])
    v3 = rot(three, o, three[..., 19:21])
    db1 = rot(one, o, one[..., 86:88] - one[..., 15:17])
    db3 = rot(three, o, three[..., 86:88] - three[..., 15:17])
    ds0 = o[..., 86:88] - p
    rds = (ds0 - db1) * 30
    d3 = (ds0 - db3) * 10
    tp = 0.1 * (rds + v)
    proj = ds0 + tp
    h = o[..., 26:27] - o[..., 18:19]
    height = h - (one[..., 26:27] - one[..., 18:19])
    dspin = (o[..., 13:14] * three[..., 14:15] - o[..., 14:15] * three[..., 13:14]) * 10
    stream = [
        o[..., [5, 6, 7, 8, 9, 10, 13, 14, 18, 21, 26, 40, 90]],
        limit(o[..., [2, 17, 22, 23, 29, 36, 39, 41, 42, 82, 88, 89]], 12),
        o[..., 37:39],
        o[..., 30:32] / 31,
        o[..., 33:35] / 31,
        me,
        limit(p, 10),
        v,
        b,
        limit(bv, 18),
        limit(r),
        limit(tip),
        rv,
        limit(slip, 12),
        limit(dg),
        limit(opening, 14),
        limit(ds),
        limit(rs, 12),
        limit(r - p),
        limit(db, 16),
        limit(drift, 16),
        limit(d3, 16),
        limit(rds, 16),
        limit(proj),
        limit(v - v0, 6),
        limit(v - v3, 9),
        limit(dg + 0.07 * opening),
        limit(ds - 0.08 * rs),
        h,
        limit(30 * height, 8),
        dspin,
        limit(o[..., 29:30] - one[..., 29:30], 1),
        limit((o[..., 88:89] - one[..., 88:89]), 1),
    ]
    for x in [dg, ds, proj, ds0, slip, opening, rs, db, drift, v - v0, v - v3, tip - b, p - r]:
        d = norm(x)
        stream.extend((d.clip(0, 8), np.exp(-d), np.exp(-d * 3)))
    return np.concatenate(stream, axis=-1).astype("f")


def past(o, lag):
    return o[:, np.maximum(0, np.arange(o.shape[1]) - lag)]


def forecast(o, horizons=HORIZONS):
    # Actual future puck displacement in the current body frame, training only.
    a = o[..., 13:14]
    b = o[..., 14:15]
    r = o[..., 15:16]
    f = o[..., 16:17]
    x = o[..., 11:12] + b * r - a * f
    z = o[..., 12:13] + a * r + b * f
    out = []
    for k in horizons:
        j = np.minimum(np.arange(o.shape[1]) + k, o.shape[1] - 1)
        dx, dz = x[:, j] - x, z[:, j] - z
        out.append(np.concatenate((b * dx + a * dz, b * dz - a * dx), axis=-1))
    return np.stack(out, -2)


class Reader(nn.Module):
    def __init__(self, inputs, width=96, memory=72):
        super().__init__()
        self.cfg = {"inputs": inputs, "width": width, "memory": memory}
        self.eyes = nn.Sequential(
            nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )
        self.gru = nn.GRU(width, memory, batch_first=True)
        self.out = nn.Sequential(
            nn.Linear(width + memory, width), nn.SiLU(), nn.Linear(width, 3 + 8 + 2 * len(HORIZONS))
        )

    def forward(self, x, h=None):
        z = self.eyes(x)
        y, h = self.gru(z, h)
        return self.out(torch.cat([z, y], -1)), h


def summary(y):
    q = torch.cat([y[..., :3].softmax(-1), y[..., 3:11].sigmoid(), y[..., 11:]], -1)
    return q


def arrays(model, prefix=""):
    return {prefix + k: x.detach().cpu().numpy() for k, x in model.state_dict().items()}


def save(path, model, mu, sd, meta):
    info = json.dumps(dict(cfg=model.cfg, meta=meta, format="duel-read-1"), sort_keys=True)
    with Path(path).open("xb") as f:
        np.savez_compressed(f, info=np.frombuffer(info.encode(), "u1"), mu=mu, sd=sd, **arrays(model))


def load(p):
    with np.load(p, allow_pickle=False) as f:
        info = json.loads(f["info"].tobytes())
        if info["format"] != "duel-read-1":
            raise ValueError("Expected a reader")
        r = Reader(**info["cfg"])
        r.load_state_dict({k: torch.from_numpy(f[k]) for k in r.state_dict()})
        return r.eval(), f["mu"], f["sd"], info["meta"]


class Memory:
    def __init__(self, reader):
        self.net, self.mu, self.sd, self.meta = reader
        self.state = None
        self.prev = []

    @torch.inference_mode()
    def step(self, o):
        old = self.prev[-1] if self.prev else o
        prior = self.prev[0] if self.prev else o
        x = perception(o, old, prior)
        self.prev = (self.prev + [o.copy()])[-3:]
        y, self.state = self.net(
            torch.from_numpy(((x - self.mu) / self.sd).clip(-6, 6))[:, None], self.state
        )
        return summary(y[:, 0]).numpy()
