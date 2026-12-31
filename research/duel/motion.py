"""Predict measured blade and puck motion, in our current body frame.
The puck path is independent of the particular wrist request under consideration.
All future poses are targets only.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from phl_brains.ctu.protocol import timing
from . import data, mind, pool

K = (1, 2, 3)


def xy(o, i):
    return o[..., i : i + 2]


def wrist_map(u):
    """Aim in the handed frame. A geometric feature, not a contact label."""
    pitch, yaw = np.deg2rad(u[..., 1:2]), np.deg2rad(u[..., 2:])
    reach = 2.5 * np.cos(pitch)
    return np.concatenate((reach * np.sin(yaw) - 0.5, reach * np.cos(yaw) + 0.30), -1)


def sensors(o, prior, phase):
    hand = o[..., 10:11]
    flip = np.concatenate((hand, np.ones_like(hand)), -1)
    old = prior * flip[..., [0, 1, 0]]
    feet = xy(o, 3) * flip
    blade = xy(o, 24) * flip
    wrist = xy(o, 27) * flip
    puck = xy(o, 15) * flip
    speed = xy(o, 19) * flip
    r, b, v = mind.relative(o)
    rival, tip, vel = [z * flip for z in (r, b, v)]
    dt = np.broadcast_to(np.asarray(phase, "f"), hand.shape[:-1])
    durations = np.stack(
        [np.take([timing((k + j) % 3) * 0.01 for k in range(3)], dt.astype(int) % 3) for j in range(3)],
        -1,
    ).astype("f")
    gaps = []
    for d in (blade - puck, tip - puck, rival - puck, blade - tip, blade - wrist_map(old)):
        gap = np.linalg.norm(d, axis=-1, keepdims=True)
        gaps.extend((d.clip(-4, 4), gap.clip(0, 4), np.exp(-3 * gap)))
    x = [
        hand,
        durations,
        feet,
        o[..., 5:10],
        blade,
        o[..., 26:27],
        wrist,
        wrist - feet,
        old,
        wrist_map(old),
        puck.clip(-6, 6),
        o[..., 18:19],
        speed,
        speed - feet,
        o[..., 21:22],
        rival.clip(-7, 7),
        tip.clip(-7, 7),
        vel,
        tip - rival,
        o[..., 36:37].clip(0, 5),
        xy(o, 37) * flip,
        o[..., 39:40],
        o[..., 90:92],
        *gaps,
    ]
    return np.concatenate(x, -1).astype("f")


def command(o, prior, ask):
    hand = o[..., 10:11]
    flip = np.concatenate((hand, np.ones_like(hand), hand), -1)
    old = prior * flip
    desired = ask[..., 5:8] * flip
    target = wrist_map(desired)
    return np.concatenate(
        [
            ask[..., 0:1] * hand,
            ask[..., 1:5],
            desired,
            desired - old,
            target - xy(o, 24) * flip[..., :2],
            target - wrist_map(old),
        ],
        -1,
    ).astype("f")


def reference(o, phase):
    # Extend measured velocity. Keep blade height, for which the sensors
    # do not give vertical velocity. Keep free-flight gravity out of the floor.
    t = np.take(
        np.array([[sum(timing(j + i) for j in range(k)) * 0.01 for k in K] for i in range(3)], "f"),
        np.asarray(phase) % 3,
        axis=0,
    )[..., None]
    h = o[..., 10:11]
    flip = np.concatenate([h, np.ones_like(h)], -1)[..., None, :]
    p = (xy(o, 15)[..., None, :] + xy(o, 19)[..., None, :] * t) * flip
    b = (xy(o, 24)[..., None, :] + xy(o, 27)[..., None, :] * t) * flip
    blade = np.broadcast_to(o[..., 26:27, None], p.shape[:-1] + (1,))
    puck = o[..., 18:19, None] + o[..., 21:22, None] * t
    return np.concatenate([b, blade, p, puck], -1).astype("f")


def targets(o):
    """Measure where the blade and puck ended, without following the turning body."""
    n = o.shape[1]
    s, c = o[..., 13:14], o[..., 14:15]
    h = o[..., 10:11]
    flip = np.concatenate([h, np.ones_like(h)], -1)
    target = []
    for k in K:
        later = o[:, np.minimum(np.arange(n) + k, n - 1)]
        delta = xy(later, 11) - xy(o, 11)
        r, z = delta[..., 0:1], delta[..., 1:2]
        offset = np.concatenate([r * c + z * s, z * c - r * s], -1)

        def point(i):
            return (offset + mind.rot(later, o, xy(later, i))) * flip

        target.append(np.concatenate([point(24), later[..., 26:27], point(15), later[..., 18:19]], -1))
    return np.stack(target, -2)


class Motion(nn.Module):
    def __init__(self, sense, act, width=144):
        super().__init__()
        self.cfg = dict(sense=sense, act=act, width=width)

        def block(n, out):
            return nn.Sequential(
                nn.Linear(n, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, out)
            )

        self.context = block(sense, width)
        self.blade = block(width + act, 9)
        self.puck = nn.Sequential(nn.SiLU(), nn.Linear(width, 9))

    def forward(self, x, u):
        z = self.context(x)
        path = self.blade(torch.cat([z, u], -1))
        puck = self.puck(z)
        return torch.cat([v.reshape(-1, 3, 3) for v in (path, puck)], -1)


def stream(paths, device):
    source = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            r = z["row"]
            if not np.isin(r[:, 0], np.arange(1, 41)).all():
                raise ValueError("Training games only")
            view, ctrl, valid = [z[k] for k in ("view", "controls", "valid")]
        take = np.where(np.isin(r[:, 0], pool.GROUPS["learn"]))[0]
        for j in range(0, len(take), 128):
            idx = take[j : j + 128]
            o = data.expand(view[idx])
            act = ctrl[idx, :, 1]
            prior = mind.past(act[..., 5:8], 1)
            t = np.arange(o.shape[1])
            mask = valid[idx] & (t > 0) & (t + max(K) < valid[idx].sum(1, keepdims=True))
            close = (o[..., 17] < 3.4) & (o[..., 82] < 5) & (o[..., 18] < 0.5) & (o[..., 9] < 0.5)
            need = close & (o[..., 29] < 1.2)
            where = np.broadcast_to(r[idx, 0:1], mask.shape)
            bx = sensors(o, prior, t)
            values = dict(
                x=bx,
                u=command(o, prior, act),
                ref=reference(o, t),
                dest=targets(o),
                game=where,
                close=close,
                near=need,
            )
            for k, v in values.items():
                source.setdefault(k, []).append(torch.as_tensor(v[mask], device=device))
        del view, ctrl, valid
    return {k: torch.cat(seq, 0) for k, seq in source.items()}


def scale(z, use):
    s = z[use]
    mu = s.double().mean(0).float()
    sd = s.double().std(0).float().clamp_min(0.002)
    return mu, sd, ((z - mu) / sd).clamp(-7, 7)


@torch.inference_mode()
def quality(d, pred, test):
    report = {}
    for name, use in (("all", test), ("close", test & d["close"]), ("near", test & d["near"])):
        a = d["dest"][use]
        b = d["ref"][use]
        c = pred[use]
        item = dict(n=len(a))
        for k, part in [
            ("tip", slice(0, 2)),
            ("height", slice(2, 3)),
            ("full", slice(0, 3)),
            ("puck", slice(3, 6)),
        ]:
            scores = {}
            for model, v in (("glide", b), ("net", c)):
                err = (a[..., part] - v[..., part]).norm(dim=-1)
                scores[model] = dict(
                    mean=err.mean(0).tolist(),
                    median=err.median(0).values.tolist(),
                    p95=torch.quantile(err, 0.95, dim=0).tolist(),
                )
            item[k] = scores
        report[name] = item
        print(
            name,
            len(a),
            "3D median m",
            *(np.round(item["full"][v]["median"], 3) for v in ("glide", "net")),
            flush=True,
        )
    return report


def read(f, cfg):
    net = Motion(**cfg["model"])
    net.load_state_dict({k: torch.from_numpy(f["motion." + k]) for k in net.state_dict()})
    return net.eval(), tuple(f["motion." + k] for k in ("xmu", "xsd", "umu", "usd", "ymu", "ysd")), cfg


def fit(args):
    torch.manual_seed(args.seed)
    d = stream(args.source, args.device)
    train = d["game"] % 7 != 0
    test = ~train
    if not train.any() or not test.any():
        raise ValueError("Separate training games required")
    xmu, xsd, x = scale(d.pop("x"), train)
    umu, usd, u = scale(d.pop("u"), train)
    ymu, ysd, y = scale((d["dest"] - d["ref"]).clamp(-2, 2), train)
    if not all(t.isfinite().all() for t in (x, u, y)):
        raise ValueError("Nonfinite dynamics")
    use = torch.where(train)[0]
    often = torch.where(train & d["close"])[0]
    m = Motion(x.shape[-1], u.shape[-1]).to(args.device)
    opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=0.002)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 0.002, total_steps=args.steps, pct_start=0.07)
    weight = torch.tensor(
        [
            [1.5, 1.5, 1.0, 0.5, 0.5, 0.3],
            [1.1, 1.1, 0.9, 0.4, 0.4, 0.2],
            [0.9, 0.9, 0.75, 0.45, 0.45, 0.22],
        ],
        device=args.device,
    )

    def pick(pop, n):
        return pop[torch.randint(len(pop), (n,), device=args.device)]

    print(len(use), "fit", len(often), "in traffic", int(test.sum()), "held", flush=True)
    for i in range(args.steps):
        ix = torch.cat([pick(use, 1152), pick(often, 896)])
        v = m(x[ix], u[ix])
        loss = (weight * F.smooth_l1_loss(v, y[ix], beta=0.135, reduction="none")).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 3)
        opt.step()
        schedule.step()
        if (i + 1) % 1000 == 0:
            print(i + 1, round(loss.item(), 5), flush=True)
    m.eval()
    with torch.inference_mode():
        pred = torch.cat([m(x[k : k + 8192], u[k : k + 8192]) for k in range(0, len(x), 8192)])
        stats = quality(d, d["ref"] + pred * ysd + ymu, test)
    spec = dict(model=m.cfg, seed=args.seed, steps=args.steps, fit=len(use), test=int(test.sum()))
    values = {
        k: a.cpu().numpy() for k, a in dict(xmu=xmu, xsd=xsd, umu=umu, usd=usd, ymu=ymu, ysd=ysd).items()
    }
    with args.dest.open("xb") as f:
        np.savez_compressed(
            f,
            **mind.arrays(m, "motion."),
            **{"motion." + k: v for k, v in values.items()},
            motioncfg=np.frombuffer(json.dumps(spec, sort_keys=True).encode(), "u1"),
        )
    with args.report.open("x", encoding="utf8") as f:
        json.dump(dict(settings=spec, held=stats), f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("source", nargs="+", type=Path)
    p.add_argument("--steps", type=int, default=6800)
    p.add_argument("--seed", type=int, default=51913)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    fit(p.parse_args())
