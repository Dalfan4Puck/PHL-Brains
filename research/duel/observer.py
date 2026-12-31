"""Read turnovers from the last observed impulse without touch flags.

Only the game's standard inputs at or before this decision are used.
Positions in the rink are differenced to undo the observer's own motion.
The time step is the duration of the previous observation interval.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from phl_brains.ctu.protocol import timing
from . import data, mind, anticipate


def features(o, old, earlier, step):
    """The last two short intervals and current view. No future, ID or target."""

    def dot(x, y):
        return (x * y).sum(-1, keepdims=True)

    def norm(x):
        return np.sqrt(dot(x, x))

    def bounded(a):
        return a.clip(-1.0, 1.0)

    def cross(x, y):
        return x[..., 0:1] * y[..., 1:2] - x[..., 1:2] * y[..., 0:1]

    # Rotation is measured using the two body-local components of the attack axis.
    def prev(x):
        return mind.rot(old, o, x)

    s = o[..., 13:14]
    c = o[..., 14:15]
    delta = o[..., 11:13] - old[..., 11:13]
    body = np.concatenate(
        [delta[..., 0:1] * c + delta[..., 1:2] * s, delta[..., 1:2] * c - delta[..., 0:1] * s], -1
    )
    p = o[..., 15:17]
    v = o[..., 19:21]
    feet = o[..., 3:5]
    p0 = prev(old[..., 15:17]) - body
    v0 = prev(old[..., 19:21])
    v2 = mind.rot(earlier, o, earlier[..., 19:21])
    dp = p - p0
    deviation = dp - step * v0
    close = dp - step * v
    dv = v - v0
    rise = o[..., 21:22] - old[..., 21:22]
    up = o[..., 18:19] - old[..., 18:19]
    tip = o[..., 24:26]
    rival, other, run = mind.relative(o)
    prior = o[..., 86:88] - o[..., 80:82]
    prior_shift = prior - prev(old[..., 86:88] - old[..., 80:82])
    foe_speed = run + (prior_shift / step).clip(-13.0, 13.0)
    foe = other + prior_shift.clip(-0.27, 0.27) * 1.5
    shaft = tip + np.concatenate([0.50 * o[..., 10:11], -0.30 * np.ones_like(c)], -1)
    shaft = shaft / norm(shaft).clip(0.1)
    vx = o[..., 27:29]
    t = tip - p
    out = [
        o[..., [5, 6, 7, 8, 9, 10, 18, 21, 26, 40, 90]],
        old[..., [18, 21, 26, 40]],
        o[..., [2, 17, 22, 23, 29, 36, 39, 41, 42, 82, 88, 89]].clip(-9, 9),
        o[..., 37:39],
        feet,
        p.clip(-6, 6),
        tip,
        v,
        vx.clip(-25, 25),
        run,
        rival.clip(-8, 8),
        v - feet,
        v - vx,
        v - run,
        v - foe_speed,
        prior,
        prior_shift,
        up,
        rise,
        bound_height(o[..., 18:19]),
        bound_height(o[..., 26:27]),
        o[..., 26:27] - o[..., 18:19],
        dot(dv, shaft),
        cross(dv, shaft),
        dot(dv, t),
        cross(dv, t),
        dot(dv, other - p),
        cross(dv, other - p),
        dot(dv, v - vx),
        dot(dv, v - run),
        bounded((norm(v - feet) - 8) * 2),
        bounded((o[..., 29:30] - 0.88) * 8),
    ]
    # A grazing impact and uninterrupted coasting can have the same position
    # to the nearest cm. Preserve the scale of the small residual as well.
    for d, gains in (
        (dv, (0.25, 4, 80)),
        (v0 - v2, (0.5, 8)),
        (deviation, (20, 400, 4000)),
        (close, (20, 400, 4000)),
        (rise, (2.0, 35.0)),
        (up, (20.0, 500.0)),
    ):
        mag = norm(d)
        out.append(mag.clip(0, 10))
        for scale in gains:
            out.extend((bounded(d * scale), bounded(mag * scale)))
    # Estimate the closest visible approach over the last interval. The
    # rival's true current stick position is never available to this model.
    q0 = prev(old[..., 24:26] - old[..., 15:17])
    for q, u in (
        (t, q0),
        (other - p, other - p - (run - v0) * step),
        (foe - p, foe - p - (foe_speed - v0) * step),
    ):
        move = q - u
        a = (-dot(u, move) / dot(move, move).clip(0.000001)).clip(0.0, 1.0)
        at = u + move * a
        out.extend(
            [
                q.clip(-3, 3),
                move.clip(-1.0, 1.0),
                at.clip(-2, 2),
                a,
                dot(at, dv),
                cross(at, dv),
                dot(move, dv),
                cross(move, dv),
            ]
        )
        for h in (u, q, at):
            gap = norm(h)
            out.extend([gap.clip(0, 4), np.exp(-gap * 2), np.exp(-gap * 9)])
    for x in (p - rival, vx - v, v - run, other - tip, prior_shift):
        mag = norm(x)
        out.extend([mag.clip(0, 12), np.exp(-mag)])
    return np.concatenate(out, -1).clip(-30, 30).astype("f")


def bound_height(x):
    return ((x - 0.075) * 22).clip(-1.0, 1.0)


def inputs(o, one, two, step, sticks):
    y = features(o, one, two, step)
    if sticks:
        y = np.concatenate([y, anticipate.extra(o, one, two, step)], -1)
    return y


def batch(view, sticks=False):
    n = view.shape[1]
    dt = np.asarray([timing(max(0, i - 1)) * 0.01 for i in range(n)], "f")[None, :, None]
    return inputs(view, mind.past(view, 1), mind.past(view, 2), dt, sticks)


class Observer(nn.Module):
    def __init__(self, inputs, width=128, hidden=80):
        super().__init__()
        self.cfg = dict(inputs=inputs, width=width, hidden=hidden)
        self.first = nn.Sequential(
            nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )
        self.memory = nn.GRU(width, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(width + hidden, width), nn.SiLU(), nn.Linear(width, 12))

    def forward(self, x, state=None):
        q = self.first(x)
        past, state = self.memory(q, state)
        return self.head(torch.cat([q, past], -1)), state


def read(f, cfg):
    model = (anticipate.Read if cfg.get("sticks") else Observer)(**cfg["cfg"])
    model.load_state_dict({k: torch.from_numpy(f["eye." + k]) for k in model.state_dict()})
    return model.eval(), f["eye.mu"], f["eye.sd"], cfg


class Tracker:
    def __init__(self, observer):
        self.model, self.mu, self.sd, self.cfg = observer
        self.reset()

    def reset(self):
        self.prev = []
        self.n = 0
        self.state = None
        self.blade = None

    @torch.inference_mode()
    def step(self, o):
        old = self.prev[-1] if self.prev else o
        earlier = self.prev[0] if self.prev else o
        dt = np.float32(timing(max(0, self.n - 1)) * 0.01)
        x = inputs(o, old, earlier, dt, self.cfg.get("sticks"))
        self.prev = (self.prev + [o.copy()])[-2:]
        self.n += 1
        z = torch.from_numpy(((x - self.mu) / self.sd).clip(-6, 6))
        y, self.state = self.model(z[:, None], self.state)
        if self.cfg.get("sticks"):
            self.blade = anticipate.estimate(o) + y[:, 0, 12:16].numpy()
        return (y[:, 0, :3] / self.cfg["temperature"]).softmax(-1).numpy()


def prepare(paths, device, sticks):
    # Keep both players from a shift in the same partition. Prepare small
    # chunks so CPU memory stays available to the CTU practice workers.
    import gc
    from .pool import GROUPS

    ns = []
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            ns.append(np.isin(z["row"][:, 0], GROUPS["learn"]).sum())
    total = int(sum(ns))
    begin = 0
    store = {}
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            row = z["row"]
            if (
                len(row) % 2
                or not np.array_equal(row[::2, :2], row[1::2, :2])
                or not np.isin(row[:, 0], range(1, 41)).all()
            ):
                raise ValueError("Paired practice from training games only")
            view, owner, touch, valid = [z[k] for k in ("view", "owner", "touch", "valid")]
        subset = np.where(np.isin(row[:, 0], GROUPS["learn"]))[0]
        for j in range(0, len(subset), 128):
            ix = subset[j : j + 128]
            o = data.expand(view[ix])
            x = batch(o, sticks)
            v = valid[ix].copy()
            v[:, 0] = False
            prev = mind.past(owner[ix], 1)
            who = owner[ix]
            change = who != prev
            arrival = change & (who != 0)
            # Labels are for the prior interval or earlier, never a control input.
            aux = np.concatenate(
                [
                    np.eye(3, dtype="f")[prev],
                    touch[ix, :, :2],
                    touch[ix ^ 1, :, :2],
                    change[..., None],
                    arrival[..., None],
                ],
                -1,
            )
            part = dict(
                x=x,
                owner=who.astype("i8"),
                aux=aux.astype("f"),
                valid=v,
                change=change,
                arrival=arrival,
                near=(o[:, :, 17] < 3.4) & (o[:, :, 82] < 4),
                game=row[ix, 0].astype("i8"),
            )
            if sticks:
                part.update(anticipate.labels(o, valid[ix]))
            for k, arr in part.items():
                a = torch.from_numpy(arr)
                if k not in store:
                    store[k] = torch.empty((total, *a.shape[1:]), dtype=a.dtype, device=device)
                store[k][begin : begin + len(a)] = a
            begin += len(ix)
        del view, owner, touch, valid
        gc.collect()
        print("loaded", p.name, begin, flush=True)
    if begin != total or not torch.isfinite(store["x"]).all():
        raise ValueError("Invalid training parts")
    g = store["game"]
    fit = torch.where(g % 7 != 0)[0]
    check = torch.where(g % 7 == 0)[0]
    sq = su = 0
    used = 0
    for j in fit.split(256):
        a = store["x"][j][store["valid"][j]].double()
        sq = sq + (a * a).sum(0)
        su = su + a.sum(0)
        used += len(a)
    mu = su / used
    sd = (sq / used - mu.square()).clamp_min(0.015**2).sqrt().float()
    mu = mu.float()
    store["x"].sub_(mu).div_(sd).clamp_(-6, 6)
    return store, fit, check, mu, sd, used


def loss(logits, d, i):
    error = F.cross_entropy(logits[..., :3].transpose(1, 2), d["owner"][i], reduction="none")
    aux = F.binary_cross_entropy_with_logits(logits[..., 3:], d["aux"][i], reduction="none").mean(-1)
    weight = (1 + 0.85 * d["change"][i] + 0.40 * d["near"][i]) * d["valid"][i]
    return ((error + 0.28 * aux) * weight).sum() / weight.sum().clamp_min(1)


def summary(pred, truth, mask):
    k = pred.argmax(-1)
    cm = torch.bincount((truth * 3 + k)[mask], minlength=9).view(3, 3)
    return dict(n=int(cm.sum()), correct=int(cm.diag().sum()), confusion=cm.tolist())


@torch.inference_mode()
def judge(model, d, ix):
    model.eval()
    logits = torch.cat([model(d["x"][k])[0][..., :3] for k in ix.split(256)])
    who = d["owner"][ix]
    ok = d["valid"][ix]
    changed = ok & d["arrival"][ix]
    close = ok & d["near"][ix]
    losses = []
    for temp in (0.85, 0.95, 1.0, 1.08, 1.16, 1.28):
        e = F.cross_entropy((logits / temp).transpose(1, 2), who, reduction="none")
        losses.append(torch.stack([e[k].mean() for k in (ok, changed, close)]))
    losses = torch.stack(losses).cpu().numpy()
    merit = losses @ np.array([0.5, 0.25, 0.25])
    best = int(merit.argmin())
    return dict(
        logloss=float(merit[best]),
        temperature=(0.85, 0.95, 1.0, 1.08, 1.16, 1.28)[best],
        all=summary(logits, who, ok),
        gains=summary(logits, who, changed),
        near=summary(logits, who, close),
    )


def learn(args):
    d, fit, check, mu, sd, used = prepare(args.sources, args.device, args.sticks)
    print("training", used, "decisions", "features", len(mu), "check", len(check), flush=True)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
    net = (anticipate.Read if args.sticks else Observer)(len(mu)).to(args.device)
    optim = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.04)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optim, 0.0025, total_steps=args.steps, pct_start=0.075
    )
    best = None
    for step in range(1, args.steps + 1):
        net.train()
        i = fit[torch.randint(len(fit), (96,), device=args.device)]
        out = net(d["x"][i])[0]
        value = (anticipate.objective if args.sticks else loss)(out, d, i)
        optim.zero_grad(set_to_none=True)
        value.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optim.step()
        scheduler.step()
        if step == 80 or step % 250 == 0 or step == args.steps:
            metrics = judge(net, d, check)
            print(
                step,
                round(metrics["logloss"], 4),
                *[round(metrics[k]["correct"] / metrics[k]["n"], 4) for k in ("all", "near", "gains")],
                flush=True,
            )
            if best is None or metrics["logloss"] < best["validation"]["logloss"]:
                best = dict(
                    step=step,
                    validation=metrics,
                    temperature=metrics["temperature"],
                    sticks=args.sticks,
                    fit=int(used),
                    seed=args.seed,
                    steps=args.steps,
                    cfg=net.cfg,
                )
                weights = {k: v.copy() for k, v in mind.arrays(net, "eye.").items()}
    with args.dest.open("xb") as fp:
        np.savez_compressed(
            fp,
            **weights,
            **{"eye.mu": mu.cpu().numpy(), "eye.sd": sd.cpu().numpy()},
            eyeinfo=np.frombuffer(json.dumps(best, sort_keys=True).encode(), "u1"),
        )
    print(json.dumps(best), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--sticks", action="store_true", help="Predict the delayed rival blade")
    p.add_argument("--seed", type=int, default=95103)
    p.add_argument("--steps", type=int, default=2750)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    learn(p.parse_args())
