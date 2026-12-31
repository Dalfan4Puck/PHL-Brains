"""Predict the result of a short stick action, from actual two-player practice.
Counterfactuals are audited separately in forks.py. Correlation on the old
skater's own actions alone is not evidence the new choice will work.
"""

from pathlib import Path
import argparse
import json
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from research.mentor import student
from . import actor, mind, data


def dot(u, v):
    return (u * v).sum(-1)


def cross(u, v):
    return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]


def unit(q):
    return q / np.linalg.norm(q, axis=-1, keepdims=True).clip(0.01)


def angles(u):
    x = u[:, 0] + 0.50
    z = u[:, 1] - 0.30
    return np.column_stack(
        (
            np.degrees(np.arccos((np.hypot(x, z) / 2.50).clip(0.1, 1.0))),
            np.degrees(np.arctan2(x, z)).clip(-94.0, 94.0),
        )
    )


def cues(o, prior, request, belief, spin):
    """Resolve a proposed action into radial and tangential motion in the player's hand."""
    sign = student.flip(o[:, 10])
    axes = sign[:, :2]
    v = o[:, 3:5] * axes
    p = o[:, 15:17] * axes
    b = o[:, 24:26] * axes
    blade_speed = o[:, 27:29] * axes
    turn = spin * o[:, 10]
    vel = o[:, 19:21] * axes
    r, t, rv = [q * axes for q in mind.relative(o)]
    own = unit(o[:, 33:35] * axes - r)
    current = request[:, 5:8] * sign
    last = prior[:, 5:8] * sign
    movement = current - last
    phi = np.radians(current[:, 2])
    radial = np.column_stack([np.sin(phi), np.cos(phi)])
    side = np.column_stack([np.cos(phi), -np.sin(phi)])
    features = [
        current,
        movement,
        current[:, 1:] - angles(b),
        request[:, 0] * o[:, 10],
        request[:, 1:5],
        dot(r, own),
        dot(rv, own),
        dot(v, own),
        dot(vel, own),
        dot(v, unit(vel)),
        dot(vel, unit(rv)),
        dot(vel - v, unit(p)),
        dot(vel - blade_speed, unit(p - b)),
        cross(unit(p - r), unit(p)),
        cross(unit(p), unit(vel)),
        dot(vel - blade_speed, side),
        dot(vel - blade_speed, radial),
    ]
    travel = belief[:, 11:].reshape(len(o), -1, 2) * mind.SCALES[:, None] * axes[:, None, :]
    for j, delay in enumerate((0.0, 0.052, 0.10, 0.172)):
        delta = vel * delay
        if j:
            pred = travel[:, 0] * (delay / 0.1) if j < 3 else 0.28 * travel[:, 0] + 0.72 * travel[:, 1]
            delta = 0.45 * delta + 0.55 * pred
        h = turn * delay
        u = p + delta - v * delay
        vec = np.column_stack(
            (u[:, 0] * np.cos(h) - u[:, 1] * np.sin(h), u[:, 0] * np.sin(h) + u[:, 1] * np.cos(h))
        )
        foe = t + (rv - v) * delay
        a = angles(vec)
        error = a - current[:, 1:]
        goal = np.column_stack((np.maximum(29.0 - v[:, 1] * 0.17, a[:, 0]), a[:, 1]))
        extent = np.cos(np.radians(current[:, 1].clip(28, 81))) * 2.5
        where = radial * extent[:, None] + np.array([-0.50, 0.30], "f")
        # Target errors in metres as well as angles. Close, flat blades
        # can keep a soft second touch even when angles have wrapped.
        miss = vec - where
        dy = dot(side, miss)
        dz = dot(radial, miss)
        features.extend(
            [
                error.clip(-40, 40),
                error.clip(-7, 7),
                (goal - current[:, 1:]).clip(-12, 12),
                np.hypot(dy, dz).clip(0, 2.5),
                dy.clip(-1, 1),
                dz.clip(-1, 1),
                dot(side, vec - foe).clip(-3, 3),
                cross(unit(vec - foe), unit(vel - v)),
                np.exp(-3.0 * np.hypot(dy, dz)),
            ]
        )
    return np.column_stack(features).astype("f")


def outcomes(d, o, rows, t):
    """Future labels only. Require the whole outcome window in the source shift."""
    idx = rows[:, None]
    jj = t[:, None] + np.arange(1, 22)
    us = d["owner"][idx, jj] == 1
    them = d["owner"][idx, jj] == 2
    hit = d["touch"][idx, jj, 1]
    rival = d["touch"][idx ^ 1, jj, 1]
    q = o[idx, jj]
    gap = o[idx ^ 1, jj, 29]
    go = q[:, :, 2] >= 4.0
    pinned = hit & us
    pressing = hit & ~rival & us
    tap = d["touch"][rows, t, 2]
    both = hit & rival
    # If we are behind, a safe play must increase distance from the net,
    # separate the puck and take the other stick out of play.
    target = q[:, :, 33:35] - q[:, :, 15:17]
    depth = mind.norm(target)[..., 0]
    old = np.linalg.norm(o[rows, t, 33:35] - o[rows, t, 15:17], axis=1)
    safe = (gap > 1.4) & (depth >= old[:, None]) & (dot(target, q[:, :, 19:21]) <= 0)
    out = []
    for start, end in ((0, 4), (4, 11), (11, 21)):
        sl = slice(start, end)

        def mean(v):
            return v[:, sl].mean(1)

        out.extend(
            [
                mean(us),
                mean(them),
                mean(go & us),
                mean(pressing),
                mean(both),
                mean(safe & ~them),
                mean(np.exp(-3 * q[:, :, 29])),
                mean(np.exp(-3 * gap)),
                mean((q[:, :, 36] < 0.65) | (q[:, :, 2] < 1.0)),
            ]
        )
    clear = (safe[:, 8:15] & ~them[:, 8:15]).any(1) & tap & ~them[:, 6:12].any(1)
    repeat = pressing[:, :7].any(1) & pressing[:, 12:].any(1)
    rolling = (np.diff(q[:, :, 29], axis=1) > 0.065).any(1) & repeat
    out.extend([tap, clear, pinned[:, 3:18].all(1), rolling, us[:, 3:18].all(1), them[:, 3:18].all(1)])
    return np.column_stack(out).astype("f")


def sample(paths, reader, device):
    net, mu, sd, _ = reader
    net.to(device)
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            r = dict(f)
        if not np.isin(r["row"][:, 0], range(1, 41)).all():
            raise ValueError("Use practice only")
        valid = np.flatnonzero(r["row"][:, 0] % 8 != 0)
        for start in range(0, len(valid), 192):
            ix = valid[start : start + 192]
            if not np.array_equal(ix[::2] ^ 1, ix[1::2]):
                raise ValueError("Missing opponent")
            d = {k: v[ix] for k, v in r.items()}
            o = data.expand(d["view"])
            early = mind.past(o, 1)
            later = mind.past(o, 3)
            owner = d["owner"]
            x = mind.perception(o, early, later)
            with torch.no_grad():
                belief = (
                    mind.summary(net(torch.from_numpy(((x - mu) / sd).clip(-6, 6)).to(device))[0])
                    .cpu()
                    .numpy()
                )
            cue = (o[:, :, 29] < 3.4) & (o[:, :, 89] < 5.8) & (o[:, :, 82] < 6) & (o[:, :, 18] < 0.53)
            time = np.arange(o.shape[1])[None, :]
            loc = (time >= 1) & (time + 21 < d["valid"].sum(1)[:, None])
            mask = cue & loc & ((owner != 0) | (belief[:, :, 1:3].max(-1) > 0.42))
            rows, t = np.nonzero(mask)
            if not len(rows):
                continue
            pri = d["controls"][rows, t - 1, 1]
            u = d["controls"][rows, t, 1]
            views = actor.scene(o[mask], early[mask], later[mask], belief[mask], pri)
            spin = actor.turnrate(o[mask], early[mask], later[mask])[:, 0]
            hand = cues(o[mask], pri, u, belief[mask], spin)
            y = outcomes(d, o, rows, t)
            yield np.column_stack([views, hand]), y, d["row"][rows, 0]


class Forecast(nn.Module):
    def __init__(self, inputs, width=128):
        super().__init__()
        self.cfg = dict(inputs=inputs, width=width)
        self.net = nn.Sequential(
            nn.Linear(inputs, width),
            nn.SiLU(),
            nn.Dropout(0.06),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 33),
        )

    def forward(self, x):
        return self.net(x)


def fit(a):
    torch.manual_seed(a.seed)
    begin = time.monotonic()
    if a.device == "cuda":
        torch.set_float32_matmul_precision("high")
    results = list(sample(a.sources, mind.load(a.reader), a.device))
    x, y, games = (torch.as_tensor(np.concatenate(v), device=a.device) for v in zip(*results))
    train = torch.where(games % 7 != 0)[0]
    valid = torch.where(games % 7 == 0)[0]
    if not len(valid) or not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("Bad data")
    mu = x[train].double().mean(0).float()
    sd = x[train].double().std(0).float().clamp(min=0.045)
    x = ((x - mu) / sd).clamp(-6, 6)
    print("skaters", x.shape, len(train), len(valid), round(time.monotonic() - begin, 2), flush=True)
    arrays = dict(mu=mu.cpu().numpy(), sd=sd.cpu().numpy())
    for j in range(a.ensemble):
        model = Forecast(len(mu)).to(a.device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.035)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=0.002, pct_start=0.12, total_steps=a.steps
        )
        best = 1e3
        for i in range(a.steps):
            model.train()
            k = train[torch.randint(len(train), (1024,), device=a.device)]
            score = F.binary_cross_entropy_with_logits(model(x[k]), y[k])
            opt.zero_grad(set_to_none=True)
            score.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.2)
            opt.step()
            sched.step()
            if (i + 1) % 240 == 0 or i + 1 == a.steps:
                model.eval()
                with torch.no_grad():
                    estimate = model(x[valid])
                    cost = F.binary_cross_entropy_with_logits(estimate, y[valid])
                    if float(cost) < best:
                        best = float(cost)
                        saved = {key: v.copy() for key, v in mind.arrays(model, f"value{j}.").items()}
                        err = (estimate.sigmoid() - y[valid]).abs().mean(0)
                        at = i + 1
        arrays.update(saved)
        print(
            j,
            at,
            round(best, 5),
            err[[0, 9, 18, 27, 28, 30, 31]].cpu().numpy().round(3),
            round(time.monotonic() - begin, 1),
            flush=True,
        )
    desc = dict(
        cfg=model.cfg,
        ensemble=a.ensemble,
        train=len(train),
        valid=len(valid),
        seed=a.seed,
        steps=a.steps,
    )
    with a.dest.open("xb") as f:
        np.savez_compressed(f, about=np.frombuffer(json.dumps(desc).encode(), "u1"), **arrays)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("reader", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--seed", type=int, default=83719)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=1680)
    p.add_argument("--ensemble", type=int, default=3)
    fit(p.parse_args())
