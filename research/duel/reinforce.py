"""Reward movement and second touches that worked in real opposed CTU practice.
Fine tune the chase policy, leaving Student 6 and the possession reader frozen.
"""

from pathlib import Path
import argparse
import copy
import json
import numpy as np
import torch
from torch.nn import functional as F
from research.mentor import student
from . import actor, data, mind


def windows(a, lo, hi):
    k = np.arange(a.shape[1])[:, None] + np.arange(lo, hi)
    return a[:, k.clip(0, a.shape[1] - 1)]


def grade(q, o):
    own = q["owner"] == 1
    attack = q["owner"] == 2
    valid = q["valid"]
    tap = q["touch"][:, :, 1]
    j = np.arange(len(own)) ^ 1
    moved = own & (o[:, :, 2] > 4)
    # Credit taking the puck while moving and making a clean next contact.
    # Taps alone are worth little, winning it a second time is more useful.
    clean = tap & ~tap[j] & own
    contest = windows(attack, -8, 1).any(-1)
    fast = windows(moved & valid, 6, 24).mean(-1)
    keep = windows(own & valid, 4, 21).mean(-1)
    won = windows(clean & valid, 3, 12).any(-1) & windows(clean & valid, 13, 24).any(-1)
    lead = o[:, :, 80:82] + 0.1 * o[:, :, 84:86]
    lane = o[:, :, 33:35] - lead
    behind = (lead * lane).sum(-1) > 0.65 * np.linalg.norm(lane, axis=-1)
    outlet = windows((o[j, :, 29] > 1.35) & valid, 8, 18).mean(-1)
    hit = windows(tap & valid, 1, 9).any(-1)
    avoided = windows(attack | ~valid, 7, 17).mean(-1)
    spilled = windows(attack | ~valid, 12, 21).mean(-1)
    # An opponent losing it into open ice without any attempt from us
    # doesn't pay the extra clear reward.
    relief = hit * (1.0 - avoided) * outlet * (1.0 + behind * 0.64)
    crowded = windows(tap & tap[j], 1, 10).mean(-1)
    pinned = windows(tap & own, 1, 17).all(-1)
    d = o[:, :, 29]
    future = windows(d, 6, 23).min(-1)
    gain = ((d - future) / 3).clip(-0.6, 0.9)
    cost = windows(((o[:, :, 36] < 0.6) | (o[:, :, 2] < 1.0)) & valid, 4, 18).mean(-1)
    value = (
        1.2 * fast
        + keep
        + 0.45 * won
        + 0.22 * gain
        + 0.65 * relief
        - 0.21 * spilled
        - 0.33 * crowded
        - 0.24 * pinned
        - 0.35 * cost
    )
    return value.astype("f"), (hit & contest).astype("f"), (keep > 0.6).astype("f")


def rows(files, reader, device):
    model, mu, sd, _ = reader
    model.to(device)
    for p in files:
        with np.load(p, allow_pickle=False) as f:
            q = dict(f)
        games = q["row"][:, 0]
        if not np.isin(games, range(1, 41)).all():
            raise ValueError("Training only")
        ids = np.flatnonzero(games % 8 != 0)
        for ix in np.array_split(ids, 1 + len(ids) // 256):
            if not np.array_equal(ix[::2] ^ 1, ix[1::2]):
                raise ValueError("Lost a training opponent")
            part = {k: v[ix] for k, v in q.items()}
            o = data.expand(part["view"])
            one, three = mind.past(o, 1), mind.past(o, 3)
            x = mind.perception(o, one, three)
            with torch.no_grad():
                pred = (
                    mind.summary(model(torch.from_numpy(((x - mu) / sd).clip(-6, 6)).to(device))[0])
                    .cpu()
                    .numpy()
                )
            control = part["controls"][:, :, 1]
            prev = mind.past(control, 1)
            prev[:, 0, :5] = 0
            prev[:, 0, 5:] = student.reset_wrist(o[:, 0]) * student.flip(o[:, 0, 10])
            who = part["owner"]
            live = part["valid"].sum(-1)[:, None] - np.arange(who.shape[1])
            use = ((who == 2) | (pred[..., 2] > 0.32)) & (live > 10)
            value, hit, kept = grade(part, o)
            side = o[use][:, 10]
            feet = control[use][:, :5].copy()
            feet[:, 0] *= side
            diff = (feet[:, None] - actor.ACTIONS[None]) * [1.8, 1.5, 0.60, 1.0, 0.95]
            target = np.argmin((diff * diff).sum(-1), -1)
            hand = (
                (control[use][:, 6:8] - prev[use][:, 6:8])
                * student.flip(side)[:, 1:]
                / student.SCALE[1:]
            )
            cue = actor.scene(o[use], one[use], three[use], pred[use], prev[use])
            yield (
                cue,
                target,
                hand,
                value[use],
                hit[use],
                kept[use],
                o[use][:, 17],
                np.broadcast_to(games[ix, None], who.shape)[use],
            )


def train(a):
    torch.manual_seed(a.seed)
    if a.device == "cuda":
        torch.set_float32_matmul_precision("high")
    parent = actor.load(a.parent)
    reader, net, mu, sd = parent[:4]
    path, pmu, psd, _ = parent[6]
    batch = list(rows(a.sources, reader, a.device))
    inputs, feet, hands, score, tapped, won, dist, games = (
        torch.as_tensor(np.concatenate(t), device=a.device) for t in zip(*batch)
    )
    training = torch.where(games % 7 != 0)[0]
    test = torch.where(games % 7 == 0)[0]

    def fixed(x, mean, scale):
        return (
            (x - torch.as_tensor(mean, device=x.device)) / torch.as_tensor(scale, device=x.device)
        ).clamp(-6, 6)

    x = fixed(inputs, mu, sd)
    u = fixed(inputs, pmu, psd)
    net = net.to(a.device)
    path = path.to(a.device)
    with torch.no_grad():
        oldfoot, oldhand = net(x)
        oldroute = path(u)[0]
    # Advantage-weighted regression. The old neural proposals anchor the fit at
    # unrewarded decisions and after an unlucky bounce. A small group of clean
    # recoveries can still have a big influence at the reach where they happened.
    odds = ((score - 0.20) * 1.18).clamp(-1.5, 3.0).exp()
    near = (1.35 - 0.25 * dist).clamp(0, 1)
    stick = odds * (0.18 + 0.30 * tapped + 0.24 * near + 0.26 * won)
    skates = odds * (0.46 + 0.4 * tapped + 0.34 * won)
    print("fit", len(training), "held", len(test), int(won[training].sum()), flush=True)
    params = list(net.parameters()) + list(path.parameters())
    opt = torch.optim.AdamW(params, lr=0.00036, weight_decay=0.02)
    lr = torch.optim.lr_scheduler.OneCycleLR(opt, 0.00045, total_steps=a.steps, pct_start=0.12)

    def loss(ix):
        z, h = net(x[ix])
        v = path(u[ix])[0]
        target = feet[ix]

        def leg(y, anchor):
            ce = F.cross_entropy(y, target, reduction="none")
            stay = F.kl_div(y.log_softmax(1), anchor[ix].softmax(1), reduction="none").sum(-1)
            return (skates[ix] * ce + 1.2 * stay).mean()

        arm = F.smooth_l1_loss(h[:, :2], hands[ix], beta=0.085, reduction="none").sum(1)
        retain = F.smooth_l1_loss(h[:, :2], oldhand[ix, :2], beta=0.10, reduction="none").sum(1)
        return leg(z, oldfoot) + leg(v, oldroute) + 3.3 * (stick[ix] * arm + 0.48 * retain).mean()

    best = float("inf")
    for i in range(a.steps):
        net.train()
        path.train()
        ix = training[torch.randint(len(training), (1536,), device=a.device)]
        cost = loss(ix)
        opt.zero_grad(set_to_none=True)
        cost.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        lr.step()
        if (i + 1) % 200 == 0 or i + 1 == a.steps:
            net.eval()
            path.eval()
            with torch.no_grad():
                error = float(loss(test))
                print(i + 1, round(error, 4), flush=True)
                if error < best:
                    best = error
                    pair = copy.deepcopy(net).cpu(), copy.deepcopy(path).cpu()
                    at = i + 1
    with np.load(a.parent, allow_pickle=False) as f:
        out = dict(f)
    cfg = json.loads(out["settings"].tobytes())
    cfg["real"] = dict(seed=a.seed, fit=len(training), calibration=len(test), step=at)
    out.update(mind.arrays(pair[0], "motor."))
    out.update(mind.arrays(pair[1], "path."))
    out["settings"] = np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1")
    with a.dest.open("xb") as f:
        np.savez_compressed(f, **out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("parent", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--seed", type=int, default=55742)
    train(p.parse_args())
