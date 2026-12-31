"""A neural prior for how long a disputed grip will last in ordinary play.

Fit on observed continuation under Link and the neural students. Only the
paired action trials can determine an advantage from changing an input.
"""

from pathlib import Path
import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from research.mentor import student
from . import observer, anticipate, mind, pool, motion, data, reach, run


TASKS = "held first10 lostEarly first share counter late outside moving enemyLate jam".split()


def training_labels(o, owner, ix, steps):
    # The public game scorer uses 100 Hz. Here the labels are the sampled
    # possession at the next 24 decisions. No labels are fed to the skater.
    future = steps[:, None] + np.arange(1, 25)
    label = owner[ix[:, None], future]
    ours = label == 1
    opponent = label == 2
    early = np.cumprod(ours, axis=1)
    contacts = (o[ix[:, None], future, 82] < 2.4) & ours
    free = (o[ix[:, None], future, 89] > 1.4) & ours
    speed = (o[ix[:, None], future, 2] > 4.0) & ours
    return np.column_stack(
        [
            early[:, 14],
            early[:, 9],
            1 - early[:, 4],
            early.mean(1),
            ours.mean(1),
            opponent.any(1),
            ours[:, -8:].mean(1),
            free.mean(1),
            speed.mean(1),
            opponent[:, -8:].mean(1),
            contacts.mean(1),
        ]
    ).astype("f")


@torch.no_grad()
def inputs(o, old, candidates, belief, enemy, phase, history, forward, device):
    def cast(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    n, k = candidates.shape[:2]
    z = motion.sensors(o, old, phase)
    u = motion.command(o[:, None], old[:, None], candidates)
    net, (xm, xs, um, us, ym, ys), _ = forward
    first = cast((z - xm) / xs).clamp(-7.0, 7.0)[:, None].expand(-1, k, -1)
    ask = cast((u - um) / us).clamp(-7.0, 7.0)
    res = net(first.flatten(0, 1), ask.flatten(0, 1)).view(n, k, 3, 6)
    p = cast(motion.reference(o, phase))[:, None] + res * cast(ys) + cast(ym)
    flip = student.flip(o[:, 10])[:, :2]
    rival = cast(enemy * flip[:, [0, 1, 0, 1]])
    loc = rival.reshape(n, 2, 2)
    away = loc[:, 1] - loc[:, 0]
    height = cast(o[:, 18:19] - o[:, 26:27])
    start = cast((o[:, 15:17] - o[:, 24:26]) * flip)
    a = p[..., 3:] - p[..., :3]
    prior = torch.cat([start, height], 1)[:, None, None].expand(-1, k, 1, -1)
    d = a - torch.cat([prior, a[:, :, :-1]], 2)
    r = (
        loc[:, None, None, 0, :]
        + cast(np.array([1 / 3, 2 / 3, 1], "f"))[None, None, :, None] * away[:, None, None, :]
    )

    def norm(x):
        return x.norm(dim=-1, keepdim=True)

    gap = norm(a)
    shape = torch.cat(
        [
            a,
            d,
            gap,
            norm(d),
            norm(a[..., :2] + r),
            p[..., 2:3],
            (a[..., :2] * r).sum(-1, keepdim=True),
            torch.exp(-4 * gap),
        ],
        -1,
    )
    h = cast(history.reshape(n, 4, 4))
    own = cast(belief[:, :3])
    neutral = own[:, 1:2] - h[:, :, 0].mean(1, keepdim=True)
    after = h[:, :, 1].amax(1, keepdim=True)
    base = torch.cat(
        [
            first[:, 0],
            rival,
            norm(loc[:, 0]),
            norm(loc[:, 1]),
            away,
            own,
            h.flatten(1),
            neutral,
            after,
            cast(o[:, 13:15] * flip),
            cast(o[:, 33:35] * flip / 40),
        ],
        -1,
    )
    return torch.cat([base[:, None].expand(-1, k, -1), ask, shape.flatten(2)], -1)


@torch.no_grad()
def collect(paths, eye, forward, device):
    net, mu, sd, spec = eye
    if not spec.get("sticks"):
        raise ValueError("Need opponent forecast")
    net.to(device)
    x, y, g, change = [], [], [], []
    for p in paths:
        with np.load(p, allow_pickle=False) as f:
            where = f["row"]
            if not np.isin(where[:, 0], range(1, 41)).all():
                raise ValueError("Only practice games are allowed")
            src, owner, valid, commands = [f[k] for k in ("view", "owner", "valid", "controls")]
        rows = np.where(np.isin(where[:, 0], pool.GROUPS["learn"]))[0]
        for j in range(0, len(rows), 112):
            use = rows[j : j + 112]
            o = data.expand(src[use])
            seq = observer.batch(o, True)
            pred = net(torch.as_tensor(((seq - mu) / sd).clip(-6, 6), device=device))[0]
            read = (pred[..., :3] / spec["temperature"]).softmax(-1).cpu().numpy()
            enemy = anticipate.estimate(o) + pred[..., 12:16].cpu().numpy()
            t = np.arange(o.shape[1])[None]
            mask = (t >= 4) & (t + 24 < valid[use].sum(1, keepdims=True))
            mask &= (
                (read[:, :, 1] >= 0.32)
                & (o[:, :, 9] < 0.5)
                & (o[:, :, 18] < 0.46)
                & (o[:, :, 29] < 1.18)
                & (o[:, :, 82] < 6)
            )
            i, steps = np.nonzero(mask)
            if not len(i):
                continue
            history = np.concatenate((read[:, :, 1:3], o[:, :, [29, 89]]), -1)
            h = history[i[:, None], steps[:, None] + np.arange(-4, 0)]
            old = commands[use[i], steps - 1, 1, 5:8]
            ask = commands[use[i], steps, 1]
            z = inputs(
                o[i, steps],
                old,
                ask[:, None],
                read[i, steps],
                enemy[i, steps],
                steps % 3,
                h,
                forward,
                device,
            )
            x.append(z[:, 0])
            y.append(training_labels(o, owner[use], i, steps))
            g.append(where[use[i], 0])
            change.append((h[:, :, 1] > 0.56).any(1))
        print("candidate grips", sum(map(len, x)), flush=True)
        del src, owner, valid, commands
    return torch.cat(x), np.concatenate(y), np.concatenate(g), np.concatenate(change)


class Prior(nn.Module):
    def __init__(self, n, width=112):
        super().__init__()
        self.cfg = dict(n=n, width=width)
        self.net = nn.Sequential(
            nn.Linear(n, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, len(TASKS)),
        )

    def forward(self, x):
        return self.net(x)


def read(f, cfg, device="cpu"):
    net = Prior(**cfg["architecture"])
    net.load_state_dict({k: torch.from_numpy(f["retain." + k]) for k in net.state_dict()})
    return (
        net.to(device).eval(),
        torch.as_tensor(f["retain.mu"], device=device),
        torch.as_tensor(f["retain.sd"], device=device),
    )


@torch.no_grad()
def evaluate(net, x, y, g, change):
    estimates = net(x).sigmoid()
    tr = torch.as_tensor(g % 7 != 0, device=x.device)
    mean = y[tr].mean(0)
    result = {}
    for name, subset in [("all", g % 7 == 0), ("turnover", (g % 7 == 0) & change)]:
        if not subset.any():
            continue
        part = torch.as_tensor(subset, device=x.device)
        truth = y[part]
        a = (mean - truth).square().mean(0)
        b = (estimates[part] - truth).square().mean(0)
        applicable = tr if name == "all" else tr & torch.as_tensor(change, device=x.device)
        level = y[applicable].mean(0)
        c = (level - truth).square().mean(0)
        outcome = {}
        for j, k in enumerate(TASKS):
            guess = estimates[part, j]
            order = torch.argsort(guess)
            quantiles = [float(truth[z, j].mean()) for z in order.tensor_split(4) if len(z)]
            outcome[k] = dict(
                rate=float(truth[:, j].mean()),
                predicted=float(guess.mean()),
                prior=float(a[j]),
                conditional=float(c[j]),
                model=float(b[j]),
                byIncreasingRisk=quantiles,
            )
        result[name] = dict(n=int(part.sum()), cost=outcome)
        print(
            name,
            int(part.sum()),
            "half second",
            outcome["held"],
            "counter",
            outcome["counter"],
            flush=True,
        )
    return result


def fit(args):
    d = args.device
    torch.manual_seed(args.seed)
    forward = reach.load_motion(args.motion, d)
    with np.load(args.eye, allow_pickle=False) as f:
        eye = observer.read(f, json.loads(f["eyeinfo"].tobytes()))
    x, y, g, change = collect(args.sources, eye, forward, d)
    if not np.isfinite(y).all() or not x.isfinite().all():
        raise ValueError("Invalid grip")
    valid = g % 7 != 0
    examples = torch.as_tensor(np.flatnonzero(valid), device=d)
    recent = torch.as_tensor(np.flatnonzero(valid & change), device=d)
    if not len(recent) or valid.all():
        raise ValueError("Need held practice and turnovers")
    # Clear no-grad boundaries for the trainable model.
    y = torch.as_tensor(y, device=d)
    if args.review:
        with np.load(args.dest, allow_pickle=False) as f:
            cfg = json.loads(f["retaincfg"].tobytes())
            if cfg["motion"] != run.digest(args.motion) or cfg["reader"] != run.digest(args.eye):
                raise ValueError("Wrong reader or wrist model")
            m, center, sd = read(f, cfg, d)
        checks = evaluate(m, ((x - center) / sd).clamp(-6, 6), y, g, change)
        with args.report.open("x", encoding="utf8") as f:
            json.dump(dict(settings=cfg, diagnostic=checks), f, indent=2, allow_nan=False)
        return
    center = x[examples].double().mean(0).float()
    sd = x[examples].double().std(0).float().clamp_min(0.015)
    x = ((x - center) / sd).clamp(-6, 6)
    m = Prior(x.shape[1]).to(d)
    opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=0.025)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0018, total_steps=args.steps, pct_start=0.1)

    def sample(group, n):
        return group[torch.randint(len(group), (n,), device=d)]

    print("fit", len(examples), "after opponent", len(recent), flush=True)
    for t in range(args.steps):
        ix = torch.cat([sample(examples, 416), sample(recent, 96)])
        req = x[ix]
        output = m(req + torch.randn_like(req) * 0.018)
        loss = F.binary_cross_entropy_with_logits(output, y[ix])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.6)
        opt.step()
        sch.step()
    m.eval()
    checks = evaluate(m, x, y, g, change)
    spec = dict(
        architecture=m.cfg,
        fit=len(examples),
        recent=len(recent),
        steps=args.steps,
        seed=args.seed,
        reader=run.digest(args.eye),
        motion=run.digest(args.motion),
    )
    with args.dest.open("xb") as f:
        np.savez_compressed(
            f,
            **mind.arrays(m, "retain."),
            **{"retain.mu": center.cpu().numpy(), "retain.sd": sd.cpu().numpy()},
            retaincfg=np.frombuffer(json.dumps(spec, sort_keys=True).encode(), "u1"),
        )
    with args.report.open("x", encoding="utf8") as f:
        json.dump(dict(settings=spec, diagnostic=checks), f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("eye", "motion", "dest", "report"):
        p.add_argument(k, type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=1900)
    p.add_argument(
        "--review", action="store_true", help="Score the supplied frozen model without fitting"
    )
    p.add_argument("--seed", type=int, default=31158)
    torch.set_num_threads(1)
    fit(p.parse_args())
