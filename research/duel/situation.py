"""Learn how a confrontation is developing, using both seats for labels only."""

from pathlib import Path
import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from phl_brains.ctu.geometry import NET
from . import actor, mind, data


class Situation(nn.Module):
    def __init__(self, inputs, width=96):
        super().__init__()
        self.cfg = dict(inputs=inputs, width=width)
        self.net = nn.Sequential(
            nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 14)
        )

    def forward(self, x):
        return self.net(x)


def measures(o):
    # Current and delayed geometry in the skater's frame. Both hypotheses
    # are estimated continuously. The reader estimates who has control.
    v = o[..., 3:5]
    disk = o[..., 15:17]
    rival, tip, rv = mind.relative(o)

    def f(a, b):
        return (a * b).sum(-1, keepdims=True)

    parts = [
        v,
        rv,
        rival.clip(-12, 12),
        disk.clip(-12, 12),
        o[..., 19:21],
        o[..., 5:9],
        o[..., [17, 23, 29, 36, 39, 82, 88, 89]].clip(-12, 12),
    ]

    def along(g, body, speed, foe):
        u = g / mind.norm(g).clip(0.1)
        side = u[..., [1, 0]] * np.array([1, -1], "f")
        spare = foe - speed
        parts.extend(
            [
                u,
                f(body, u).clip(-10, 10),
                f(body, side).clip(-10, 10),
                f(speed, u),
                f(foe, u),
                f(speed, side),
                f(foe, side),
                f(spare, u),
                f(spare, side),
            ]
        )
        for t in (0.23, 0.48, 0.84):
            ahead = body + spare * t
            parts.extend([f(ahead, u).clip(-8, 8), mind.norm(ahead).clip(0, 9)])

    along(o[..., 30:32], rival, v, rv)
    along(o[..., 33:35] - rival, -rival, rv, v)
    for t in (0, 0.12, 0.27):
        dist = disk + t * o[..., 19:21]
        for blade, s in ((tip, rv), (o[..., 24:26], v)):
            offset = dist - (blade + t * s)
            parts.extend([offset.clip(-4, 4), mind.norm(offset).clip(0, 5)])
    return np.concatenate(parts, -1).astype("f")


def labels(o, q):
    # Closest opponent X and Z are mirrored around rink centre for blue.
    other = np.arange(len(o)) ^ 1
    sep = -o[other, :, 11:13] - o[:, :, 11:13]
    g = np.array([0.0, NET], "f") - o[:, :, 11:13]
    axis = g / mind.norm(g).clip(0.2)
    forward = (sep * axis).sum(-1)
    r = o[:, :, 13]
    f = o[:, :, 14]
    v = o[:, :, 3]
    w = o[:, :, 4]
    vel = np.stack((f * v - r * w, r * v + f * w), -1)
    rush = (axis * vel).sum(-1)
    approach = (forward > 1.15) & (rush > 2.4)
    past = (forward < -0.65) & (rush > 2.7)
    kind = approach.astype(int) + past.astype(int) * 2
    time = np.arange(o.shape[1])[:, None]
    now = (time + np.arange(1, 10)).clip(max=o.shape[1] - 1)
    will = (time + np.arange(3, 17)).clip(max=o.shape[1] - 1)
    target = np.stack((kind, kind[other], kind[:, now[:, 5]], kind[other][:, now[:, 5]]), -1)
    # A late chance requires a reachable blade, not simply the nearest skater.
    ready = ((o[:, :, 29] < 0.86) & (o[:, :, 26] < 0.19) & q["valid"])[:, now].any(2)
    challenge = q["touch"][:, :, 2]
    gap = (o[:, :, 17] < 3.15)[:, will].any(2)
    imminent = (0.44 * ready + 0.36 * challenge + 0.20 * gap).astype("f")
    return target, np.stack((imminent, imminent[other]), -1)


def learn(a):
    torch.manual_seed(a.seed)
    if a.device == "cuda":
        torch.set_float32_matmul_precision("high")
    rows = []
    for path in a.sources:
        with np.load(path, allow_pickle=False) as f:
            q = dict(f)
        ids = q["row"][:, 0]
        if not np.isin(ids, [i for i in range(1, 41) if i % 8]).all():
            raise ValueError("Training only")
        o = data.expand(q["view"])
        target, pressure = labels(o, q)
        use = q["valid"] & (o[..., 82] < 16)
        age = q["valid"].sum(1)[:, None] - np.arange(o.shape[1])
        first = np.broadcast_to(np.arange(o.shape[1]) == 0, use.shape) & use
        rows.append(
            (
                measures(o[use]),
                target[use],
                pressure[use],
                age[use],
                first[use],
                np.broadcast_to(ids[:, None], use.shape)[use],
            )
        )
    x, label, pressure, age, first, games = (
        torch.as_tensor(np.concatenate(g), device=a.device) for g in zip(*rows)
    )
    train = torch.where(games % 7 != 0)[0]
    val = torch.where((games % 7 == 0) & first)[0]
    mu = x[train].double().mean(0).float()
    sd = x[train].double().std(0).float().clamp(min=0.06)
    x = ((x - mu) / sd).clamp(-6, 6)
    net = Situation(len(mu)).to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0025, pct_start=0.09, total_steps=a.steps)
    print("learn", len(train), len(val), flush=True)
    for i in range(a.steps):
        k = train[torch.randint(len(train), (1536,), device=a.device)]
        y = net(x[k])
        error = F.cross_entropy(y[:, :12].view(-1, 4, 3).transpose(1, 2), label[k], reduction="none")
        future = F.binary_cross_entropy_with_logits(y[:, 12:], pressure[k], reduction="none")
        w = (age[k] > 8)[:, None].float()
        cost = error[:, :2].mean() + 0.5 * (error[:, 2:] * w).mean() + 0.50 * (future * w).mean()
        opt.zero_grad(set_to_none=True)
        cost.backward()
        opt.step()
        sched.step()
    with torch.inference_mode():
        y = net.eval()(x[val])
        z = y[:, :12].reshape(-1, 4, 3).argmax(2)
        print("opening classification", ((z == label[val]).float().mean(0)).cpu().numpy(), flush=True)
    spec = dict(cfg=net.cfg, steps=a.steps, seed=a.seed, examples=len(train))
    with a.dest.open("xb") as f:
        np.savez_compressed(
            f,
            scene_mu=mu.cpu().numpy(),
            scene_sd=sd.cpu().numpy(),
            scene_spec=np.frombuffer(json.dumps(spec).encode(), "u1"),
            **mind.arrays(net, "situation."),
        )


def read(f, spec):
    m = Situation(**spec["cfg"])
    m.load_state_dict({k: torch.from_numpy(f["situation." + k]) for k in m.state_dict()})
    return m.eval(), f["scene_mu"], f["scene_sd"], spec


def infer(bundle, o):
    model, mu, sd, spec = bundle
    x = measures(o)
    y = model(torch.from_numpy(((x - mu) / sd).clip(-6, 6)))
    categories = y[0, :12].reshape(4, 3).softmax(1).numpy()
    odds = y[0, 12:].sigmoid().numpy()
    return 0.81 * categories[:2] + 0.19 * categories[2:], odds, spec


def attach(settings, parent, dest, offense=None, defense=True, level=0.48):
    with np.load(parent, allow_pickle=False) as f:
        w = dict(f)
    cfg = json.loads(w["settings"].tobytes())
    with np.load(settings, allow_pickle=False) as f:
        spec = json.loads(f["scene_spec"].tobytes())
        spec.update(attack=bool(offense), defense=defense, level=level)
        cfg["situation"] = spec
        w.update({k: f[k] for k in f if k != "scene_spec"})
    if offense:
        with np.load(offense, allow_pickle=False) as f:
            ext = json.loads(f["settings"].tobytes())
            if any(not np.array_equal(f[k], w[k]) for k in f if k.startswith("reader.")):
                raise ValueError("Mismatched readers")
            cfg["protection"] = ext["paths"]
            cfg["risk"] = ext["risk"]
            w.update({k: f[k] for k in f if k.startswith("sense.") or k in ("smu", "ssd")})
            w.update({"save." + k: f[k] for k in f if k.startswith("path.") or k in ("pmu", "psd")})
    if not defense:
        cfg["meta"].update(feet=False, amount=0.0, threshold=1.01)
        cfg["paths"].update(chase=0.0)
    w["settings"] = np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1")
    with dest.open("xb") as f:
        np.savez_compressed(f, **w)
    actor.load(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="task", required=True)
    fit = sub.add_parser("fit")
    fit.add_argument("dest", type=Path)
    fit.add_argument("sources", type=Path, nargs="+")
    fit.add_argument("--steps", type=int, default=2100)
    fit.add_argument("--seed", type=int, default=22539)
    fit.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    mix = sub.add_parser("attach")
    for k in ("settings", "parent", "dest"):
        mix.add_argument(k, type=Path)
    mix.add_argument("--offense", type=Path)
    mix.add_argument("--defense", action=argparse.BooleanOptionalAction, default=True)
    mix.add_argument("--level", type=float, default=0.48)
    args = p.parse_args()
    if args.task == "fit":
        learn(args)
    else:
        attach(**{k: v for k, v in vars(args).items() if k != "task"})
