"""Learn how a human pursuer carries the blade while contact is unlikely.
Use only our own pose, motion and puck when predicting the next ready position.
An existing neural contact estimate restores the contest wrist on approach.
"""

from pathlib import Path
import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from research import replays
from research.mentor import student
from . import mind, pace


class Ready(nn.Module):
    def __init__(self, inputs, width=112):
        super().__init__()
        self.cfg = dict(inputs=inputs, width=width)
        self.model = nn.Sequential(
            nn.Linear(inputs, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 13),
        )

    def forward(self, x):
        return self.model(x)


def read(d, spec):
    net = Ready(**spec["cfg"])
    net.load_state_dict({k: torch.from_numpy(d["ready." + k]) for k in net.state_dict()})
    return net.eval(), d["rdmu"], d["rdsd"], spec


def features(hand, disk, pvel, height, body, blade, bvel, level, roll):
    # Lateral lanes mirror. All heights, velocities and distances stay metric.
    sign = np.stack([hand, np.ones_like(hand)], 1)
    x, z, p, t, tip = [a * sign for a in (disk, pvel, body, blade, bvel)]
    relative = z - p
    moving = tip - p
    gap = x - t

    def distance(q):
        return np.linalg.norm(q, axis=1)

    closing = -(x * relative).sum(1) / distance(x).clip(0.1)
    columns = [
        x.clip(-20, 20),
        z.clip(-20, 20),
        height,
        p,
        t,
        moving.clip(-20, 20),
        level,
        distance(t),
        distance(p),
        distance(x),
        closing,
        hand,
        roll * hand,
        student.angles(t),
    ]
    for dt in (0.0, 0.15, 0.33, 0.55):
        where = x + dt * relative
        d = distance(where)
        columns.extend(
            (where / d[:, None].clip(0.2), d.clip(0, 25), distance(gap + dt * relative).clip(0, 25))
        )
    return np.column_stack(columns).astype("f")


def human(g, inverse=None):
    horizon = 12 if inverse is None else 18
    for k, span in enumerate(g.stretches()):
        b = g.body[span]
        p = g.puck[span]
        f = g.flag[span]
        n = len(p)
        t, j, d, v, ok = pace.situations(p, b, f[:, :, 3], pace.HUMAN)
        take = ok & (t + horizon < n) & (d > 2.3) & (d < 24)
        if not take.any():
            continue
        t, j = t[take], j[take]
        nxt = t[:, None] + np.arange(1, horizon + 1)
        later = b[nxt, j[:, None]]
        here = b[t, j]
        hand = g.hand[k, j].astype("f")
        p2 = p[t]
        x = features(
            hand,
            pace.frame(here, p2[:, [0, 2]] - here[:, :2]),
            pace.frame(here, p2[:, [3, 5]]),
            p2[:, 1],
            pace.frame(here, here[:, 2:4]),
            pace.frame(here, here[:, [7, 9]] - here[:, :2]),
            pace.frame(here, here[:, [10, 12]]),
            here[:, 8],
            f[t, j, 6],
        )
        keep = np.linalg.norm(p[nxt][..., [0, 2]] - later[..., :2], axis=2)
        near = keep.min(1) < 3.4
        behind = (keep[:, 0] - keep[:, -1]) / ((horizon - 1) / 30.0)
        fallen = f[nxt, j[:, None], 3].any(1)
        future = pace.frame(later, later[..., [7, 9]] - later[..., :2])
        vec = future[:, 3:7].mean(1)
        vec[:, 0] *= hand
        angles = student.angles(vec)
        roll = f[t + 5, j, 6] * hand
        if inverse is not None:
            level = later[:, 3:7, 8].mean(1)
            speed = pace.frame(later, later[..., 2:4])[:, 3:7].mean(1)
            speed[:, 0] *= hand
            angles = inverse(vec, level, roll, speed)
        y = np.column_stack(
            [(angles[:, 0] - 27) / 16, angles[:, 1] / 45, near, behind.clip(-16, 16) / 8, roll + 4]
        )
        yield x[~fallen], y[~fallen].astype("f")


def infer(bundle, o, old, aim, belief, p):
    model, mu, sd, cfg = bundle
    h = o[:, 10]
    x = features(
        h,
        o[:, 15:17],
        o[:, 19:21],
        o[:, 18],
        o[:, 3:5],
        o[:, 24:26],
        o[:, 27:29],
        o[:, 26],
        old[:, 0] * h,
    )
    v = model(torch.from_numpy(((x - mu) / sd).clip(-5, 5)))[0]
    approach = max(float(belief[0, 6]), float(v[2].sigmoid()))
    # The chance of reaching a puck within 0.4s includes fast closing passes.
    # Hands have to be free before the first contact is made.
    weight = min(1.0, max(0.0, (p - 0.32) * 1.95)) * min(1.0, max(0.0, (0.60 - approach) * 2.4))
    if weight == 0:
        return aim, [approach, 0.0]
    desired = old.copy()
    desired[0, 1] = 27.0 + float(v[0]) * 16.0
    desired[0, 2] = float(v[1]) * 45.0
    delta = np.clip((desired[:, 1:] - old[:, 1:]) * 0.37, -student.LIMIT[1:], student.LIMIT[1:])
    target = aim.copy()
    target[:, 1:] += weight * (old[:, 1:] + delta - target[:, 1:])
    if weight > cfg["roll"]:
        i = int(v[4:].argmax()) - 4
        target[0, 0] = old[0, 0] + max(-1, min(1, i - old[0, 0]))
    return np.clip(old + np.clip(target - old, -student.LIMIT, student.LIMIT), student.LO, student.HI), [
        approach,
        weight,
    ]


def learn(a):
    torch.manual_seed(a.seed)
    replays.ARRAYS = a.arrays
    chunks = []
    inverse = None
    if a.calibrate is not None:
        from . import elevation

        inverse = elevation.fit(a.calibrate, a.device)
    for g in range(1, 41):
        if not g % 8:
            continue
        name = f"G{g:03d}"
        if not (a.arrays / (name + ".npz")).is_file():
            raise FileNotFoundError(name)
        game = replays.load(name)
        if str(game.build) != "1572":
            raise ValueError("Unexpected training data")
        chunks.extend((x, y, np.full(len(x), g)) for x, y in human(game, inverse))
    x, y, g = [torch.as_tensor(np.concatenate(z), device=a.device) for z in zip(*chunks)]
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("Invalid replay")
    test = g % 7 == 0
    train = torch.where(~test)[0]
    print("pursuit examples", len(train), int(test.sum()), flush=True)
    mu = x[train].double().mean(0).float()
    sd = x[train].double().std(0).float().clamp_min(0.04)
    x = ((x - mu) / sd).clamp(-5, 5)
    net = Ready(x.shape[1]).to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0027, weight_decay=0.03)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0027, total_steps=a.steps, pct_start=0.1)
    for _ in range(a.steps):
        j = train[torch.randint(len(train), (1536,), device=a.device)]
        z = net(x[j])
        aim = F.smooth_l1_loss(z[:, :2], y[j, :2], beta=0.24)
        go = F.binary_cross_entropy_with_logits(z[:, 2], y[j, 2])
        roll = F.cross_entropy(z[:, 4:], y[j, 4].long())
        gap = F.smooth_l1_loss(z[:, 3], y[j, 3], beta=0.21)
        loss = aim + 0.41 * go + 0.18 * gap + 0.14 * roll
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.25)
        opt.step()
        sch.step()
    with torch.inference_mode():
        pred = net.eval()(x[test])
        take = pred[:, 2].sigmoid() < 0.2
        err = abs(pred[:, :2] - y[test, :2])
        print(
            "held games, safe decision",
            int(take.sum()),
            float(1.0 - y[test, 2][take].mean()),
            "roll",
            float((pred[:, 4:].argmax(1) == y[test, 4]).float().mean()),
            "angle mae",
            np.round(err.mean(0).cpu().numpy() * np.array([16, 45]), 2),
            flush=True,
        )
    with np.load(a.parent, allow_pickle=False) as f:
        d = dict(f)
    cfg = json.loads(d["settings"].tobytes())
    if "ready" in cfg:
        raise ValueError("Already taught")
    cfg["ready"] = dict(cfg=net.cfg, fit=len(train), steps=a.steps, roll=0.33, seed=a.seed)
    if inverse is not None:
        cfg["ready"].update(elevation=True, look=18)
    d.update(mind.arrays(net, "ready."))
    d.update(
        rdmu=mu.cpu().numpy(),
        rdsd=sd.cpu().numpy(),
        settings=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1"),
    )
    with a.dest.open("xb") as f:
        np.savez_compressed(f, **d)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("arrays", "parent", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("--calibrate", type=Path)
    p.add_argument("--seed", type=int, default=620419)
    p.add_argument("--steps", type=int, default=2320)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    learn(p.parse_args())
