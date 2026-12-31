"""Short-horizon practice models, used inside estimated rink training only.
The wrist approximation reacts to changed skating lines. A separate network
estimates the next playable touch and the value of exiting a contest.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import mind, data


def local(v, a, b, hand):
    x, z = v.unbind(-1)
    return torch.stack([(b * x + a * z) * hand, b * z - a * x], -1)


def geometry(velocity, puck, motion, blade, tip_speed, body, stick, their, hand):
    def norm(x):
        return x.norm(dim=-1, keepdim=True)

    def close(x):
        return x.clamp(-7, 7)

    gap = puck - blade
    speed = motion - velocity
    entries = [
        velocity,
        close(puck),
        motion,
        blade,
        tip_speed.clamp(-18, 18),
        close(body),
        close(stick),
        their,
        hand[:, None],
        close(gap),
        close(motion - tip_speed),
        close(stick - puck),
        close(body - puck),
        close(their - velocity),
        close(blade - stick),
        close(gap + 0.075 * (motion - tip_speed)),
    ]
    for dt in [0.0, 0.08, 0.18]:
        u = puck + dt * speed
        x, z = u[:, 0] + 0.50, u[:, 1] - 0.30
        radial = (x * x + z * z + 1.0e-6).sqrt()
        angle = torch.atan2(x, z)
        pitch = torch.acos((radial / 2.50).clamp(0.08, 1.0))
        extra = (radial - 2.19).relu() + (0.12 - z).relu()
        enemy = stick + dt * (their - velocity)
        entries.extend(
            [
                torch.stack((radial.clamp(max=5), angle, pitch, extra.clamp(max=3)), 1),
                close(u - blade),
                close(u - enemy),
                norm(u - enemy).clamp(max=6),
                norm(body + dt * (their - velocity)).clamp(max=8),
            ]
        )
    for x in [gap, body, stick - puck, puck, blade - stick]:
        r = norm(x)
        entries.extend([r.clamp(max=8), torch.exp(-r), torch.exp(-4 * r)])
    return torch.cat(entries, -1)


def hand_features(common, pitch_yaw, last, foot, altitude, spin, turn):
    return torch.cat((common, pitch_yaw, last, foot, altitude, spin[:, None], turn[:, None]), 1)


def play_features(common, pitch_yaw, direction, wall, clearance, speed, bar, pose):
    return torch.cat(
        (common, pitch_yaw, direction, wall, clearance[:, None].clamp(-2, 6), speed, bar[:, None], pose),
        1,
    )


class Model(nn.Module):
    def __init__(self, inputs, outputs, width=128):
        super().__init__()
        self.cfg = dict(inputs=inputs, outputs=outputs, width=width)
        self.layers = nn.Sequential(
            nn.Linear(inputs, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, outputs),
        )

    def forward(self, x):
        return self.layers(x)


def windows(d, dev):
    def t(x):
        return torch.as_tensor(x, dtype=torch.float32, device=dev)

    o = t(data.expand(d["view"]))
    flags = d["valid"]
    n = np.arange(o.shape[1])[None, :]
    present = flags & (n > 1) & (d["row"][:, 0, None] % 8 != 0)
    if not np.isin(d["row"][:, 0], range(1, 41)).all() or (len(present) % 2 != 0):
        raise ValueError("Training only")
    valid = torch.as_tensor(present, device=dev) & (o[:, :, 17] < 9) & (o[:, :, 82] < 12)
    i, j = torch.where(valid)
    u = t(d["controls"][:, :, 1])
    q = o[i, j]
    rival = o[i ^ 1, j]
    cmd = u[i, j]
    previous = u[i, j - 1]
    old = u[i, j - 2]
    h = q[:, 10]
    sign = torch.stack([h, torch.ones_like(h)], 1)
    turn = o[i, j - 1, 13] * q[:, 14] - o[i, j - 1, 14] * q[:, 13]

    def relative(idx):
        return q[:, idx : idx + 2] * sign

    def other(idx):
        a = rival[:, 13]
        b = rival[:, 14]
        x, z = rival[:, idx : idx + 2].unbind(1)
        return -torch.stack((b * x - a * z, a * x + b * z), 1)

    def rotate(z):
        return local(z, q[:, 13], q[:, 14], h)

    opponent = -rival[:, 11:13] - q[:, 11:13]
    body = rotate(opponent)
    # The two exact seats are available to this training judge but not to the playing skater.
    common = geometry(
        relative(3),
        relative(15),
        relative(19),
        relative(24),
        relative(27),
        body,
        rotate(opponent + other(24)),
        rotate(other(3)),
        h,
    )
    foot = cmd[:, :5].clone()
    foot[:, 0] *= h
    old_angles = previous[:, 6:8] * sign.flip(1)
    last = (previous[:, 6:8] - old[:, 6:8]) * sign.flip(1)
    alt = q[:, [18, 21, 26]]
    order = hand_features(common, old_angles, last, foot, alt, previous[:, 5] * h, 30 * turn * h)
    position = play_features(
        common,
        old_angles,
        F.normalize(relative(30)),
        relative(37),
        q[:, 36],
        alt,
        q[:, 5],
        previous[:, [1, 2, 3, 4]],
    )
    scale = t([10.0, 15.0])
    target = (cmd[:, 6:8] - previous[:, 6:8]) * sign.flip(1) / scale
    # Rewards on the next 0.7 seconds. A spill recovered while still moving
    # scores higher than dislodging the puck but staying pinned to the boards.
    owner = t(d["owner"])
    touch = t(d["touch"][:, :, 1])
    dt = torch.arange(1, 22, device=dev)
    ix = (j[:, None] + dt).clamp_max(o.shape[1] - 1)
    rows = i[:, None]
    labels = owner[rows, ix]
    a = o[rows, ix]
    b = o[rows ^ 1, ix]
    good = labels == 1
    bad = labels == 2
    tap = touch[rows, ix] > 0.5
    contest = touch[rows ^ 1, ix] > 0.5
    ready = good & (a[:, :, 2] >= 4.0)
    stagnant = (a[:, :, 36] < 0.8) | (a[:, :, 2] < 1.2)
    free = b[:, :, 29] > 1.4
    toward = a[:, :, 33:35] - a[:, :, 15:17]
    safe = (a[:, :, 19:21] * toward).sum(-1) <= 0

    def mean(val):
        return val.float().mean(1)

    answer = torch.stack(
        [
            mean(good),
            mean(bad),
            mean(ready),
            mean(tap & good & ~contest),
            mean(tap & contest),
            mean(ready & free),
            mean(stagnant),
            mean(free & ~bad & safe),
            mean(bad & (b[:, :, 2] > 4)),
            good[:, 3:18].all(1).float(),
            bad[:, 3:18].all(1).float(),
            (good & tap)[:, 3:18].all(1).float(),
            mean(tap),
            mean(contest),
            mean(ready & (a[:, :, 4] > 3.5)),
        ],
        1,
    )
    alive = torch.as_tensor(flags.sum(-1), device=dev)[i] > j + 21
    games = torch.as_tensor(d["row"][:, 0], device=dev)[i]
    return order, target, position, answer, games, alive


def learn(x, y, g, a, mode):
    train = torch.where(g % 7 != 0)[0]
    valid = torch.where(g % 7 == 0)[0]
    mu = x[train].mean(0)
    sd = x[train].std(0).clamp_min(0.04)
    x = ((x - mu) / sd).clamp(-6, 6)
    model = Model(x.shape[-1], y.shape[-1]).to(a.device)
    loss = (
        (lambda x, y: F.smooth_l1_loss(x, y, beta=0.12))
        if mode == "hands"
        else F.binary_cross_entropy_with_logits
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.035)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.002, pct_start=0.12, total_steps=a.steps)
    best = 1e6
    print(mode, len(train), len(valid), flush=True)
    for step in range(a.steps):
        ids = train[torch.randint(len(train), (1536,), device=x.device)]
        opt.zero_grad(set_to_none=True)
        cost = loss(model(x[ids]), y[ids])
        cost.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % 300 == 0 or step + 1 == a.steps:
            with torch.no_grad():
                val = model(x[valid])
                err = float(loss(val, y[valid]))
                if err < best:
                    info = dict(cfg=model.cfg, n=len(train), step=step + 1, err=err)
                    saved = {k: v.copy() for k, v in mind.arrays(model, mode + ".").items()}
                    best = err
                    pred = val if mode == "hands" else val.sigmoid()
                    mae = (pred - y[valid]).abs().mean(0)
    saved.update({mode + "mu": mu.cpu().numpy(), mode + "sd": sd.cpu().numpy()})
    print(info, mae[:5].cpu().numpy().round(4), flush=True)
    return saved, info


def fit(a):
    torch.manual_seed(a.seed)
    started = perf_counter()
    if a.device == "cuda":
        torch.set_float32_matmul_precision("high")
    q = []
    for p in a.files:
        with np.load(p, allow_pickle=False) as z:
            d = dict(z)
            for j in range(0, len(d["row"]), 384):
                q.append(windows({k: v[j : j + 384] for k, v in d.items()}, a.device))
    arm, cmd, place, score, games, valid = [torch.cat(y) for y in zip(*q)]
    hints, first = learn(arm, cmd, games, a, "hands")
    values, second = learn(place[valid], score[valid], games[valid], a, "future")
    print("seconds", round(perf_counter() - started, 2), flush=True)
    spec = dict(hands=first, future=second, seed=a.seed)
    with a.dest.open("xb") as f:
        np.savez_compressed(f, **hints, **values, meta=np.frombuffer(json.dumps(spec).encode(), "u1"))


def read(f, mode, dev):
    cfg = json.loads(f["meta"].tobytes())[mode]["cfg"]
    model = Model(**cfg)
    model.load_state_dict({k: torch.from_numpy(f[mode + "." + k]) for k in model.state_dict()})
    mu, sd = [torch.as_tensor(f[mode + k], device=dev) for k in ("mu", "sd")]
    model.eval().to(dev)
    return lambda x: model(((x - mu) / sd).clamp(-6, 6))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--seed", type=int, default=82221)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=2400)
    fit(p.parse_args())
