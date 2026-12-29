"""Train a small forward to skate into reach of a moving puck.

The trained model sees only the public sensors. The position and velocity
forecast used here is discarded after fitting. Live matches use CTU physics.
"""

import math
import time
from argparse import ArgumentParser
from pathlib import Path

import torch
from torch import nn

from . import entry
from .model import fit, net

RATIO = torch.tensor([3.0, 6.0, 2.0, 1.0, 1.0, 1.0, 1.0])


def norm(x):
    return (x.square().sum(1, keepdim=True) + 0.0001).sqrt()


def uniform(n, l=0.0, h=1.0):
    return torch.rand(n, 1) * (h - l) + l


def tiles(n, broad=1.0):
    a = uniform(n, -1.0, 1.0) * torch.where(
        uniform(n) < 0.4, torch.pi * broad + 0.001, uniform(n, 0.12, 1.2)
    )
    dis = torch.where(uniform(n) < 0.6, uniform(n, 0.7, 6.5), uniform(n, 4, 16))
    p = torch.cat([a.sin() * dis, a.cos() * dis], 1)
    ang = uniform(n, -math.pi, math.pi)
    vel = torch.cat((ang.sin(), ang.cos()), 1) * uniform(n, 0.0, 2.0 + 5 * broad) * uniform(n)
    vel = torch.where(uniform(n) < 0.3, vel * 0.09, vel)
    # Start from both full-speed and already braking approaches.
    vr = torch.randn(n, 1) * torch.where(uniform(n) < 0.1, 1.25, 0.12)
    vf = uniform(n, -2.5, 8.3)
    w = uniform(n, -1.85, 1.85)
    stamina = uniform(n, 0.08, 1)
    flags = (torch.rand(n, 3) < torch.tensor([0.36, 0.06, 0.15])).float()
    state = torch.cat((vr, vf, w, stamina, flags), 1)
    return p, vel, state


def feat(p, v, s):
    # Local axes are canonical right for the stick hand and forward.
    t = p + torch.tensor([0.43, -0.25])
    dist = norm(p).clamp_min(0.1)
    dir = p / dist
    speed = s[:, :2]
    closing = (dir * (speed - v)).sum(1, keepdim=True)
    near = dist - 1.78
    return torch.cat(
        (
            p / 7,
            dir,
            dist / 9,
            near.clamp(-2.0, 3.0) / 2,
            torch.atan2(t[:, :1], t[:, 1:]) / 1.6,
            s[:, :3] / RATIO[:3],
            v / 6,
            closing / 6,
            (speed - v) / 6,
            s[:, 3:],
        ),
        1,
    )


WIDTH = 19


def act(raw, h):
    # Smooth gradients and discretized buttons at play time.
    z = raw[:, :2]
    steer = torch.sigmoid(4 * (z - 0.5)) - torch.sigmoid(-4 * (z + 0.5))
    soft = torch.cat((steer, torch.sigmoid(raw[:, 2:] * 2.5)), 1)
    hard = torch.cat((z.round().clamp(-1.0, 1.0), (raw[:, 2:] >= 0).float()), 1)
    return soft + h * (hard - soft).detach()


def rotate2(x, sn, cs):
    r, f = x[:, :1], x[:, 1:]
    return torch.cat([r * cs - f * sn, f * cs + r * sn], 1)


def step(plant, p, v, s, u):
    delta = plant(torch.cat((s / RATIO, u), 1)) * torch.tensor([1.0, 0.5, 0.5])
    updated = s[:, :3] + delta
    vr = updated[:, 0:1].clamp(-5, 5)
    vf = updated[:, 1:2].clamp(-5.3, 8.75)
    w = updated[:, 2:3].clamp(-3.2, 3.2)
    q = torch.cat((vr, vf), 1)
    angle = 0.045 * s[:, 2:3] + 0.055 * w
    sn, cs = angle.sin(), angle.cos()
    vel = rotate2(v, sn, cs) * 0.97
    pos = rotate2(p + 0.0985 * v - 0.045 * s[:, :2], sn, cs) - 0.055 * q
    stamina = (s[:, 3:4] + 0.015 - 0.053 * u[:, 2:3]).clamp(0.0, 1.0)
    return pos, vel, torch.cat((q, w, stamina, u[:, 2:]), 1)


def boot(n):
    p, v, s = tiles(n)
    # Approximate turn and braking timing to initialize the optimizer.
    d = norm(p)
    dp = p + 0.28 * (v - 0.55 * s[:, :2]) + torch.tensor([0.38, -0.13])
    bearing = torch.atan2(dp[:, :1], dp[:, 1:])
    turn = (3.4 * bearing - 0.88 * s[:, 2:3]).clamp(-1.0, 1.0)
    stop = d - 1.65
    target = ((stop.abs() * 8 + 0.5).sqrt() * stop.sign() + v[:, 1:2]).clamp(-2.5, 8.5)
    speed = s[:, 1:2]
    target = torch.where(bearing.abs() > 1.0, torch.zeros_like(target), target)
    u = (target - speed).clamp(-1.0, 1.0)
    sprint = (target - speed > 1.5) & (bearing.abs() < 0.7) & (d > 4.0)
    pivot = (bearing.abs() > 1.7) & (speed.abs() < 2.0)
    brake = (speed > 2.3) & (target < speed - 1.0)
    return feat(p, v, s), torch.cat(
        (turn, u, 2 * sprint.float() - 1, 2 * pivot.float() - 1, 2 * brake.float() - 1), 1
    )


def roll(actor, plant, steps, num, h, wide):
    p, v, s = tiles(num, wide)
    live = torch.ones(num, 1)
    loss = 0
    success = torch.zeros_like(live)
    prev = None
    for i in range(steps):
        z = actor(feat(p, v, s))
        u = act(z, h)
        p, v, s = step(plant, p, v, s, u)
        d = norm(p)
        pocket = p + torch.tensor([0.34, -1.72])
        diff = norm(pocket)
        rel = s[:, :2] - v
        relative = norm(rel)
        pace = norm(rel - torch.tensor([0.0, 1.45]))
        local = torch.exp(-diff * 0.78)
        align = pocket[:, 0:1].abs() + (0.4 - p[:, 1:]).relu()
        # Reward the first reach with a low, controllable relative speed.
        reach = torch.exp(-1.7 * diff**2 - 0.078 * pace.square() - 0.14 * s[:, 2:3].square())
        hit = (diff < 0.72) & (relative < 4.5) & (s[:, 2:3].abs() < 1.55)
        success = torch.maximum(success, hit.float())
        # Keep credit for reaching early. Dampen grazing an unreachable point behind the player.
        cost = 0.20 * diff.clamp(max=14) + 0.12 * align.clamp(max=5) + 0.18 * (d - 0.3).clamp(0, 4)
        cost += local * (0.075 * pace.square() + 0.18 * s[:, 2:3].square()) - 0.8 * local - 3.1 * reach
        cost += 0.015 * u[:, [2, 3, 4]].sum(1, keepdim=True) + 0.002 * z.square().sum(1, keepdim=True)
        if prev is not None:
            cost += 0.012 * (u - prev).square().sum(1, keepdim=True)
        loss = loss + live * cost
        prev = u
        live = live * (1.0 - 0.74 * hit.detach().float())
    return (loss / steps).mean(), success.mean()


def train(source, folder, steps=300, seed=32):
    epochs = 1400  # fixed annealing horizon used for the two early checkpoints
    torch.manual_seed(seed)
    # Use identical initialization order for different motion fits.
    plant = net(12, 48, 3, 3)
    plant.load_state_dict(source.state_dict())
    plant.requires_grad_(False).eval()
    actor = net(WIDTH, 32, 5)
    opt = torch.optim.AdamW(actor.parameters(), lr=0.005, weight_decay=0.0004)
    for i in range(380):
        x, t = boot(800)
        pred = actor(x)
        loss = ((pred - t).square() * torch.tensor([2.0, 1.0, 0.35, 0.3, 0.3])).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    opt.param_groups[0]["lr"] = 0.0018
    tic = time.perf_counter()
    for i in range(steps + 1):
        stage = i / epochs
        h = 0.50 + 0.5 * min(1, stage * 2)
        opt.param_groups[0]["lr"] = 0.00009 + 0.0017 * min(1, 1.65 * (1.0 - stage))
        if i % 100 == 0 or i == steps:
            with torch.no_grad(), torch.random.fork_rng(devices=[]):
                torch.manual_seed(456)
                test, hit = roll(actor, plant, 32, 1500, 1.0, 1.0)
                print(
                    "step",
                    i,
                    "seconds",
                    round(time.perf_counter() - tic, 1),
                    "loss",
                    round(float(test), 3),
                    "simulated reach",
                    round(float(hit), 3),
                    flush=True,
                )
            if i == 100:
                entry.write(entry.ready(actor), folder)
            if i == 300:
                entry.write(entry.make(actor), folder)
            if i == steps and i not in (100, 300):
                entry.write(entry.make(actor, name=f"Step{i}"), folder)
        if i == steps:
            break
        value, hit = roll(actor, plant, 17 if stage < 0.18 else 27, 384, h, 0.7 + 0.3 * min(1, stage * 4))
        opt.zero_grad(set_to_none=True)
        value.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 1.25)
        opt.step()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New output directory for the JSON entries")
    parser.add_argument("--steps", type=int, default=300, help="Gather at 100, Glide at 300, maximum 1400")
    parser.add_argument("--seed", type=int, default=32)
    parser.add_argument("--data", type=Path, help="Optional locally measured fit.csv.gz and check.csv.gz")
    a = parser.parse_args()
    if not 1 <= a.steps <= 1400:
        parser.error("Use 1 to 1400 steps")
    if a.out.exists():
        parser.error("Choose a new output folder")
    torch.set_num_threads(1)
    m = fit(a.data)
    a.out.mkdir(parents=True, exist_ok=False)
    train(m, a.out, a.steps, a.seed)


if __name__ == "__main__":
    main()
