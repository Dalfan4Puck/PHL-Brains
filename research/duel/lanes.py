"""Counterfactual skating decisions during pressure. Compare with the recorded route.
In the estimated rink only, script the follow-up reach to factor out the learned
wrist's dependence on the original body position. Final tests use the neural wrist.
"""

from pathlib import Path
import time
import argparse
import numpy as np
import torch
from . import actor, mind, arcs, choices
from .choices import expand

ACTIONS = actor.ACTIONS


def angle(env, ids, slot, h, old):
    x, z, vx, vz, yaw, turn = env.place[ids, :, slot][:, :6].unbind(1)
    v = env.v
    p = env.x
    dx = p[:, 0] - x + 0.076 * (v[:, 0] - vx)
    dz = p[:, 2] - z + 0.076 * (v[:, 2] - vz)
    spin = yaw + 0.074 * turn
    r = (dx * spin.cos() - dz * spin.sin()) * h + 0.50
    f = dx * spin.sin() + dz * spin.cos() - 0.30
    yaw = torch.rad2deg(torch.atan2(r, f)).clamp(-92, 92) * h
    pitch = torch.rad2deg((torch.hypot(r, f) / 2.50).clamp(0.18, 1.0).acos()).clamp(min=30)
    dest = torch.stack((pitch, yaw), 1)
    return 0.69 * dest + 0.31 * old


def gap(post):
    # Distance to the rounded wall in metres.
    x, z = post.abs().unbind(-1)
    x = x - 9
    z = z - 33
    return 13.5 - torch.maximum(x, z).clamp(max=0) - torch.hypot(x.relu(), z.relu())


def evaluate(machine, d, clock, horizon):
    device = d["x"].device
    options = torch.as_tensor(ACTIONS, device=device)
    n = len(options) + 1
    count = len(d["rig"])

    def ext(k):
        return expand(d[k], n)

    source = ext("rig")
    disk = ext("disk")
    aim = ext("aim")
    keys = ext("keys")
    machine.reset(source, disk, aim)
    ids = torch.arange(len(source), device=device)
    seat = ext("seat")
    own = seat * 5
    opp = 5 - own
    mirror = source[ids, own, 1]
    side = 1 - 2 * seat
    override = (ids % n) > 0
    move = options[ids % n - 1].clone()
    move[:, 0] *= mirror
    old = aim[ids, own]
    limit = old.new_tensor([11.5, 17.0])
    last = ext("who")
    keeping = last == 1
    has = keeping
    had = last == 2
    age = torch.where(last > 0, 4, 100)
    me = source[ids, own, 4:7:2]
    them = source[ids, opp, 4:7:2]
    net = torch.stack((torch.zeros_like(mirror), -side * 40.0), -1)
    direction = torch.nn.functional.normalize(net - them, dim=-1)
    behind = (((them - me) * direction).sum(-1) - 0.2).clamp(0, 1)
    toward = (source[ids, opp, 11:14:2] * direction).sum(-1)
    danger = behind * (0.28 + toward / 6).clamp(0.2, 1)
    contact = torch.zeros_like(has)
    scores = []
    roll = machine.ice
    for k in range(horizon):
        order = keys[:, k].clone()
        if k < 7:
            order[ids, seat, :5] = torch.where(override[:, None], move, order[ids, seat, :5])
        approach = angle(roll, ids, own, mirror, old)
        u = order[ids, seat, 6:8]
        wish = torch.lerp(u, approach, (~keeping)[:, None].float() * 0.78)
        wish = old + (wish - old).clamp(-limit, limit)
        order[ids, seat, 6:8] = wish
        old = wish
        env = machine.run(order, clock + k)
        puck = env.x[:, ::2]
        blade = (env.tip[ids, own] - env.x).norm(dim=1)
        far = (env.tip[ids, opp] - env.x).norm(dim=1)
        mine = env.touch[ids, own] > 0.003
        rival = env.touch[ids, opp] > 0.003
        other = (env.touch[:, 4] > 0.003) | (env.touch[:, 9] > 0.003)
        new = mine | rival | other
        has = torch.where(new, mine & ~(rival | other), has)
        had = torch.where(new, rival & ~(mine | other), had)
        age = torch.where(new, 0, age + arcs.TIMING[(clock + k) % 3])
        contact = contact | mine
        if (k + 1) % 3 and k != horizon - 1:
            continue
        pos = env.place[ids, :2, own]
        foe = env.place[ids, :2, opp]
        velo = env.place[ids, 2:4, own]
        opponent = env.place[ids, 2:4, opp]
        du = (velo - env.v[:, ::2]).norm(dim=1)
        dv = (opponent - env.v[:, ::2]).norm(dim=1)
        held = (age <= 30) & (env.x[:, 1] < 0.50)
        kept = held & has & (blade < 0.88) & (du < 8)
        lost = held & had & (far < 0.88) & (dv < 8)
        xy = puck - pos
        rel = xy.norm(dim=1)
        facing = env.place[ids, 4, own]
        s, c = facing.sin(), facing.cos()
        r = (xy[:, 0] * c - xy[:, 1] * s) * mirror + 0.50
        f = xy[:, 0] * s + xy[:, 1] * c - 0.30
        rad = torch.hypot(r, f)
        # A skater beside the puck and already moving with it can take a next touch.
        extra = torch.hypot((rad - 2.13).relu(), (0.36 - f).relu())
        reach = torch.exp(-extra - 0.6 * (1.20 - rad).relu())
        heading = (velo * xy).sum(-1) / rel.clamp(0.6)
        match = (opponent - velo).norm(dim=1)
        travel = ((puck - disk[:, 4:7:2]) * (-direction)).sum(-1)
        # Only clear credit for making contact on a play where the rival loses access.
        safe = (
            (far - 0.45).clamp(0, 1)
            * ~lost
            * (0.60 - 0.1 * (env.v[:, ::2] * direction).sum(-1)).clamp(0, 1)
        )
        poke = safe * contact * (0.40 + 0.5 * danger)
        # Reward denying them the middle, without just burying both skaters in the net.
        risk = (((foe - pos) * direction).sum(-1) + 0.2).clamp(0, 4)
        aim = (heading - 0.22 * match).clamp(-9, 9)
        run = 1 if k == horizon - 1 else 0.26
        time = (k + 1) / horizon
        pursuit = (
            -0.25 * extra
            + 0.40 * reach
            - 0.07 * risk
            + (0.38 + 0.9 * danger) * run * (0.15 * aim - 0.22 * extra)
        )
        body = (pos - foe).norm(dim=1)
        crash = (1.6 - body).relu()
        wall = (0.93 - gap(pos + 0.22 * velo)).clamp(0, 2.4)
        frame = torch.minimum(
            (pos + 0.19 * velo - net).norm(dim=1), (pos + 0.19 * velo + net).norm(dim=1)
        )
        barrier = 0.59 * crash + 0.78 * wall + 0.71 * (1.45 - frame).relu()
        defense = pursuit + poke + 1.56 * kept - 0.74 * lost + 0.12 * mine + 0.19 * torch.exp(-blade)
        shield = (far - 0.75).clamp(-0.6, 1.9) + 0.45 * (body - 1.9).clamp(-0.8, 1)
        forward = -(velo * direction).sum(-1)
        offense = (
            1.22 * kept
            - 1.35 * lost
            + 0.27 * shield
            + 0.27 * reach
            + 0.10 * travel
            + 0.06 * forward
            - 0.13 * extra
        )
        scores.append(
            (0.62 + 0.84 * time)
            * (torch.where(keeping, offense, defense) - barrier + 1.8 * env.goal * side)
        )
    return torch.stack(scores, -1).mean(-1).reshape(count, n)


@torch.inference_mode()
def build(args):
    t0 = time.perf_counter()
    files = sorted(args.source.glob("ice-*/link-*.npz"))
    if args.limit:
        files = files[: args.limit]
    if not files:
        raise ValueError("No captured clips")
    reader = mind.load(args.reader)
    reader[0].to(args.device)
    samples = [choices.load_batch(p, reader, args.device, args.horizon, True) for p in files]
    q = {k: np.concatenate([b[k] for b in samples]) for k in samples[0]}
    del samples
    print(len(q["x"]), flush=True)
    take = args.batch
    machine = arcs.Steps(take * (len(ACTIONS) + 1), args.device, not args.no_graph)
    out = []
    for clk in range(3):
        idx = np.flatnonzero(q["tick"] % 3 == clk)
        for i in range(0, len(idx), take):
            used = idx[i : i + take]
            pad = np.resize(used, take)
            b = {
                k: torch.as_tensor(q[k][pad], device=args.device)
                for k in ("rig", "disk", "aim", "keys", "seat", "who", "x")
            }
            score = evaluate(machine, b, clk, args.horizon)[: len(used)].cpu().numpy()
            if not np.isfinite(score).all():
                raise ValueError("Bad feet")
            out.append((used, score))
            if (len(out) - 1) % 16 == 0:
                print(clk, i, round(time.perf_counter() - t0, 1), flush=True)
    indices, reward = (np.concatenate(x) for x in zip(*out))
    keep = {k: q[k][indices] for k in ("x", "route", "who", "raw", "tick", "pred")}
    keep.update(reward=reward, options=ACTIONS)
    print(
        np.bincount(keep["who"]),
        np.bincount(reward.argmax(1)),
        round(time.perf_counter() - t0, 1),
        flush=True,
    )
    with args.dest.open("xb") as f:
        np.savez_compressed(f, **keep)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for attr in ("reader", "source", "dest"):
        p.add_argument(attr, type=Path)
    p.add_argument("--batch", type=int, default=384)
    p.add_argument("--horizon", type=int, default=21)
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--limit", type=int)
    build(p.parse_args())
