"""Rank skating options while both wrists react in an estimated rink.
These labels are never used to score the actual 1v1s.
"""

import argparse
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from . import mind, arcs, choices, court
from .lanes import ACTIONS, gap
from .choices import expand


def observe(ice, indices, slots, opp, hand):
    frame = ice.place
    p = frame[indices, :2, slots]
    a = -frame[indices, 4, slots].sin()
    b = frame[indices, 4, slots].cos()

    def see(t):
        return court.local(t, a, b, hand)

    common = court.geometry(
        see(frame[indices, 2:4, slots]),
        see(ice.x[indices, ::2] - p),
        see(ice.v[indices, ::2]),
        see(ice.tip[indices, slots, ::2] - p),
        see(ice.speed[indices, slots, ::2]),
        see(frame[indices, :2, opp] - p),
        see(ice.tip[indices, opp, ::2] - p),
        see(frame[indices, 2:4, opp]),
        hand,
    )
    alt = torch.stack((ice.x[indices, 1], ice.v[indices, 1], ice.tip[indices, slots, 1]), 1)
    return common, alt


def shield_line(pos, puck, foe):
    """+1 when the body lies between opponent and puck, -1 when both are on the same side."""
    return (F.normalize(puck - pos, dim=-1, eps=0.5) * F.normalize(pos - foe, dim=-1, eps=0.6)).sum(-1)


def future(ice, ids, own, opp, hand, side, angles, keys, judge):
    common, height = observe(ice, ids, own, opp, hand)
    frame = ice.place
    p = frame[ids, :2, own]
    target = torch.stack((torch.zeros_like(hand), side * 40.25924), 1)
    a = -frame[ids, 4, own].sin()
    b = frame[ids, 4, own].cos()
    direct = court.local(F.normalize(target - p, dim=-1), a, b, hand)
    centre = torch.stack((p[:, 0].clamp(-9, 9), p[:, 1].clamp(-33, 33)), 1)
    offset = p - centre
    orient = torch.where(
        (p[:, 0].abs() - 9 > p[:, 1].abs() - 33)[:, None],
        torch.stack([p[:, 0].sign(), torch.zeros_like(hand)], 1),
        torch.stack([torch.zeros_like(hand), p[:, 1].sign()], 1),
    )
    wall = torch.where((offset.norm(dim=1) > 0.01)[:, None], F.normalize(offset, dim=1), orient)
    away = court.local(wall, a, b, hand)
    x = court.play_features(
        common, angles, direct, away, gap(p), height, ice.bar[ids, own], keys[:, 1:5]
    )
    pred = judge(x).sigmoid()
    keep, lost, fast, good, tie, free, stop, _, run, durable, transfer, pinned, _, _, rolling = (
        pred.unbind(1)
    )
    return (
        1.06 * keep
        - 0.92 * lost
        + 0.65 * fast
        + 0.26 * good
        - 0.24 * tie
        + 0.57 * free
        - 0.32 * stop
        - 0.24 * run
        + 0.66 * durable
        - 0.48 * transfer
        - 0.35 * pinned
        + 0.21 * rolling
    )


def evaluate(machine, d, clock, horizon, hands, judge, touch=None):
    device = d["x"].device
    options = torch.as_tensor(ACTIONS if touch is None else touch, device=device)
    n = len(options) + int(touch is None)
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
    net = torch.stack((torch.zeros_like(mirror), -side * 40.25924), -1)
    if touch is None:
        move = options[ids % n - 1].clone()
        move[:, 0] *= mirror
    else:
        move = options[ids % n]
        errors, ownership = [], []
        prior_depth = (disk[:, 4:7:2] - net).norm(dim=-1)
        hit_in_control = torch.zeros_like(override)
        exposed = torch.zeros_like(override)
        reacted = torch.zeros_like(override)
        joined = torch.zeros_like(override)
        last_mine = torch.zeros_like(override)
    all_ids = ids.repeat_interleave(2)
    slots = (torch.arange(len(all_ids), device=device) % 2) * 5
    hand = source[all_ids, slots, 1]
    sign = torch.stack([torch.ones_like(hand), hand], 1)
    old = aim[all_ids, slots] * sign
    last_delta = torch.zeros_like(old)
    roll = source[all_ids, slots, 35] * hand
    limit = old.new_tensor([11.5, 17.0])
    lo = old.new_tensor([-25.0, -92.5])
    hi = old.new_tensor([80.0, 92.5])
    scale = old.new_tensor([10.0, 15.0])
    last = ext("who")
    keeping = last == 1
    has = keeping
    had = last == 2
    age = torch.where(last > 0, 4, 100)
    me = source[ids, own, 4:7:2]
    them = source[ids, opp, 4:7:2]
    direction = F.normalize(net - them, dim=-1)
    behind = (((them - me) * direction).sum(-1) - 0.2).clamp(0, 1)
    toward = (source[ids, opp, 11:14:2] * direction).sum(-1)
    danger = behind * (0.28 + toward / 6).clamp(0.2, 1)
    contact = torch.zeros_like(has)
    sums = torch.zeros_like(mirror)
    live = torch.ones_like(mirror)
    weight = torch.zeros_like(mirror)
    env = machine.ice
    for k in range(horizon):
        order = keys[:, k].clone()
        if touch is None and k < 8:
            order[ids, seat, :5] = torch.where(override[:, None], move, order[ids, seat, :5])
        common, alt = observe(env, all_ids, slots, 5 - slots, hand)
        feet = order[:, :, :5].reshape(-1, 5).clone()
        feet[:, 0] *= hand
        x = court.hand_features(
            common, old, last_delta, feet, alt, roll, env.place[all_ids, 5, slots] * hand
        )
        delta = hands(x) * scale
        # Retain the exact original steering of both wrists on the reference.
        # Change only the component predicted to depend on a different route.
        original = order[:, :, 6:8].reshape(-1, 2) * sign
        anchor = delta.reshape(-1, n, 2, 2)[:, :1].expand(-1, n, -1, -1).reshape(-1, 2)
        correction = (delta - anchor).clamp(-limit, limit)
        origin = old.reshape(-1, n, 2, 2)[:, :1].expand(-1, n, -1, -1).reshape(-1, 2)
        desired = original + 0.94 * correction + 0.81 * (old - origin)
        if touch is not None:
            # In a contested play the opponent sees our pose with a delay.
            # Let our own wrist respond immediately, the other after 100 ms.
            # The measured puck itself is visible to both skaters.
            if k < 3:
                desired[ids * 2 + 1 - seat] = original[ids * 2 + 1 - seat]
                desired[ids * 2 + seat] += move * (0.78, 1.0, 0.56)[k]
        angles = torch.clamp(old + (desired - old).clamp(-limit, limit), lo, hi)
        last_delta = angles - old
        old = angles
        order[:, :, 6:8] = (angles * sign).reshape(-1, 2, 2)
        roll = order[:, :, 5].reshape(-1) * hand
        env = machine.run(order, clock + k)
        puck = env.x[:, ::2]
        blade = (env.tip[ids, own] - env.x).norm(dim=1)
        far = (env.tip[ids, opp] - env.x).norm(dim=1)
        ours = env.touch[ids, own] > 0.003
        theirs = env.touch[ids, opp] > 0.003
        other = (env.touch[:, 4] > 0.003) | (env.touch[:, 9] > 0.003)
        new = ours | theirs | other
        if touch is not None:
            hit_in_control |= had & ours & ~other
            exposed |= theirs
            reacted |= last_mine & ~ours
            joined |= reacted & ours & ~theirs
            last_mine = ours
        has = torch.where(new, ours & ~(theirs | other), has)
        had = torch.where(new, theirs & ~(ours | other), had)
        age = torch.where(new, 0, age + arcs.TIMING[(clock + k) % 3])
        contact = contact | ours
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
        if touch is not None:
            errors.append((env.x[::n] - d["truthX"][:, k]).norm(dim=-1))
            ownership.append((kept.long() + 2 * lost.long())[::n])
        body = (pos - foe).norm(dim=1)
        wall = (0.95 - gap(pos + 0.215 * velo)).clamp(0, 2.7)
        frame = torch.minimum(
            (pos + 0.22 * velo - net).norm(dim=1), (pos + 0.22 * velo + net).norm(dim=1)
        )
        obstacle = 1.7 * (1.59 - body).relu() + 1.3 * wall + 0.8 * (1.59 - frame).relu()
        forward = -(velo * direction).sum(-1)
        distance = (pos - puck).norm(dim=-1)
        movement = (velo.norm(dim=-1) / 6.0).clamp(0, 1.3)
        away = (far - 0.60).clamp(-0.60, 1.65)
        safe = ((env.v[:, ::2] * direction).sum(-1) <= 0) & (far > 1.4)
        recovery = (contact & safe & ~lost) * (0.41 + 0.55 * danger)
        grip = (
            1.5 * kept
            - 1.1 * lost
            + 0.27 * torch.exp(-2 * blade)
            - 0.31 * torch.exp(-2 * far)
            + 0.44 * kept * movement
        )
        body_block = shield_line(pos, puck, foe)
        # Use the body as a shield. Reward keeping the skating lane and
        # creating separation from the defender's blade with control.
        offense = (
            0.32 * away + 0.31 * body_block.clamp(-0.8, 0.8) + 0.14 * (body - 2).clamp(-1.0, 1.7)
        ) * kept
        offense = offense + 0.055 * forward + 0.13 * movement - 0.20 * (distance - 2.35).relu()
        cover = ((foe - pos) * direction).sum(-1).clamp(-0.4, 3.0)
        toward = ((puck - pos) * velo).sum(-1) / distance.clamp(0.55)
        defense = (
            recovery + 0.12 * ours - 0.41 * (distance - 2.26).relu() + 0.059 * toward - 0.155 * cover
        )
        value = grip + torch.where(keeping, offense, defense) - obstacle + 2.8 * env.goal * side
        if touch is not None:
            # Separate the puck with speed and a second play available.
            # A sweep into open ice is useful after the opponent has beaten us.
            # Losing the puck for no return is never a successful protection.
            net_dist = (puck - net).norm(dim=1)
            to_net = F.normalize(net - puck, dim=1)
            away_speed = -(env.v[:, ::2] * to_net).sum(1)
            clear = (
                hit_in_control & ~lost & (far > 1.4) & (net_dist >= prior_depth) & (away_speed >= 0.0)
            )
            lane = (far - 0.55).clamp(-0.55, 1.3)
            free = kept * (0.46 * lane + 0.32 * body_block + 0.26 * joined + 0.18 * movement)
            slip = kept * (du - 3.3).clamp(0.0, 4.0)
            shield = free - 1.45 * exposed - 0.24 * slip - 0.14 * last_mine
            relief = 1.45 * hit_in_control + 0.56 * joined * kept + (1.28 + 1.9 * danger) * clear
            relief = relief - 1.7 * lost - 0.25 * danger * lost
            value = value + torch.where(keeping, shield, relief)
        w = 0.44 + 0.88 * (k + 1) / horizon
        if k + 1 == horizon:
            v = future(
                env,
                ids,
                own,
                opp,
                mirror,
                side,
                old.reshape(-1, 2, 2)[ids, seat],
                order[ids, seat],
                judge,
            )
            value = value + 2.25 * v
        sums = sums + live * w * value
        weight = weight + live * w
        live = live * (env.goal == 0)
    result = (sums / weight.clamp_min(0.10)).reshape(count, n)
    if touch is not None:
        return result, torch.stack(errors, 1), torch.stack(ownership, 1)
    return result


@torch.inference_mode()
def build(args):
    torch.set_num_threads(1)
    with np.load(args.court, allow_pickle=False) as z:
        hands = court.read(z, "hands", args.device)
        judge = court.read(z, "future", args.device)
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
            score = evaluate(machine, b, clk, args.horizon, hands, judge)[: len(used)].cpu().numpy()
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
    for attr in ("reader", "court", "source", "dest"):
        p.add_argument(attr, type=Path)
    p.add_argument("--batch", type=int, default=384)
    p.add_argument("--horizon", type=int, default=15)
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--limit", type=int)
    build(p.parse_args())
