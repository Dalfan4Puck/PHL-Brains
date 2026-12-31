"""Offline teaching with a measured CTU stride and future opponent locations.

The future in a practice film supplies targets only. During a shift the
skater gets its own pose and a delayed rival, never a future frame.
"""

from pathlib import Path
import argparse
import json
import numpy as np
import torch
from . import coast, stride, mind, run

# The first row represents keeping the normal, time-varying control.
KEYS = np.array(
    [[0, 0, 0, 0, 0]]
    + [
        [turn, *v]
        for v in [(1, 1, 0, 0), (1, 0, 0, 0), (0, 0, 1, 0), (-1, 0, 0, 0)]
        for turn in (-1, 0, 1)
    ]
    + [[0, 0, 0, 0, 1]],
    "f",
)
FOLLOW = np.array([1, 2, 3, 5, 7, 8, 9, 10, 11, 12, 13])
WINDOW = 4


def sense(o, two, initial):
    """Every feature also exists when the defender is on the ice."""
    flip = np.stack([o[:, 10], np.ones_like(o[:, 10])], -1)
    feet = initial[:, :5].copy()
    feet[:, 0] *= flip[:, 0]
    p = o[:, 15:17]
    v = o[:, 19:21]
    skate = o[:, 3:5]
    body, blade, them = mind.relative(o)
    prev, tip, speed = mind.relative(two)
    goal = o[:, 33:35]

    def unit(x):
        return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(0.05)

    def norm(x):
        return np.linalg.norm(x, axis=-1, keepdims=True)

    def dot(u, w):
        return (u * w).sum(-1, keepdims=True)

    def ahead(a):
        return mind.rot(two, o, a)

    axis = unit(goal - body)
    rel = them - skate
    target = p - body
    features = [
        o[
            :,
            [
                2,
                5,
                6,
                7,
                8,
                9,
                10,
                17,
                18,
                21,
                22,
                23,
                26,
                29,
                32,
                35,
                36,
                39,
                40,
                41,
                42,
                82,
                88,
                89,
                90,
                91,
            ],
        ],
        feet,
        coast.state(o, two)[:, 3:6],
        o[:, 37:39] * flip,
        o[:, 30:32] * flip,
        goal * flip,
        p * flip,
        v * flip,
        body * flip,
        blade * flip,
        them * flip,
        skate * flip,
        (v - skate) * flip,
        (v - them) * flip,
        target * flip,
        (blade - p) * flip,
        (them - ahead(speed)) * flip,
        (v - ahead(two[:, 19:21])) * flip,
        (body - ahead(prev)) * flip,
        (p - ahead(two[:, 15:17])) * flip,
        (blade - ahead(tip)) * flip,
        o[:, 24:26] * flip,
        o[:, 27:29] * flip,
        axis * flip,
    ]
    for a in [p, body, rel, skate, them, unit(p), unit(body), unit(rel)]:
        features.extend([dot(a, axis), dot(a, np.stack([axis[:, 1], -axis[:, 0]], -1)) * flip[:, :1]])
    for dt in (0.26, 0.55, 1.05):
        q = p + (v - skate) * dt
        r = body + rel * dt
        # Keep a second projection that follows the carrier rather than
        # the rapidly oscillating instantaneous puck velocity.
        d = r + target * 0.72
        features.extend([q * flip, r * flip, d * flip, norm(q), norm(r), norm(d), dot(r, axis)])
    return np.column_stack(features).astype("f")


def gather(o, rival, d):
    """One seat per view, give longer possessions more than a single lesson."""
    owner = d["owner"]
    rows = d["row"]
    valid = d["valid"]
    good = (
        (owner == 2)
        & valid
        & (o[:, :, 9] < 0.5)
        & (o[:, :, 17] >= 2.40)
        & (o[:, :, 17] < 20)
        & (o[:, :, 82] < 22)
    )
    good &= (o[:, :, 18] < 0.55) & (o[:, :, 29] > 0.48)
    good[:, :3] = False
    # Keep a short tail after the carrier loses the puck for judging how
    # the approach ends. Stop at the end of the recording.
    good[:, -12:] = False
    good[:, :-12] &= valid[:, 12:]
    i, j = np.nonzero(good)
    if not len(i):
        return None
    t = o[i, j]
    two = o[i, j - 2]
    base = d["controls"][i, j, 1, :5]
    pose = coast.state(t, two)
    x = sense(t, two, base)
    h = t[:, 10]
    side = np.stack([h, np.ones_like(h)], -1)
    base = base.copy()
    base[:, 0] *= h
    index = j[:, None] + coast.HOPS[:WINDOW]
    limits = valid[i].sum(1) - 1
    index = np.minimum(limits[:, None], index)
    a = o[i[:, None], index]
    foe = rival[i[:, None], index]
    # Label only. Convert future positions into the current skater frame.
    disk = coast.project(t[:, None], a[:, :, 11:13]) + mind.rot(a, t[:, None], a[:, :, 15:17])
    body = coast.relative(t[:, None], foe)
    theirs = -mind.rot(foe, t[:, None], foe[:, :, 3:5])
    alive = np.cumsum(owner != 2, axis=1)
    lost = alive[i[:, None], index] - alive[i, j, None]
    valid_future = index == j[:, None] + coast.HOPS[:WINDOW]
    weight = (valid_future * np.exp(-lost / 5.0)).astype("f")
    current = coast.relative(t, rival[i, j])
    # Teacher can see the true present gap. Never an input to the student.
    scene = np.column_stack(
        [
            t[:, 33:35] * side,
            t[:, 30:32] * side,
            t[:, 36],
            t[:, 37:39] * side,
            t[:, 15:17] * side,
            current * side,
        ]
    ).astype("f")
    trajectory = np.concatenate(
        [a * side[:, None] for a in (disk, body, theirs)] + [weight[..., None]], axis=2
    )
    return x, pose, base, scene, trajectory, rows[i, 0], j


def length(x):
    return torch.linalg.vector_norm(x, dim=-1)


def dot(a, b):
    return (a * b).sum(-1)


def assess(state, scene, target):
    pos = state[..., :2]
    turn = state[..., 2]
    s, c = torch.sin(turn), torch.cos(turn)
    speed = coast.rot(s, c, state[..., 3:5])
    puck, body, opponent = target[..., :2], target[..., 2:4], target[..., 4:6]
    own_goal = scene[..., :2]
    horizon = own_goal - body
    toward = horizon / length(horizon).clamp_min(0.1)[..., None]
    rel = body - pos
    shotline = dot(rel, toward)
    danger = (dot(opponent, toward) / 6.0).clamp(0, 1)
    behind = (0.50 + shotline / 3.0).clamp(0, 1)
    across = length(rel - shotline[..., None] * toward)
    pocket = coast.rot(-s, c, puck - pos)
    right, front = pocket.unbind(-1)
    radius = torch.hypot(right + 0.5, front - 0.30)
    distance = length(puck - pos)
    directional = (0.65 + 0.55 * front).clamp(0.05, 1.0)
    reach = directional * torch.exp(-1.45 * (radius - 2.15).square())
    line = length(rel)
    # As the skater nears the puck, face it and preserve room to move
    # through the play. Discourage a body collision disguised as a check.
    close = directional / (1 + (0.54 * (distance - 2.40)).square())
    jam = (1.60 - line).clamp(0, 1.45)
    wall = scene[..., 4] - dot(scene[..., 5:7], pos)
    net = torch.minimum(length(own_goal - pos), length(scene[..., 2:4] - pos))
    obstruction = (0.95 - wall).clamp(0, 2) + (2.1 - net).clamp(0, 1.8)
    pressure = 1.72 * reach + 0.72 * close
    run = dot(speed, toward).clamp(-8, 9) / 8
    gap = (distance - 2.55).clamp(0.0, 20)
    guard = (1.0 - behind) * torch.exp(-0.085 * across.square())
    value = pressure - 0.22 * gap - 0.63 * jam - 1.45 * obstruction
    value += danger * (0.52 * guard - 0.65 * behind + 0.45 * run * behind)
    value += 0.13 * length(speed).clamp_max(9) / 9
    return torch.stack([value, reach, behind * danger, jam, obstruction, gap, guard, run], -1)


@torch.no_grad()
def options(net, initial, base, scene, future, grade=assess):
    a = torch.as_tensor(KEYS, device=initial.device)
    n = len(base)
    first = a[None].expand(n, -1, -1).clone()
    first[:, 0] = base

    def advance(old, choices):
        return coast.move(net, old, choices[..., None, :].expand(*choices.shape[:-1], 4, 5))

    next_state = advance(initial[:, None].expand(-1, len(a), -1), first)
    start = grade(next_state, scene[:, None], future[:, None, 0])
    runner = a[FOLLOW]
    m = len(runner)
    h = next_state[:, :, None].expand(-1, -1, m, -1)
    run = runner[None, None].expand(n, len(a), -1, -1)
    # Compare different continuations after each possible first action. The
    # live player recomputes its move. No second action is scripted.
    total = start[:, :, None, :] * future[:, None, None, 0, -1:]
    for j in range(1, WINDOW):
        h = advance(h, run)
        s = grade(h, scene[:, None, None], future[:, None, None, j])
        w = future[:, None, None, j, -1:] * (0.97**j)
        total = total + s * w
    denom = sum(future[:, None, None, j, -1:] * (0.97**j) for j in range(WINDOW))
    total = total / denom.clamp_min(0.1)
    weights = torch.softmax((total[..., 0] - total[..., 0].amax(2, keepdim=True)) / 0.085, dim=2)
    return (total * weights[..., None]).sum(2), denom[:, 0, 0, 0]


def labels(args):
    model = stride.read(args.model, args.device)
    grade = assess
    recovery = getattr(args, "recovery", None)
    if recovery is not None:
        from . import future

        grade = future.valuation(future.load(recovery, args.device))
    table = []
    for o, rival, d in coast.blocks(args.inputs):
        result = gather(o, rival, d)
        if result:
            table.append(result)
    x, state, base, scene, trajectory, game, tick = [np.concatenate(rows) for rows in zip(*table)]
    if not all(np.isfinite(t).all() for t in (x, state, base, scene, trajectory)):
        raise ValueError("Nonfinite practice")
    print("possessions", len(game), "feature width", x.shape[-1], flush=True)
    collected = []
    for offset in range(0, len(x), 768):
        args0 = [
            torch.from_numpy(t[offset : offset + 768]).to(args.device)
            for t in (state, base, scene, trajectory)
        ]
        m, w = options(model, *args0, grade=grade)
        collected.append((m.cpu().numpy(), w.cpu().numpy()))
        if offset % (768 * 40) == 0:
            print(offset, flush=True)
    y, weight = [np.concatenate(rows) for rows in zip(*collected)]
    # Need some actual continuation beyond the first decision.
    use = weight > 0.78
    if not np.isfinite(y).all():
        raise ValueError("Unstable forecast")
    info = {
        "stride": run.digest(args.model),
        "games": list(map(int, np.unique(game))),
        "raw": len(x),
        "usable": int(use.sum()),
        "horizon": WINDOW,
        "dt": coast.DT,
    }
    if recovery is not None:
        info["recovery"] = run.digest(recovery)
    with args.dest.open("xb") as f:
        np.savez_compressed(
            f,
            info=np.frombuffer(json.dumps(info, sort_keys=True).encode(), "u1"),
            x=x[use],
            options=KEYS,
            base=base[use],
            game=game[use],
            tick=tick[use],
            future=trajectory[use],
            weight=weight[use],
            outcomes=y[use],
        )
    print(
        "usable",
        int(use.sum()),
        "mean best change",
        round(float((y[use, :, 0].max(1) - y[use, 0, 0]).mean()), 4),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--recovery", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    labels(p.parse_args())
