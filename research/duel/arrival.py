"""Bring the hands into position for a loose puck or a challenge, using PHL movement."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from research import replays
from research.mentor import student
from . import elevation, mind, pace, pool, ready, run


VERSION = "approach-grip-1"
# Predict the average pose three through five decisions into the future.
OFFSETS = np.array([0, -1, -3, 3, 4, 5])
SCALE = np.array([0.42, 0.42, 0.23, 18.0, 35.0], "f")
WIDTH = 144


def inputs(hand, disk, pvel, height, body, tip, bvel, level, roll, history):
    """The same current and past blade path in both data sources."""
    hand = np.asarray(hand).astype("f")
    n = len(hand)
    mirror = student.flip(hand)
    if not (history.shape == (n, 2, 3) and tip.shape == (n, 2) and np.isin(hand, [-1.0, 1.0]).all()):
        raise ValueError("Missing blade history")
    old = ready.features(hand, disk, pvel, height, body, tip, bvel, level, roll)
    local = mirror[:, :2]
    position = np.column_stack([tip * local, level])
    axes = np.column_stack([local, np.ones(n, "f")])
    rate = (position[:, None] - history * axes[:, None]) * np.asarray([30.0, 10.0], "f")[None, :, None]
    toward = disk - tip
    slip = pvel - body
    return np.column_stack(
        [
            old,
            rate.reshape(n, 6).clip(-20, 20),
            (rate[:, 0] - rate[:, 1]).clip(-15, 15),
            np.linalg.norm(toward, axis=1),
            (slip * toward).sum(1) / np.linalg.norm(toward, axis=1).clip(0.1),
        ]
    ).astype("f")


def observe(o, one, three, old):
    return inputs(
        o[:, 10],
        o[:, 15:17],
        o[:, 19:21],
        o[:, 18],
        o[:, 3:5],
        o[:, 24:26],
        o[:, 27:29],
        o[:, 26],
        old[:, 0],
        np.stack([one[:, 24:27], three[:, 24:27]], axis=1),
    )


def examples(game, kind):
    if kind not in ("pursuit", "pickup"):
        raise ValueError("Missing condition")
    choose = pace.pickup if kind == "pickup" else pace.situations
    for index, span in enumerate(game.stretches()):
        b = game.body[span].astype("f")
        p = game.puck[span].astype("f")
        flag = game.flag[span]
        t, j, d, speed, ok = choose(p, b, flag[:, :, 3], pace.HUMAN)
        mask = ok & (t >= 3) & (t + 5 < len(b)) & (d > 2.8) & (d <= 16.0)
        t, j = t[mask], j[mask]
        row = t[:, None] + np.arange(-3, 6)
        keep = ~flag[row, j[:, None], 3].any(1)
        t, j = t[keep], j[keep]
        if not len(t):
            continue
        hand = game.hand[index, j].astype("f")
        h = student.flip(hand)
        phase = t[:, None] + OFFSETS
        pose = b[phase, j[:, None]]
        here = pose[:, 0]
        roll = flag[phase, j[:, None], 6].astype("f")
        dist = pace.frame(pose, pose[:, :, [7, 9]] - pose[:, :, :2])
        velocity = pace.frame(pose, pose[:, :, 2:4])
        heights = pose[:, :, 8]
        local = np.concatenate([dist, heights[..., None]], -1)
        x = inputs(
            hand,
            pace.frame(here, p[t][:, [0, 2]] - here[:, :2]),
            pace.frame(here, p[t][:, [3, 5]]),
            p[t, 1],
            velocity[:, 0],
            dist[:, 0],
            pace.frame(here, here[:, [10, 12]]),
            heights[:, 0],
            roll[:, 0],
            local[:, 1:3],
        )
        # The inverse sees the same centred three-frame window as in native practice.
        co = local[:, 0].copy()
        next_ = local[:, 3:].mean(1)
        co[:, :2] *= h[:, :2]
        next_[:, :2] *= h[:, :2]
        current = np.column_stack([co, roll[:, 0] * hand, velocity[:, 0] * h[:, :2]])
        target = np.column_stack([next_, roll[:, 4] * hand, velocity[:, 3:].mean(1) * h[:, :2]])
        yield x, current, target


def target(rows, inverse):
    def inverse_pose(a):
        return np.column_stack([a[:, :3], inverse(a[:, :2], a[:, 2], a[:, 3], a[:, 4:])])

    x, now, later = rows
    pair = np.vstack([now, later])
    if not np.isin(pair[:, 3], range(-4, 5)).all():
        raise ValueError("Invalid roll step")
    positions = inverse_pose(pair).astype("f")
    base, goal = np.split(positions, 2)
    # Predict the absolute future command and the displacement of the stick.
    y = np.column_stack([(goal[:, :3] - base[:, :3]), goal[:, 3:]])
    y[:, 3] -= 25.0
    return (x, y / SCALE, base[:, 3:], np.column_stack([now[:, 3], later[:, 3]]).astype(int))


def dataset(arrays, inverse):
    replays.ARRAYS = arrays
    out = []
    for g in sorted(pool.GROUPS["learn"]):
        name = f"G{g:03d}"
        if not (arrays / (name + ".npz")).is_file():
            raise FileNotFoundError(name)
        game = replays.load(name)
        if str(game.build) != "1572":
            raise ValueError("Unexpected source game")
        for k, kind in enumerate(["pursuit", "pickup"]):
            rows = list(examples(game, kind))
            if not rows:
                raise ValueError(f"No {kind} in {name}")
            q = target([np.concatenate(seq) for seq in zip(*rows, strict=True)], inverse)
            out.append((*q, np.full(len(q[0]), g), np.full(len(q[0]), k)))
    return tuple(np.concatenate(seq) for seq in zip(*out, strict=True))


class Address(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n, WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH, WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH, 96),
            nn.SiLU(),
            nn.Linear(96, 14),
        )

    def forward(self, x):
        return self.net(x)


def degrees(pred):
    return pred[..., 3:5] * SCALE[3:] + np.array([25, 0], "f")


def compare(pred, y, base, roll):
    n = len(y)
    if (
        n == 0
        or pred.shape != (n, 14)
        or y.shape != (n, 5)
        or roll.shape != (n, 2)
        or base.shape != (n, 2)
    ):
        raise ValueError("Need matched approach predictions")
    if not all(np.isfinite(u).all() for u in (y, pred, base, roll)):
        raise ValueError("Nonfinite test")

    def mean(v):
        return float(np.linalg.norm(v, axis=-1).mean())

    guess = pred[:, 5:].argmax(1) - 4
    change = roll[:, 0] != roll[:, 1]
    return dict(
        n=n,
        still=mean(y[:, :3] * SCALE[:3]),
        moving=mean((pred[:, :3] - y[:, :3]) * SCALE[:3]),
        hold=mean(base - degrees(y)),
        predicted=mean(degrees(pred) - degrees(y)),
        rollChanges=int(change.sum()),
        unchanged=int((~change).sum()),
        correct=int((guess == roll[:, 1]).sum()),
        changedCorrect=int(((guess == roll[:, 1]) & change).sum()),
        unnecessary=int(((guess != roll[:, 0]) & ~change).sum()),
    )


def supported(rows):
    return set(rows) == {"pickup", "pursuit"} and all(
        r["n"] > 0 and r["moving"] < r["still"] and r["predicted"] < r["hold"] for r in rows.values()
    )


def train(a):
    torch.manual_seed(a.seed)
    inverse = elevation.fit(a.practice, a.device)
    x, y, base, roll, game, kind = dataset(a.arrays, inverse)
    print("positions", x.shape, flush=True)
    if not all(np.isfinite(u).all() for u in [x, y, base, roll]):
        raise ValueError("Nonfinite practice")
    held = game % 7 == 0
    if set(game[held]) != {7, 14, 21, 28, 35}:
        raise ValueError("Missing games")
    fit = torch.as_tensor(np.flatnonzero(~held), device=a.device)
    check = torch.as_tensor(np.flatnonzero(held), device=a.device)
    z = torch.as_tensor(x, device=a.device)
    sd, mu = torch.std_mean(z[fit], dim=0)
    sd = sd.clamp_min(0.04)
    z = ((z - mu) / sd).clamp(-5, 5)
    label = torch.as_tensor(y, device=a.device)
    face = torch.as_tensor(roll[:, 1] + 4, dtype=torch.long, device=a.device)
    net = Address(x.shape[1]).to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.025)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0026, total_steps=a.steps, pct_start=0.1)
    # Give a change of roll a voice despite many frames staying where they are.
    shift = torch.as_tensor(roll[:, 0] != roll[:, 1], device=a.device)
    draw = fit[torch.randint(len(fit), (a.steps, 1024), device=a.device)]
    for k, idx in enumerate(draw):
        v = net(z[idx])
        truth = label[idx]
        pose = F.smooth_l1_loss(v[:, :3], truth[:, :3], beta=0.24)
        angle = F.smooth_l1_loss(v[:, 3:5], truth[:, 3:5], beta=0.18)
        face_loss = (
            F.cross_entropy(v[:, 5:], face[idx], reduction="none") * (1 + 0.65 * shift[idx])
        ).mean()
        loss = pose + 0.85 * angle + 0.16 * face_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.4)
        opt.step()
        schedule.step()
        if (k + 1) % 1000 == 0:
            print("fit", k + 1, float(loss.detach()), flush=True)
    net.eval()
    with torch.inference_mode():
        pred = net(z[check]).cpu().numpy()
    rows = {}
    for k, name in enumerate(["pursuit", "pickup"]):
        h = kind[held] == k
        rows[name] = compare(pred[h], y[held][h], base[held][h], roll[held][h])
        print(name, rows[name], flush=True)
    settings = dict(
        version=VERSION,
        seed=a.seed,
        steps=a.steps,
        inputs=x.shape[1],
        practice=run.digest(a.practice),
        fit=int(len(fit)),
        check=rows,
        qualified=supported(rows),
    )
    with a.report.open("x", encoding="utf8") as f:
        json.dump(settings, f, indent=2, allow_nan=False)
    if settings["qualified"]:
        with a.out.open("xb") as f:
            np.savez_compressed(
                f,
                **mind.arrays(net, "arrival."),
                **{"arrival.mu": mu.cpu().numpy(), "arrival.sd": sd.cpu().numpy()},
                arrivalcfg=np.frombuffer(json.dumps(settings, sort_keys=True).encode(), "u1"),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("arrays", "practice", "report", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--steps", type=int, default=4800)
    p.add_argument("--seed", type=int, default=993034)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    torch.set_num_threads(1)
    train(a)
