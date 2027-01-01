"""Predict a short-lived off-puck wrist request before the blade travels out."""

import argparse
from pathlib import Path
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from research.mentor import student
from . import calm, data, mind, pool, run

VERSION = "off-puck-return-1"
SEED = 483716
STEPS = 2200
MIX = np.array([1, 7, 11], "f")
ACTIVE = np.array([0.5, 0.75, 1.0], "f")
WIDTH = 129 + 6 + 6 + 3 + 5
LEVEL = 0.36


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(WIDTH, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Linear(64, 4),
        )

    def forward(self, x):
        return self.layers(x)


def sensors(o, one, three, before, old, cmd):
    hand = o[..., 10]
    sign = student.flip(hand)
    order = cmd[..., 5:8]
    d = (order - old) * sign / MIX
    prev = (old - before) * sign / MIX
    feet = cmd[..., :5].copy()
    feet[..., 0] *= hand
    x = np.concatenate(
        (calm.features(o, one, three), old * sign, order * sign, d, prev, d * prev, feet), axis=-1
    )
    if x.shape[-1] != WIDTH:
        raise ValueError("Malformed wrist inputs")
    return x.astype("f")


def reverse(old, cmd, one, two):
    """Fraction of this request undone, measured on recorded future commands only."""
    d = cmd - old

    def undone(next_position):
        return np.clip((cmd - next_position) * np.sign(d) / np.maximum(abs(d), ACTIVE), 0.0, 1.0)

    a = undone(one)
    return 0.70 * a + 0.30 * np.maximum(a, undone(two))


def regulate(old, cmd, returning, window, proximity):
    """The learner can only soften the requested increment. It cannot invent a stroke."""
    if not (old.shape == cmd.shape == returning.shape and old.shape[-1] == 3):
        raise ValueError("Invalid wrist commands")
    safe = (window < calm.LIMIT) & (proximity < 0.12)
    d = cmd - old
    moving = abs(d) >= ACTIVE
    cut = np.where((returning > LEVEL) & moving & safe[..., None], returning, 0)
    trial = old + (1.0 - cut) * d
    trial[..., 0] = np.rint(trial[..., 0])
    return np.where(cut > 0, trial, cmd).astype("f")


def records(source, check):
    with np.load(source, allow_pickle=False) as f:
        game = f["row"][:, 0]
        select = np.flatnonzero(np.isin(game, pool.GROUPS["learn"]) & ((game % 7 == 0) == check))
        views, valid, touch = f["view"], f["valid"], f["touch"]
        commands = f["controls"][:, :, 1].copy()
        for i in range(0, len(select), 96):
            ids = select[i : i + 96]
            view = data.expand(views[ids])
            use, targets = calm.targets(view, valid[ids], touch[ids])
            use[:, :2] = False
            u = commands[ids]
            pos = u[..., 5:8]
            b, a = mind.past(pos, 2), mind.past(pos, 1)
            x = sensors(view, mind.past(view, 1), mind.past(view, 3), b, a, u)
            # Every eligible row has more than two future requests.
            undo = reverse(a, pos, np.roll(pos, -1, axis=1), np.roll(pos, -2, axis=1))
            if not np.isfinite(x[use]).all() or not np.isfinite(undo[use]).all():
                raise ValueError("Non-finite training examples")
            yield x, use, targets, undo, view[..., 17], pos, a, b, game[ids]


def lessons(paths):
    examples = []
    games = set()
    for path in paths:
        for x, t, y, turn, _, pos, old, _, g in records(path, False):
            games.update(g)
            # Give strokes of substantial size more influence. Learn a
            # separate estimate for an approaching touch or loose-puck race.
            rate = abs((pos - old) / MIX)
            w = np.minimum(2.0, rate) * ((abs(pos - old) >= ACTIVE) & ~y[..., 2:3])
            examples.append(np.column_stack((x[t], turn[t], y[t, 2], w[t])).astype("f"))
    if games != {i for i in pool.GROUPS["learn"] if i % 7}:
        raise ValueError("Practice split is incomplete")
    return np.concatenate(examples)


def fit(paths, device):
    z = torch.as_tensor(lessons(paths), device=device)
    print("fit", len(z), flush=True)
    x = z[:, :WIDTH]
    sd, mu = torch.std_mean(x, dim=0)
    sd = sd.clamp_min(0.02)
    x = ((x - mu) / sd).clamp(-6, 6)
    torch.manual_seed(SEED)
    net = Net().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.018)
    for step, idx in enumerate(torch.randint(len(z), (STEPS, 768), device=device)):
        if step in (1400, 1950):
            opt.param_groups[0]["lr"] *= 0.3
        logits = net(x[idx])
        target = z[idx, WIDTH : WIDTH + 4]
        w = z[idx, WIDTH + 4 :]
        cost = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        loss = ((cost[:, :3] * w).sum(0) / w.sum(0).clamp_min(1)).mean() + 0.40 * cost[:, 3].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.5)
        opt.step()
    return net.cpu().eval(), mu.cpu().numpy(), sd.cpu().numpy()


def predict(bundle, x):
    net, mu, sd = bundle
    return net(torch.from_numpy(((x - mu) / sd).clip(-6, 6))).sigmoid().numpy()


@torch.inference_mode()
def held(paths, learner, guard):
    t = {
        name: 0
        for name in "decisions far unsafe shifted pitch yaw rollBefore rollAfter snapsBefore snapsAfter".split()
    }
    before = after = 0.0
    games = set()
    for path in paths:
        for x, mask, y, _, distance, w, old, previous, g in records(path, True):
            games.update(g)
            xx = x[mask]
            pred = predict(learner, xx)
            contact = predict(guard, xx[:, :129]).max(-1)
            action = regulate(old[mask], w[mask], pred[:, :3], contact, pred[:, 3])
            # Paired, open-loop request sequence. Count an oscillation introduced
            # on the following command as well. These are not simulated results.
            revised = w.copy()
            revised[mask] = action
            for tag, v in (("Before", w), ("After", revised)):
                moment = calm.reversals(mind.past(v, 2), mind.past(v, 1), v)
                t["roll" + tag] += int((moment[..., 0] & mask).sum())
                t["snaps" + tag] += int((moment[..., 1:].any(-1) & mask).sum())
            near = (distance <= 2.8) & mask
            before += float((abs((w - old) / MIX)[near]).sum())
            after += float((abs((revised - mind.past(revised, 1)) / MIX)[near]).sum())
            change = abs(revised - w) > 0.001
            edited = change.any(-1) & mask
            far = edited & (distance > 4)
            t["decisions"] += int(mask.sum())
            t["pitch"] += int(change[..., 1].sum())
            t["yaw"] += int(change[..., 2].sum())
            t["shifted"] += int(edited.sum())
            t["far"] += int(far.sum())
            t["unsafe"] += int((far & y[..., 1]).sum())
    if games != {7, 14, 21, 28, 35} or before <= 0:
        raise ValueError("Missing diagnostic games")
    t.update(original=before, revised=after, nearRatio=after / before)
    return t


def passes(t):
    return (
        t["nearRatio"] >= 0.98
        and t["far"] >= 100
        and 100 * t["unsafe"] < t["far"]
        and t["snapsBefore"] > t["snapsAfter"]
        and t["rollBefore"] > t["rollAfter"]
    )


def train(a):
    with np.load(a.window, allow_pickle=False) as f:
        cfg = json.loads(f["calmconfig"].tobytes())
        guard = calm.read(f, cfg)
    if [run.digest(p) for p in a.inputs] != cfg["sources"]:
        raise ValueError("Use the two frozen practice banks in order")
    bundle = fit(a.inputs, a.device)
    t = held(a.inputs, bundle, guard)
    stats = dict(
        version=VERSION,
        seed=SEED,
        steps=STEPS,
        level=LEVEL,
        sources=cfg["sources"],
        window=run.digest(a.window),
        held=t,
        passed=passes(t),
    )
    print(stats, flush=True)
    with a.report.open("x", encoding="utf8") as f:
        json.dump(stats, f, allow_nan=False, indent=2)
    if passes(t):
        net, mu, sd = bundle
        weights = {"coast." + k: v.numpy() for k, v in net.state_dict().items()}
        with a.output.open("xb") as f:
            np.savez_compressed(
                f,
                **weights,
                **{"coast.mu": mu, "coast.sd": sd},
                manifest=np.frombuffer(json.dumps(stats, sort_keys=True).encode(), "u1"),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("window", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("inputs", type=Path, nargs=2)
    p.add_argument("--device", default="cpu")
    torch.set_num_threads(1)
    train(p.parse_args())
