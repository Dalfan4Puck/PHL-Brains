"""Earn the next grip by skating onto a disputed puck. Offline trajectory feedback only."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from phl_brains.ctu import geometry as g
from . import breakup, contrast, hunt, rally, spar

LOOK = 75
LABELS = ("play", "approach", "possession")


def active(x):
    # No access to the last real touch. In particular, a puck that looks contested
    # can already be on the opponent's stick.
    return (x[..., 1] < 0.55) & (x[..., 2] < 0.55) & (x[..., 29] < 1.35) & (x[..., -14] * 4 < 10.0)


def measured(b, h, puck, owner, k, starts, goal):
    """Labels from the actual 100 Hz play. A goal cuts the horizon short."""
    n = len(puck)
    starts = np.asarray(starts)
    if (
        not len(starts)
        or starts.min() < 0
        or starts.max() >= n
        or (not goal and starts.max() + LOOK > n)
    ):
        raise ValueError("Truncated non-goal shift")
    i = k * 5
    j = 5 - i
    mine = owner == i
    rival = owner == j
    pos = g.flat(b[:, i, 4:7])
    other = g.flat(b[:, j, 4:7])
    skating = g.flat(b[:, i, 11:14])
    offset = g.flat(puck[:, :3]) - pos
    home = np.array([0, g.NET if k else -g.NET])
    line = g.unit(home - other)
    leading = ((other - pos) * line).sum(1) > 0.65
    rushing = (line * g.flat(b[:, j, 11:14])).sum(1) > 2.7
    # Distinguish control from getting closer, and a clean exit from a tie at rest.
    margin = (mine.astype("f") - rival) * 0.01
    value = margin + 0.0025 * (mine & (g.length(skating) >= 4)) - 0.003 * (rival & leading & rushing)
    value[-1] += 1.4 * goal * (1 - 2 * k)
    contact = (h[:, i, 0] > 0.5) & (h[:, i, 1] > 0.003)
    open_ice = (
        (owner < 0) & (puck[:, 1] < 0.35) & (~hunt.recent(contact, LOOK)) & (g.length(offset) > 2.75)
    )
    closing = (skating * g.unit(offset)).sum(-1)
    t = starts[:, None] + np.arange(LOOK)
    at = t.clip(max=n - 1)
    before = np.where(starts > 0, closing[(starts - 1).clip(min=0)], 0.0)
    # Isolate change of direction instead of crediting momentum inherited at
    # the decision. After an early goal, padded ticks have zero contribution.
    better = (closing[at] - before[:, None]).clip(-8, 8)
    movement = 0.001 * open_ice[at] * better
    labels = np.stack([value[at], movement, margin[at]], axis=-1)
    return ((t < n)[..., None] * labels).sum(axis=1).astype("f")


def relative(x):
    """Candidate controls at the first instant relative to six observed directions."""
    if x.ndim != 2 or x.shape[1] != spar.INPUT:
        raise ValueError("Bad skater context")
    rows = len(x)
    base = x[:, 16:21]
    move = base[:, None, :].expand(rows, contrast.COUNT, -1).clone()
    move[:, 1:4, 0] = x.new_tensor(spar.TURN[1:])
    move[:, 5:9, 1:5] = x.new_tensor(spar.DRIVE[1:])
    normal = base[:, None, :]
    # No assumed acceleration. Learn how changing direction or drive interacts
    # with each bearing, including the rival and the current and projected puck.
    bearings = torch.stack(
        [
            x[:, 81:83],
            x[:, 83:85],
            x[:, 87:89],
            x[:, 49:51],
            x[:, 57:59],
            x[:, 65:67] * 2 - x[:, 63:65] * 3,
        ],
        dim=1,
    )
    bearings = bearings / bearings.norm(dim=-1, keepdim=True).clamp(min=0.25)
    tangent = torch.stack([bearings[:, :, 1], -bearings[:, :, 0]], dim=2)
    dirs = torch.cat([bearings, tangent], dim=1).transpose(1, 2)
    identity = torch.eye(contrast.COUNT, dtype=x.dtype, device=x.device)[None].expand(rows, -1, -1)
    return torch.cat(
        [identity, move, move - normal, move[:, :, :2] @ dirs, (move - normal)[:, :, :2] @ dirs], dim=-1
    )


class Counterfactual(nn.Module):
    def __init__(self):
        super().__init__()
        width = contrast.COUNT + 10 + 24
        self.state = nn.Sequential(
            nn.Linear(spar.INPUT, 128), nn.SiLU(), nn.Dropout(0.09), nn.Linear(128, 64), nn.SiLU()
        )
        self.ordinary = nn.Sequential(nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, len(LABELS)))
        # The same action model evaluates every proposal. Its centered design
        # removes the expected contribution of the actual sampler in training.
        self.change = nn.Sequential(
            nn.Linear(64 + width, 80),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(80, 32),
            nn.SiLU(),
            nn.Linear(32, len(LABELS)),
        )
        nn.init.zeros_(self.change[-1].weight)
        nn.init.zeros_(self.change[-1].bias)

    def forward(self, x):
        state = self.state(x[:, : spar.INPUT])
        commands = relative(x[:, spar.INPUT :])
        expanded = state[:, None].expand(-1, contrast.COUNT, -1)
        return self.ordinary(state), self.change(torch.cat([expanded, commands], dim=-1))


class Player(contrast.Panel):
    def __init__(self, count, threshold):
        super().__init__(0, threshold)
        self.fits = nn.ModuleList(Counterfactual() for _ in range(count))

    def features(self, x):
        return torch.cat([super().features(x), x], dim=-1)

    def forward(self, x):
        v = self.features(x)
        return torch.stack([m(v)[1] for m in self.fits])

    def select(self, effects, mask):
        # A good approach cannot buy a predicted loss of control.
        control = effects[..., 2]
        score = 0.45 * effects[..., 0] + 0.15 * effects[..., 1] + 0.40 * control
        available = mask.clone()
        available[:, 2] = False
        veto = contrast.changes(control.mean(0)) <= 0
        gains = contrast.changes(score)
        gains = gains.masked_fill(veto[None], 0.0)
        return contrast.recommend(gains, available, self.threshold)

    def decide(self, x, allowed):
        out = x.new_zeros(1, contrast.COUNT)
        if not bool(active(x)[0]):
            return out
        mask = torch.as_tensor([allowed], dtype=torch.bool, device=x.device)
        choice = self.select(self(x), mask)
        return out.scatter_(1, choice[:, None], 1.0)


def restore(meta):
    if (
        meta["mode"] != "both"
        or meta["horizon"] != LOOK
        or not 1 <= meta["voters"] <= 8
        or not 0 <= meta["threshold"] <= 1
    ):
        raise ValueError("Invalid recovery model")
    return Player(meta["voters"], meta["threshold"])


@torch.inference_mode()
def report(net, plain, z, device):
    x, act, mask, games, y, p, d = contrast.tensors(z, device)
    draws = [m(net.features(x)) for m in net.fits]
    effects = torch.stack([e for _, e in draws])
    chosen = net.select(effects, mask)
    asked = chosen.cpu().numpy() != 0
    values = effects.mean(0)
    baseline = torch.stack([v for v, _ in draws]).mean(0)

    def summary(v, b, actual):
        est = contrast.estimate(v, b, d, p, act, actual, chosen, games)
        a = {k: q.cpu().numpy() for k, q in est.items()}
        return contrast.summarize(a, asked)

    details = {}
    for i, key in enumerate(LABELS):

        def repeat(u):
            return u[..., i : i + 1].expand(*u.shape[:-1], 3)

        details[key] = summary(repeat(values), repeat(baseline), repeat(y))
        for field in ("fast", "middle", "slow"):
            details[key].pop(field, None)
    raw = [m(plain.features(x)) for m in plain.fits]
    details["original"] = summary(
        torch.stack([v for _, v in raw]).mean(0),
        torch.stack([v for v, _ in raw]).mean(0),
        torch.as_tensor(z["base"], device=device),
    )
    details["try_in_practice"] = all(
        details[k]["supported"] >= 250 and details[k].get("corrected", 0) > 0
        for k in ["play", "possession", "original"]
    )
    details["choices"] = torch.bincount(chosen, minlength=contrast.COUNT).cpu().tolist()
    return details


def collect(root, begin, stop):
    return breakup.extract(root, begin, stop, selector=active, grade=measured)


def train(a, read_examples=collect):
    if not breakup.START < a.updates < a.through:
        raise ValueError("Need a separate check")
    torch.manual_seed(a.seed)
    z, settings, counts = read_examples(a.root, breakup.START, a.updates)
    print(counts, flush=True)
    meta = {
        **settings,
        "algorithm": "rejoin-1",
        "seed_rejoin": a.seed,
        "horizon": LOOK,
        "voters": 4,
        "threshold": 0.008,
        "epochs": a.epochs,
    }
    net = contrast.fit(z, restore(meta).to(a.device), a.device, a.epochs)
    plain = contrast.fit(
        {**z, "y": z["base"]}, contrast.Panel(4, 0.008).to(a.device), a.device, a.epochs
    )
    later, spec, valid = read_examples(a.root, a.updates, a.through)
    if spec != {**settings, "trained": a.through}:
        raise ValueError("Run configuration changed")
    data = report(net, plain, later, a.device)
    data.update(train=counts, check=valid, settings=meta, through=a.through)
    print(data, flush=True)
    with a.report.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=2)
    if data["try_in_practice"] and not a.preview:
        rally.save(a.player, net, meta)


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "player", "report"):
        p.add_argument(name, type=Path)
    p.add_argument("--updates", type=int, required=True)
    p.add_argument("--through", type=int, required=True)
    p.add_argument("--seed", type=int, default=596470)
    p.add_argument("--epochs", type=int, default=26)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--preview", action="store_true")
    train(p.parse_args())
