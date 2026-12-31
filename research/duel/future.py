"""How much possession usually follows this approach? For teaching only.

The two opponents' true positions are targets, never inputs to a live
skater. Evaluate projected body motion in the same frame as the puck.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import coast, mind, routes, run

N = 30
NAMES = ("mine", "theirs", "streak", "attack", "advance", "recover", "stay", "close", "spent", "denied")
KEYS = ("mine", "theirs", "streak", "attack")


def record(o, rival, d):
    """A second beginning just before, not after, control changes."""
    own = d["owner"]
    valid = d["valid"]
    good = (own == 2) & (o[..., 9] < 0.5) & (o[..., 17] < 23) & (o[..., 82] < 25) & (o[..., 18] < 0.55)
    good[:, :2] = False
    good[:, -N:] = False
    good[:, :-N] &= valid[:, N:]
    i, t = np.where(good)
    if not len(i):
        return None
    index = t[:, None] + np.arange(1, N + 1)
    me = o[i, t]
    other = rival[i, t]
    post = o[i[:, None], index]
    later = rival[i[:, None], index]
    who = own[i[:, None], index]
    ours = who == 1
    enemy = who == 2
    # Exactly 15 decisions span 50 physics ticks. This is a *sampled*
    # control streak, never the official takeaway or hit measurement.
    streak = np.lib.stride_tricks.sliding_window_view(ours, 15, axis=1).all(2).any(1)
    carry = np.linalg.norm(post[..., 3:5], axis=2)
    axis = later[..., 30:32]
    axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True).clip(0.15)
    lead = coast.relative(later, post)
    behind = (lead * axis).sum(2) < -0.65
    fast = (later[..., 3:5] * axis).sum(2) > 2.7
    near = np.linalg.norm(later[..., 30:32] - later[..., 15:17], axis=2) < 25
    attack = enemy & fast & behind & near
    gain = ours & (carry > 3.8)
    blade = post[..., 29] < 0.46
    # Time to first dislodgement and first touch are not interchangeable.
    lost = ~enemy
    first = lost.argmax(1)
    time = np.arange(N)[None, :]
    gone = lost.any(1) & (first <= N // 2) & ~((time >= first[:, None]) & enemy).any(1)
    after = d["touch"][i, t, 3]
    y = np.column_stack(
        [
            ours.mean(1),
            enemy.mean(1),
            streak,
            attack.mean(1),
            gain.mean(1),
            ours[:, -9:].mean(1),
            enemy.all(1),
            blade.any(1),
            after,
            gone,
        ]
    ).astype("f")
    flip = np.stack([me[:, 10], np.ones(len(me), "f")], -1)
    state = coast.state(me, o[i, t - 2])
    obj = np.concatenate(
        [me[:, 15:17], coast.relative(me, other), -mind.rot(other, me, other[:, 3:5])], 1
    )
    obj = (obj.reshape(-1, 3, 2) * flip[:, None]).reshape(-1, 6)
    return dict(g=d["row"][i, 0], state=state, goal=me[:, 33:35] * flip, scene=obj, y=y)


def vec(state, goal, target):
    """Predict reach and the ability to *leave* in any direction."""
    pos = state[..., :2]
    angle = state[..., 2]
    si, co = torch.sin(angle), torch.cos(angle)

    def local(v):
        return coast.rot(-si, co, v)

    def unit(v):
        return v / routes.length(v).clamp_min(0.18)[..., None]

    length, dot = routes.length, routes.dot
    disk = local(target[..., :2] - pos)
    body = local(target[..., 2:4] - pos)
    rival = local(target[..., 4:6])
    our = state[..., 3:5]
    own_net = local(goal - pos)
    axis = unit(own_net - body)
    open_side = disk - body
    shift = rival - our

    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    values = [
        length(disk) / 6,
        length(body) / 6,
        length(own_net) / 24,
        length(open_side) / 2,
        length(shift) / 8,
        dot(rival, axis) / 8,
        dot(our, axis) / 8,
        dot(body, axis) / 5,
        cross(body, axis) / 5,
        cross(open_side, axis) / 2,
        dot(open_side, axis) / 2,
        dot(shift, unit(disk)) / 8,
        cross(shift, unit(disk)) / 8,
        dot(our, unit(disk)) / 8,
        dot(unit(our), unit(rival)),
        dot(unit(body), axis),
        state[..., 5] * 0.25,
    ]
    for k in (0, 0.19, 0.43, 0.72):
        rel = disk + shift * k
        vs = body + shift * k
        d = length(rel)
        reach = torch.hypot(rel[..., 0] + 0.5, rel[..., 1] - 0.3)
        values.extend(
            [
                (reach - 2.15).abs().clamp_max(6) / 3,
                torch.exp(-1.45 * (reach - 2.15).square()),
                rel[..., 1] / d.clamp_min(0.2),
                1 / (1 + 0.32 * d.square()),
                1 / (1 + 0.25 * dot(vs, vs)),
            ]
        )
    return torch.cat(
        [
            torch.stack(values, -1),
            disk / 5,
            body / 5,
            our / 8,
            rival / 8,
            unit(own_net),
            open_side / 2,
            unit(disk),
            state[..., 6:7],
        ],
        dim=-1,
    ).clamp(-3, 3)


class Outcome(nn.Module):
    def __init__(self, width, units=96):
        super().__init__()
        self.cfg = dict(width=width, units=units)
        self.net = nn.Sequential(
            nn.Linear(width, units),
            nn.SiLU(),
            nn.Linear(units, units),
            nn.SiLU(),
            nn.Linear(units, units),
            nn.SiLU(),
            nn.Linear(units, len(NAMES)),
        )

    def forward(self, x):
        return self.net(x)


def mix(models, x):
    return torch.stack([m(x).sigmoid() for m in models]).mean(0)


def loss(y, p):
    return (y - p).square().mean(0).tolist()


def report(y, p, train):
    base = y[train].double().mean(0).float()
    outer = ~train
    return dict(
        labels=NAMES,
        train=int(train.sum()),
        held=int(outer.sum()),
        target=base.tolist(),
        prior=loss(y[outer], base),
        model=loss(y[outer], p),
    )


def train(a):
    batches = []
    for o, opp, d in coast.blocks(a.games, extra=("touch",)):
        sample = record(o, opp, d)
        if sample:
            batches.append({k: torch.as_tensor(z, device=a.device) for k, z in sample.items()})
    batch = {k: torch.cat([b[k] for b in batches]) for k in batches[0]}
    y = batch["y"]
    x = vec(batch["state"], batch["goal"], batch["scene"])
    g = batch["g"]
    fit = g % 7 != 0
    if not fit.any() or fit.all() or not torch.isfinite(x).all():
        raise ValueError("Invalid practice")
    print(len(x), x.shape[-1], int(fit.sum()), flush=True)
    models = []
    for k in range(a.count):
        torch.manual_seed(a.seed + k)
        ids = torch.nonzero(fit & ((g + k) % 11 != 0)).flatten()
        model = Outcome(x.shape[-1]).to(a.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0045, weight_decay=0.025)
        decay = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, 0.0045, total_steps=a.steps, pct_start=0.08
        )
        for j in range(a.steps):
            idx = ids[torch.randint(len(ids), (768,), device=a.device)]
            z = x[idx]
            pred = model(z + torch.randn_like(z) * 0.017)
            obj = F.binary_cross_entropy_with_logits(pred, y[idx])
            optimizer.zero_grad(set_to_none=True)
            obj.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            decay.step()
        print(k, float(obj.detach()), flush=True)
        models.append(model.eval())
    with torch.no_grad():
        probability = torch.cat([mix(models, z) for z in x[~fit].split(2048)])
        stats = report(y, probability, fit)
        meta = dict(
            seed=a.seed,
            count=a.count,
            steps=a.steps,
            cfg=model.cfg,
            inputs=[run.digest(g) for g in a.games],
            **stats,
        )
        for label, t, b in zip(NAMES, stats["model"], stats["prior"]):
            print(label, round(t, 5), round(b, 5), flush=True)
    with a.report.open("x", encoding="utf8") as f:
        json.dump(meta, f, indent=2, allow_nan=False)
    if any(stats["model"][NAMES.index(k)] >= stats["prior"][NAMES.index(k)] for k in KEYS):
        return
    state = {k: v for i, m in enumerate(models) for k, v in mind.arrays(m, f"{i}.").items()}
    with a.dest.open("xb") as f:
        np.savez_compressed(
            f, meta=np.frombuffer(json.dumps(meta, sort_keys=True).encode(), "u1"), **state
        )


def load(path, device):
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(f["meta"].tobytes())
        if meta["labels"] != list(NAMES):
            raise ValueError("Different lesson")
        models = []
        for i in range(meta["count"]):
            m = Outcome(**meta["cfg"])
            m.load_state_dict({k: torch.from_numpy(f[f"{i}." + k]) for k in m.state_dict()})
            models.append(m.eval().to(device))
        return models


def valuation(models):
    """Compare the next second, preserving the original traffic costs.

    Numerical scale is chosen to keep the line learner's training targets
    in the same units as routes.assess. Soft choices use that scale too.
    """

    def grade(state, scene, target):
        normal = routes.assess(state, scene, target)
        values = mix(models, vec(state, scene[..., :2], target))
        mine, theirs, streak, rush, moving, recent, stay, near, touch, deny = values.unbind(-1)
        _, reach, late, jam, blocked, gap, guard, run = normal.unbind(-1)
        possession = (mine - theirs) + 0.27 * streak + 0.23 * recent + 0.24 * moving
        defense = 0.19 * deny - 0.13 * stay - 0.45 * rush + 0.10 * near + 0.12 * touch
        # Keep some navigational costs. A turn into another player
        # cannot be scored as though it will pass straight through.
        value = 4.0 * (possession + defense) - 0.68 * jam - 1.45 * blocked - 0.06 * gap
        value += 0.24 * reach - 0.22 * late + 0.18 * guard + 0.10 * run * late
        return torch.cat([value[..., None], normal[..., 1:]], -1)

    return grade


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("games", nargs="+", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=203948)
    p.add_argument("--steps", type=int, default=2250)
    p.add_argument("--count", type=int, default=3)
    torch.set_num_threads(1)
    train(p.parse_args())
