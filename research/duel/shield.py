"""Forecast pressure, space and turnovers on both sides of the stick.
Teammate-free learned routes activate on a detected challenge.
"""

from pathlib import Path
import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import actor, mind, data


class Risk(nn.Module):
    def __init__(self, inputs, width=128):
        super().__init__()
        self.cfg = dict(inputs=inputs, width=width)
        self.net = nn.Sequential(
            nn.Linear(inputs, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Dropout(0.06),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 8),
        )

    def forward(self, x):
        return self.net(x)


def through(a, n, how="max"):
    # Reduce within each skater's trace only. Incomplete windows have lower weight.
    width = a.shape[1]
    idx = np.arange(width)[:, None] + np.arange(1, n + 1)
    z = a[:, idx.clip(max=width - 1)]
    return getattr(z, how)(axis=-1)


def labels(o, d, k):
    own = d["owner"][k]
    rival = k ^ 1
    # Estimate threat from simultaneous geometry for training only.
    u = data.expand(d["view"][rival])
    # Distance from the opponent's real blade to the disk, from the other seat.
    gap = u[..., 29]
    body = o[..., 82]
    speed = o[..., 2]
    beat = own == 2
    poke = d["touch"][rival, :, 1]
    obstacle = (o[..., 36] < 0.85) | (
        np.minimum(np.linalg.norm(o[..., 30:32], axis=-1), np.linalg.norm(o[..., 33:35], axis=-1)) < 1.8
    )
    live = own == 1
    tracking = np.stack(
        [
            through(beat, 9),
            through(beat, 19),
            through(poke, 13),
            through(gap < 1.1, 10),
            through((gap < 1.55) | (body < 2.15), 17),
            through(obstacle, 17),
            through(live & (speed >= 4.0), 16, "mean"),
            through(live, 18, "mean"),
        ],
        -1,
    )
    return tracking.astype("f")


def pairs(files, reader, device):
    model, mu, sd, _ = reader
    model.to(device)
    for f in files:
        with np.load(f, allow_pickle=False) as s:
            d = dict(s)
        games = d["row"][:, 0]
        if not np.isin(games, range(1, 41)).all():
            raise ValueError("Practice games only")
        for ids in np.array_split(np.flatnonzero(games % 8 != 0), 1 + len(games) // 200):
            o = data.expand(d["view"][ids])
            one, three = mind.past(o, 1), mind.past(o, 3)
            controls = d["controls"][ids, :, 1]
            prior = mind.past(controls, 1)
            prior[:, 0, :5] = 0
            from research.mentor import student

            prior[:, 0, 5:] = student.reset_wrist(o[:, 0]) * student.flip(o[:, 0, 10])
            x = mind.perception(o, one, three)
            pred = (
                mind.summary(model(torch.from_numpy(((x - mu) / sd).clip(-6, 6)).to(device))[0])
                .cpu()
                .numpy()
            )
            left = d["valid"][ids].sum(1)[:, None] - np.arange(o.shape[1])[None, :]
            keep = ((d["owner"][ids] == 1) | (pred[..., 1] > 0.25)) & (left > 10)
            y = labels(o, d, ids)
            x = actor.scene(o[keep], one[keep], three[keep], pred[keep], prior[keep])
            yield (
                x,
                y[keep],
                np.broadcast_to(games[ids, None], keep.shape)[keep],
                np.minimum(left[keep] / 20, 1).astype("f"),
            )


def values(net, mu, sd, x):
    z = net(torch.from_numpy(((x - mu) / sd).clip(-6, 6)))
    return z[0].sigmoid().numpy()


def forecast(bundle, x):
    m, mu, sd, config = bundle
    y = values(m, mu, sd, x)
    pressure = max(float(y[1]), float(y[2]), float(y[3]) * 0.88, float(y[4]) * 0.72)
    priority = pressure * (1.0 - float(y[5]) * 0.82)
    return priority, y, config


def read(f, meta):
    m = Risk(**meta["cfg"])
    m.load_state_dict({k: torch.from_numpy(f["sense." + k]) for k in m.state_dict()})
    return m.eval(), f["smu"], f["ssd"], meta


def learn(a):
    torch.manual_seed(a.seed)
    if a.device == "cuda":
        torch.set_float32_matmul_precision("high")
    with np.load(a.parent, allow_pickle=False) as f:
        out = dict(f)
    cfg = json.loads(out["settings"].tobytes())
    if "paths" not in cfg or "risk" in cfg:
        raise ValueError("Expected a routing model")
    reader = actor.load(a.parent)[0]
    with torch.no_grad():
        b = list(pairs(a.sources, reader, a.device))
    x, y, g, w = [torch.as_tensor(np.concatenate(z), device=a.device) for z in zip(*b)]
    val = g % 7 == 0
    train = (~val).nonzero().flatten()
    mu = x[train].double().mean(0).float()
    sd = x[train].double().std(0).float().clamp(min=0.05)
    x = ((x - mu) / sd).clamp(-6, 6)
    print(len(train), int(val.sum()), y.mean(0).cpu().numpy().round(3), flush=True)
    net = Risk(len(mu)).to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.002, pct_start=0.08, total_steps=a.steps)
    for i in range(a.steps):
        j = train[torch.randint(len(train), (1536,), device=a.device)]
        loss = (
            F.binary_cross_entropy_with_logits(net(x[j]), y[j], reduction="none").mean(1) * w[j]
        ).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
    with torch.inference_mode():
        prob = net.eval()(x[val]).sigmoid()
        truth = y[val]
        for i in (1, 2, 3, 4, 5):
            a1 = prob[:, i] > 0.4
            print(
                i,
                int(a1.sum()),
                round(float(truth[a1, i].mean()), 3),
                round(float(truth[:, i].mean()), 3),
            )
    cfg["risk"] = dict(cfg=net.cfg, minimum=a.minimum, steps=a.steps, seed=a.seed, examples=len(train))
    cfg["paths"].update(attack=1, min_conf=a.confidence)
    out.update(
        settings=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1"),
        smu=mu.cpu().numpy(),
        ssd=sd.cpu().numpy(),
        **mind.arrays(net, "sense."),
    )
    with a.dest.open("xb") as f:
        np.savez_compressed(f, **out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=1520)
    p.add_argument("--seed", type=int, default=9325)
    p.add_argument("--minimum", type=float, default=0.34)
    p.add_argument("--confidence", type=float, default=0.60)
    learn(p.parse_args())
