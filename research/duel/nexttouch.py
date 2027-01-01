"""What wrist change distinguishes an uninterrupted carry from an ordinary one?"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from research.mentor import student
from . import data, mind, pool, run

SEED = 786002
VERSION = "next-touch-1"
SCALE = np.array([4.0, 6.0, 4.0, 6.0], "f")


def sense(o, previous, prior, before, feet):
    """All input at the wrist decision. The actual command issued now is a target only."""
    signs = student.flip(o[:, 10])
    old = prior[:, 5:8] * signs
    rate = (prior[:, 5:8] - before[:, 5:8]) * signs
    return np.column_stack(
        [student.features(o, previous, old, rate, feet), student.pressure(o, previous)]
    ).astype("f")


def observations(o, act):
    if o.ndim != 3 or o.shape[:2] != act.shape[:2] or act.shape[-1] != 8:
        raise ValueError("Need a batch of aligned skater sequences")
    last = mind.past(o, 1)
    prior = mind.past(act, 1)
    prior[:, 0] = 0.0
    prior[:, 0, 5:8] = student.reset_wrist(o[:, 0]) * student.flip(o[:, 0, 10])
    before = mind.past(prior, 1)

    def flat(a):
        return a.reshape(-1, a.shape[-1])

    x = sense(flat(o), flat(last), flat(prior), flat(before), flat(act[:, :, :5]))
    return x.reshape(*o.shape[:2], -1)


def labels(o, act, owner, touch, valid):
    """Nine following observed ticks at the controller rate. Requiring another real pulse
    in the next 150 ms discourages a lucky carry between touches.
    """
    if o.shape[:2] != owner.shape or owner.shape != valid.shape or owner.shape != touch.shape[:2]:
        raise ValueError("Wrong label clock")
    if not np.isin(owner, [0, 1, 2]).all() or (valid[:, 1:] & ~valid[:, :-1]).any():
        raise ValueError("Invalid owner or sample mask")
    signs = o[:, :, 10:11]
    angles = act[:, :, 6:8] * np.concatenate([np.ones_like(signs), signs], -1)
    increments = angles - mind.past(angles, 1)
    k = np.arange(o.shape[1])
    end = np.minimum(k + 2, k[-1])
    plan = np.concatenate([increments, (angles[:, end] - mind.past(angles, 1)) / 3], -1)
    ix = np.minimum(k[:, None] + 1 + np.arange(9), k[-1])
    later = owner[:, ix]
    owns = owner == 1
    lost = (later != 1).any(-1)
    taken = (later == 2).any(-1)
    # No target requires padded frames. All increments here must be available
    # to the engine's wrist. A recorded teacher can exceed the pupil's range.
    allowed = (np.abs(increments) <= student.LIMIT[1:] + 1e-4).all(-1)
    legal = allowed[:, np.minimum(k[:, None] + np.arange(3), k[-1])].all(-1)
    ready = (k >= 4) & (k + 9 < valid.sum(1, keepdims=True))
    has = ready & owns & mind.past(owns[..., None], 1)[..., 0]
    renewed = (~lost) & touch[:, :, 2].astype(bool)
    mask = np.stack([ready, has, has & legal, has & legal & renewed], -1)
    y = np.concatenate([np.stack([owns, lost, taken], -1), (plan / SCALE).clip(-3, 3)], -1)
    return mask, y.astype("f")


class Wrist(nn.Module):
    def __init__(self, inputs, width=96):
        super().__init__()
        self.cfg = dict(inputs=inputs, width=width)
        self.body = nn.Sequential(
            nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )
        self.memory = nn.GRU(width, width, batch_first=True)
        self.pool = nn.Sequential(nn.Linear(width * 2, width), nn.SiLU())
        self.flags = nn.Linear(width, 3)
        self.motion = nn.Linear(width, 4)
        self.better = nn.Linear(width, 4)
        self.better.load_state_dict(self.motion.state_dict())

    def forward(self, x, state=None):
        v = self.body(x)
        memory, state = self.memory(v, state)
        rep = self.pool(torch.cat([v, memory], -1))
        return torch.cat([self.flags(rep), self.motion(rep), self.better(rep)], -1), state


def sequences(paths, device):
    chunks = []
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            row = f["row"]
            if not np.isin(row[:, 0], np.arange(1, 41)).all():
                raise ValueError("Training games only")
            obs, ctrl, owner, touch, valid = [
                f[k] for k in ("view", "controls", "owner", "touch", "valid")
            ]
        idx = np.flatnonzero(np.isin(row[:, 0], pool.GROUPS["learn"]))
        for at in range(0, len(idx), 128):
            j = idx[at : at + 128]
            o = data.expand(obs[j])
            act = ctrl[j, :, 1]
            x = observations(o, act)
            m, y = labels(o, act, owner[j], touch[j], valid[j])
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError("Nonfinite practice")
            chunks.append(tuple(torch.as_tensor(z, device=device) for z in (row[j, 0], x, m, y)))
        del obs, ctrl, owner, touch, valid
    return tuple(torch.cat(xs) for xs in zip(*chunks, strict=True))


def loss(p, m, y):
    outcome = F.binary_cross_entropy_with_logits(p[:, :, :3], y[:, :, :3], reduction="none")
    own = outcome[:, :, 0]
    risk = outcome[:, :, 1] + 0.5 * outcome[:, :, 2]

    def mean(v, w):
        return (v * w).sum() / w.sum().clamp(min=1)

    ordinary, good = [
        F.smooth_l1_loss(z, y[:, :, 3:], reduction="none", beta=0.45).mean(-1)
        for z in [p[:, :, 3:7], p[:, :, 7:]]
    ]
    return (
        0.4 * mean(own, m[:, :, 0])
        + 0.3 * mean(risk, m[:, :, 1])
        + mean(ordinary, m[:, :, 2])
        + mean(good, m[:, :, 3])
    )


def result(p, m, y, base):
    at = m[:, :, 1]
    if not m[:, :, 3].any():
        raise ValueError("No successful carries")

    def err(pos, mask):
        delta = y[mask][:, 3:]
        z = p[mask][:, pos : pos + 4]
        e = (z - delta) * SCALE
        u = z[:, 2:] * SCALE[2:]
        v = delta[:, 2:] * SCALE[2:]
        fast = np.linalg.norm(v, axis=-1) >= 1.0
        return dict(
            n=len(e),
            next=float(np.linalg.norm(e[:, :2], axis=-1).mean()),
            plan=float(np.linalg.norm(e[:, 2:], axis=-1).mean()),
            turns=int(fast.sum()),
            direction=float(((u[fast] * v[fast]).sum(-1) > 0).mean()) if fast.any() else 0.0,
        )

    probability = 1 / (1 + np.exp(-p[at][:, 1:3].clip(-25, 25)))
    actual = y[at][:, 1:3]
    return dict(
        holds=int(at.sum()),
        lost=int(actual[:, 0].sum()),
        taken=int(actual[:, 1].sum()),
        brier=((probability - actual) ** 2).mean(0).tolist(),
        constant=((base - actual) ** 2).mean(0).tolist(),
        onRenewed=dict(ordinary=err(3, m[:, :, 3]), conditioned=err(7, m[:, :, 3])),
        onAll=dict(ordinary=err(3, m[:, :, 2]), conditioned=err(7, m[:, :, 2])),
    )


def passed(summary):
    a = summary["onRenewed"]
    b, c = a["ordinary"], a["conditioned"]
    return bool(
        c["direction"] > b["direction"]
        and c["plan"] < b["plan"]
        and summary["brier"][0] < summary["constant"][0]
    )


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return read(f, json.loads(f["keep"].tobytes()))


def read(f, spec):
    if (
        spec["format"] != VERSION
        or spec["cfg"] != dict(inputs=122, width=96)
        or spec["fitGames"] != [g for g in pool.GROUPS["learn"] if g % 7]
        or not spec["passed"]
        or spec["steps"] != 2400
        or spec["seed"] != SEED
    ):
        raise ValueError("Unverified retention model")
    net = Wrist(**spec["cfg"])
    net.load_state_dict({k: torch.from_numpy(f[k]) for k in net.state_dict()})
    mu = f["mean"]
    sd = f["sd"]
    if (
        mu.shape != (122,)
        or sd.shape != mu.shape
        or not np.isfinite(mu).all()
        or not np.isfinite(sd).all()
        or not np.all(sd > 0)
        or not all(torch.isfinite(q).all() for q in net.parameters())
    ):
        raise ValueError("Invalid retention model")
    return net.eval(), mu, sd


def train(a):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    games, x, m, y = sequences(a.inputs, a.device)
    fit, check = games % 7 != 0, games % 7 == 0
    idx = torch.where(fit)[0]
    if games[fit].unique().numel() != 30 or games[check].unique().numel() != 5:
        raise ValueError("Expected 35 practice games")
    mask = fit[:, None] & m[:, :, 0]
    sd, mu = torch.std_mean(x[mask], 0)
    sd = sd.clamp(min=0.02)
    x = ((x - mu) / sd).clamp_(-6, 6)
    base = y[fit[:, None] & m[:, :, 1]][:, 1:3].mean(0).cpu().numpy()
    net = Wrist(x.shape[-1]).to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0016, weight_decay=0.007)
    steps = a.preview or 2400
    cycle = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00016)
    print("fit", int(idx.numel()), "mean", base, flush=True)
    for n in range(steps):
        ids = idx[torch.randint(len(idx), (64,), device=a.device)]
        opt.zero_grad(set_to_none=True)
        out, _ = net(x[ids])
        err = loss(out, m[ids], y[ids])
        err.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        cycle.step()
        if (n + 1) % 400 == 0:
            print(n + 1, float(err), flush=True)
    net.eval()
    results = {}
    with torch.inference_mode():
        for k, mask in (("training", fit), ("practice", check)):
            if k == "practice" and a.preview:
                continue
            rows = torch.where(mask)[0]
            p = torch.cat([net(x[b])[0].cpu() for b in rows.split(128)]).numpy()
            results[k] = result(p, m[rows].cpu().numpy(), y[rows].cpu().numpy(), base)
    summaries = results["practice" if not a.preview else "training"]
    passed_check = not a.preview and passed(summaries)
    spec = dict(
        format=VERSION,
        cfg=net.cfg,
        steps=steps,
        seed=SEED,
        passed=passed_check,
        fitGames=sorted(set(games[fit].tolist())),
        sources=[run.digest(f) for f in a.inputs],
    )
    with a.report.open("x", encoding="utf8") as f:
        json.dump(dict(spec=spec, results=results), f, indent=2, allow_nan=False)
    if not a.preview:
        with a.model.open("xb") as f:
            np.savez(
                f,
                keep=np.frombuffer(json.dumps(spec).encode(), "u1"),
                mean=mu.cpu().numpy(),
                sd=sd.cpu().numpy(),
                **mind.arrays(net),
            )
    print("loss", summaries["brier"], summaries["constant"])
    print("motion", summaries["onRenewed"])
    print("passed", passed_check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("report", "model"):
        p.add_argument(name, type=Path)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--device", default="cpu")
    p.add_argument("--preview", type=int, default=0)
    train(p.parse_args())
