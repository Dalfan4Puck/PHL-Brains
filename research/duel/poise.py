"""Recognize when a carry is secure and when turning away is worth the risk.

Students learn the conjunction from contested practice. Only the ordinary
player view and the already deployed beliefs are available during the shift.
"""

from pathlib import Path
import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import actor, data, mind
from research.mentor import student


class Carry(nn.Module):
    def __init__(self, inputs, width=96, memory=56):
        super().__init__()
        self.cfg = dict(inputs=inputs, width=width, memory=memory)
        self.eyes = nn.Sequential(
            nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )
        self.rnn = nn.GRU(width, memory, batch_first=True)
        self.readout = nn.Sequential(nn.Linear(width + memory, width), nn.SiLU(), nn.Linear(width, 7))

    def forward(self, x, previous=None):
        a = self.eyes(x)
        y, state = self.rnn(a, previous)
        return self.readout(torch.cat([a, y], -1)), state


def read(values, spec):
    model = Carry(**spec["cfg"])
    model.load_state_dict({k: torch.from_numpy(values["poise." + k]) for k in model.state_dict()})
    return model.eval(), values["pomu"], values["posd"], spec


def react(bundle, x, prior):
    model, mu, sd, cfg = bundle
    mem, last = prior if prior is not None else (None, 0.0)
    raw, hidden = model(torch.from_numpy(((x - mu) / sd).clip(-6, 6))[:, None], mem)
    y = raw[0, 0].sigmoid().numpy()
    # Avoid chattering at a decision boundary. A genuine change of
    # possession still exits via the main reader on the same decision.
    score = max(float(y[0]), 0.83 * last)
    return (hidden, score), score >= cfg["minimum"], y


def teacher(o, q):
    """Labels are restricted to one player's own uninterrupted practice row."""
    opponent = np.arange(len(o)) ^ 1
    valid = q["valid"]
    own = (q["owner"] == 1) & valid
    theirs = (q["owner"] == 2) & valid
    blade = o[opponent, :, 29]
    near = (o[opponent, :, 17] < 3.35) | (blade < 1.4)
    tick = np.arange(own.shape[1])
    held = np.where(own, tick - np.maximum.accumulate(np.where(own, -1, tick), axis=1), 0)
    secure = held >= 15
    fresh = (held >= 1) & (held <= 7)
    challenge = (q["touch"][opponent, :, 1] | near) & valid
    obstacle = (o[:, :, 36] < 1.0) | (np.minimum(o[:, :, 32], o[:, :, 35]) < 2.3)
    in_range = (o[:, :, 32] < 11.0) & (o[:, :, 31] > 0.0)
    j = np.minimum(tick[:, None] + np.arange(1, 22), len(tick) - 1)

    def soon(v, steps=21):
        return (v & valid)[:, j[:, :steps]].any(-1)

    threat = soon(challenge, 15) | soon(theirs)
    wall = soon(obstacle) | obstacle
    attack = soon(in_range, 15) | in_range
    moving = own & (o[:, :, 2] > 3.9)
    opportunity = secure & threat & ~wall & ~attack
    return np.stack(
        [opportunity, secure, fresh, threat, wall, attack, moving[:, j].mean(-1)], -1
    ).astype("f")


@torch.no_grad()
def scenes(files, reader, device):
    model, mu, sd, _ = reader
    model.to(device)
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            d = dict(z)
        game = d["row"][:, 0]
        if not np.isin(game, range(1, 41)).all() or (d["row"][::2, :2] != d["row"][1::2, :2]).any():
            raise ValueError("Wrong or unpaired games")
        use = np.flatnonzero(game % 8 != 0)
        for start in range(0, len(use), 256):
            ix = use[start : start + 256]
            q = {k: v[ix] for k, v in d.items()}
            o = data.expand(q["view"])
            one, three = mind.past(o, 1), mind.past(o, 3)
            cmd = q["controls"][:, :, 1]
            prior = mind.past(cmd, 1)
            prior[:, 0, :5] = 0
            prior[:, 0, 5:] = student.reset_wrist(o[:, 0]) * student.flip(o[:, 0, 10])
            state = mind.perception(o, one, three)
            pred = (
                mind.summary(model(torch.as_tensor(((state - mu) / sd).clip(-6, 6), device=device))[0])
                .cpu()
                .numpy()
            )
            x = actor.scene(o, one, three, pred, prior)
            yield x, o, prior, pred, q


def batches(files, reader, device):
    for x, o, _, _, q in scenes(files, reader, device):
        left = q["valid"].sum(1)[:, None] - np.arange(o.shape[1])
        valid = left > 0
        weights = np.where(
            valid, ((left / 19).clip(0.15, 1)) * (0.24 + 0.76 * (q["owner"] == 1)), 0
        ).astype("f")
        yield [torch.as_tensor(v, device=device) for v in (x, teacher(o, q), q["row"][:, 0], weights)]


def learn(a):
    torch.manual_seed(a.seed)
    if a.device == "cuda":
        torch.set_float32_matmul_precision("high")
    entry = actor.load(a.parent)
    if entry[8] is None:
        raise ValueError("Expected a protected carrier")
    x, y, g, w = [torch.cat(t) for t in zip(*batches(a.files, entry[0], a.device))]
    val = g % 7 == 0
    fit = torch.where(~val)[0]
    good = (w > 0) & ~val[:, None]
    mu = x[good].double().mean(0).float()
    sd = x[good].double().std(0).float().clamp_min(0.06)
    x = ((x - mu) / sd).clamp(-6.0, 6.0)
    net = Carry(x.shape[-1]).to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0024, weight_decay=0.025)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0024, total_steps=a.steps, pct_start=0.09)
    coeff = x.new_tensor([2.0, 1.0, 0.45, 0.65, 0.72, 0.64, 0.34])
    print(
        "windows",
        len(fit),
        int(good.sum()),
        "decisions",
        y[good].mean(0).cpu().numpy().round(3),
        flush=True,
    )
    for i in range(a.steps):
        j = fit[torch.randint(len(fit), (80,), device=a.device)]
        logits, _ = net(x[j])
        loss = F.binary_cross_entropy_with_logits(logits, y[j], reduction="none")
        cost = ((loss * coeff).sum(-1) * w[j]).mean()
        opt.zero_grad(set_to_none=True)
        cost.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()
    with torch.inference_mode():
        pred = net.eval()(x[val])[0].sigmoid()
        mask = w[val] > 0.5
        print("held out carrier", int(mask.sum()), flush=True)
        for floor in (0.16, 0.24, 0.31, 0.44):
            live = mask & (pred[..., 0] >= floor)
            print(floor, int(live.sum()), y[val][live].mean(0).cpu().numpy().round(3), flush=True)
    with np.load(a.parent, allow_pickle=False) as f:
        d = dict(f)
    spec = json.loads(d["settings"].tobytes())
    if "poise" in spec:
        raise ValueError("Already attached")
    spec["poise"] = dict(
        cfg=net.cfg, seed=a.seed, steps=a.steps, examples=int(good.sum()), minimum=a.minimum
    )
    d.update(mind.arrays(net, "poise."))
    d.update(
        settings=np.frombuffer(json.dumps(spec, sort_keys=True).encode(), "u1"),
        pomu=mu.cpu().numpy(),
        posd=sd.cpu().numpy(),
    )
    with a.dest.open("xb") as f:
        np.savez_compressed(f, **d)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--seed", type=int, default=27188)
    p.add_argument("--steps", type=int, default=2350)
    p.add_argument("--minimum", type=float, default=0.24)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    learn(p.parse_args())
