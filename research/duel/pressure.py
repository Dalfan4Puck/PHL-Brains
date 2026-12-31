"""Learn the chance of keeping the puck through the next challenge.

Each observation uses the same information as entry.features. True
poses from the paired player only enter the retrospective losses.
"""

from pathlib import Path
import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import actor, anticipate, coast, contest, mind, run

STEPS = (6, 12, 24)
FIELDS = "own rival swept pressureCarry keep winBack nextTouch rivalTouch gate".split()


def batch(o, opponent, d, reader, device):
    valid = d["valid"]
    stamp = d["row"][:, 0]
    # This also checks that the observed blade at t+3 matches the actual
    # blade of the paired opponent at t, in the right coordinate system.
    anticipate.labels(o, valid)
    width = o.shape[1]
    times = np.arange(width)
    take = valid & (times >= 3) & (times + max(STEPS) < valid.sum(1, keepdims=True))
    take &= (o[..., 9] < 0.5) & (o[..., 17] < 6.3) & (o[..., 82] < 9.0) & (o[..., 18] < 0.55)
    i, t = np.where(take)
    if not len(t):
        return None
    view = o[i, t]
    old = mind.past(o, 1)
    earlier = mind.past(o, 3)
    model, mu, sd, _ = reader
    x = mind.perception(o, old, earlier)
    with torch.no_grad():
        logits = model(torch.as_tensor(((x - mu) / sd).clip(-6, 6), device=device))[0]
        belief = mind.summary(logits).cpu().numpy()[i, t]
    previous = d["controls"][i, t - 1, 1]
    initial = d["controls"][i, t, 1, :5].copy()
    initial[:, 0] *= view[:, 10]
    scene = actor.scene(view, old[i, t], earlier[i, t], belief, previous)
    features = np.column_stack([contest.geometry(view), initial, belief[:, :11], scene]).astype("f")
    # Opposite attack axes. Rotate the true blade relative to the puck
    # into the initial body frame when measuring prediction accuracy.
    flip = np.column_stack([view[:, 10], np.ones(len(view), "f")])
    last = opponent
    actual_tip = last[..., 24:26] - last[..., 15:17]
    horizontal = last[..., 29]
    gap = np.linalg.norm(last[..., 11:13] + o[..., 11:13], axis=2)
    near = (horizontal < 1.25) | (gap < 3)
    fast = np.linalg.norm(o[..., 3:5], axis=2) >= 4
    own = d["owner"] == 1
    rival = d["owner"] == 2
    target = []
    trajectory = []
    label = []
    # Touch labels cover 150 ms starting four decisions (~133 ms)
    # before each horizon. Future contacts never feed the player.
    touch = d["touch"][:, :, 2]
    for k in STEPS:
        future = t[:, None] + np.arange(1, k + 1)
        sl = (i[:, None], future)
        us = own[sl]
        them = rival[sl]
        speed = fast[sl]
        close = near[sl]
        arrive = t + k - 4
        target.append(
            np.column_stack(
                [
                    us.mean(1),
                    them.mean(1),
                    (us & speed).mean(1),
                    (us & speed & close).mean(1),
                    us.all(1),
                    us[:, -1] & ~own[i, t],
                    touch[i, arrive],
                    touch[i ^ 1, arrive],
                    close.any(1),
                ]
            )
        )
        vec = -mind.rot(last[i, t + k], view, actual_tip[i, t + k]) * flip
        trajectory.append(vec)
        label.append(horizontal[i, t + k] < 1.25)
    body, tip, speed = mind.relative(view)
    rel = tip - view[:, 15:17]
    change = speed - view[:, 19:21]
    extrapolate = np.stack([(rel + change * k / 30.0) * flip for k in STEPS], axis=1)
    return dict(
        x=features,
        y=np.stack(target, 1).astype("f"),
        g=stamp[i],
        gap=np.stack(trajectory, 1).astype("f"),
        ref=extrapolate.astype("f"),
        near=np.stack(label, 1),
        who=d["owner"][i, t],
    )


class Pressure(nn.Module):
    def __init__(self, inputs=210, width=128, latent=48):
        super().__init__()
        self.cfg = dict(inputs=inputs, width=width, latent=latent)
        self.state = nn.Sequential(
            nn.Linear(inputs, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, latent),
            nn.LayerNorm(latent),
            nn.SiLU(),
        )
        self.score = nn.Linear(latent, len(STEPS) * len(FIELDS))
        self.gap = nn.Linear(latent, len(STEPS) * 2)
        self.near = nn.Linear(latent, len(STEPS))

    def forward(self, x):
        z = self.state(x)
        y = self.score(z).reshape(-1, len(STEPS), len(FIELDS))
        return z, y, self.gap(z).reshape(-1, len(STEPS), 2), self.near(z)


def scaled(raw, mean, sd):
    # The current skating choice cannot leak the old policy's plan into
    # the estimate of pre-decision pressure.
    x = ((raw - mean) / sd).clamp(-5, 5)
    x[:, 53:58] = 0
    return x


@torch.no_grad()
def diagnostic(net, x, d, fit):
    ids = torch.nonzero(~fit).flatten()
    terms = [net(x[i]) for i in ids.split(1024)]
    _, y, offset, near = [torch.cat(t, 0) for t in zip(*terms)]
    y = y.sigmoid()
    gap = offset * 3.0
    near = near.sigmoid()

    def norm(v):
        return torch.linalg.vector_norm(v, dim=-1)

    chance = d["y"][fit].double().mean(0).float()
    result = {}
    for role, n in (("current", 1), ("opponent", 2), ("loose", 0)):
        mask = d["who"][ids] == n
        if not mask.any():
            continue
        i = ids[mask]
        true = d["y"][i]

        def loss(pred):
            return (true - pred).square().mean(0).cpu().tolist()

        prior = d["y"][fit & (d["who"] == n)]
        if not len(prior):
            raise ValueError("Missing practice situation")
        result[role] = dict(
            n=len(i),
            brier=loss(y[mask]),
            constant=loss(chance),
            conditional=loss(prior.double().mean(0).float()),
            gap=norm(gap[mask] - d["gap"][i]).median(0).values.tolist(),
            velocity=norm(d["ref"][i] - d["gap"][i]).median(0).values.tolist(),
            close=(near[mask] - d["near"][i].float()).square().mean(0).tolist(),
        )
    return result


def load(f, prefix, config):
    model = Pressure(**config)
    model.load_state_dict({k: torch.from_numpy(f[prefix + k]) for k in model.state_dict()})
    return model.eval(), torch.from_numpy(f[prefix + "mu"]), torch.from_numpy(f[prefix + "sd"])


@torch.no_grad()
def cues(bundle, raw):
    model, mu, sd = bundle
    embedding, value, gap, near = model(scaled(raw, mu, sd))
    return torch.cat([embedding, value.sigmoid().flatten(1), gap.flatten(1), near.sigmoid()], 1)


def learn(a):
    reader = mind.load(a.reader)
    reader[0].to(a.device)
    memory = []
    for o, rival, d in coast.blocks(a.inputs, extra=("touch",)):
        z = batch(o, rival, d, reader, a.device)
        if z:
            memory.append({k: torch.as_tensor(v, device=a.device) for k, v in z.items()})
    if not memory:
        raise ValueError("Need paired training data")
    d = {k: torch.cat([v[k] for v in memory]) for k in memory[0]}
    del memory
    train = d["g"] % 7 != 0
    ids = torch.where(train)[0]
    if not train.any() or train.all():
        raise ValueError("Expected whole practice games to hold out")
    raw = d.pop("x")
    mean = raw[train].double().mean(0).float()
    sd = raw[train].double().std(0).float().clamp_min(0.045)
    x = scaled(raw, mean, sd)
    del raw
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite view")
    torch.manual_seed(a.seed)
    model = Pressure(x.shape[1]).to(a.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.03)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 0.003, total_steps=a.steps, pct_start=0.075)
    print("training", len(ids), "diagnostic", int((~train).sum()), a.device, flush=True)
    for step in range(a.steps):
        k = ids[torch.randint(len(ids), (768,), device=a.device)]
        _, logits, gap, near = model(x[k] + 0.012 * torch.randn_like(x[k]))
        pressure = F.binary_cross_entropy_with_logits(logits, d["y"][k])
        contact = F.binary_cross_entropy_with_logits(near, d["near"][k].float())
        track = F.smooth_l1_loss(gap, (d["gap"][k] / 3).clamp(-3, 3), beta=0.14)
        loss = pressure + 0.34 * contact + 0.37 * track
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.75)
        opt.step()
        sch.step()
        if step % 500 == 0:
            print(step, round(float(loss.detach()), 5), flush=True)
    result = diagnostic(model.eval(), x, d, train)
    if not all(np.isfinite(z).all() for z in (r["brier"] for r in result.values())):
        raise ValueError("Diverged")
    meta = dict(
        cfg=model.cfg,
        seed=a.seed,
        steps=a.steps,
        times=STEPS,
        fields=FIELDS,
        training=len(ids),
        held=int((~train).sum()),
        reader=run.digest(a.reader),
    )
    for name, t in result.items():
        print(
            name,
            t["n"],
            "rival touch",
            t["brier"][0][7],
            t["constant"][0][7],
            "position",
            t["gap"][0],
            t["velocity"][0],
            flush=True,
        )
    with a.report.open("x", encoding="utf8") as f:
        json.dump(dict(meta=meta, checks=result), f, indent=2, allow_nan=False)
    pack = mind.arrays(model)
    pack.update(mu=mean.cpu().numpy(), sd=sd.cpu().numpy())
    with a.dest.open("xb") as f:
        np.savez_compressed(
            f, description=np.frombuffer(json.dumps(meta, sort_keys=True).encode(), "u1"), **pack
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("reader", "dest", "report"):
        p.add_argument(name, type=Path)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--seed", type=int, default=281046)
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    learn(p.parse_args())
