"""Calibrate a late sweep against physical practice. No privileged inputs at play time.

The teaching target uses the measured two-decision delay between wrist requests
and the blade. It can use future positions in practice. The student learns
when the blade could reach a contested puck and where to send its next request.
"""

from pathlib import Path
import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from research.mentor import student
from . import actor, mind, poise


class Sweep(nn.Module):
    def __init__(self, inputs, width=144):
        super().__init__()
        self.cfg = dict(inputs=inputs, width=width)
        self.layers = nn.Sequential(
            nn.Linear(inputs, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Dropout(0.035),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 8),
        )

    def forward(self, x):
        return self.layers(x)


def read(values, spec):
    model = Sweep(**spec["cfg"])
    model.load_state_dict({k: torch.from_numpy(values["sweep." + k]) for k in model.state_dict()})
    return model.eval(), values["swmu"], values["swsd"], spec


def suggest(bundle, x, old, p, ours, late):
    """One legal response. Return control immediately on a catch."""
    net, mu, sd, spec = bundle
    raw = net(torch.from_numpy(((x - mu) / sd).clip(-6, 6)))[0]
    can, soon, tap, secure = map(float, raw[4:].sigmoid())
    certainty = min(1.0, max(0.0, (p - 0.25) * 2.3)) * max(0.0, 1.0 - 2.5 * ours)
    opening = min(1.0, max(0.0, (max(can, 0.83 * soon) - 0.09) * 1.8))
    urgency = min(1.0, max(0.0, (late - 0.12) * 1.4))
    weight = certainty * opening * urgency * spec["gain"]
    step = raw[:2].numpy().clip(-1.1, 1.1)
    proposal = old[0, 1:] + step * student.SCALE[1:]
    return proposal, weight, [can, soon, tap, secure, weight]


def target(o, prior, q):
    """Actual wrist requests and physical responses in the mirrored player frame."""
    t = o.shape[1]
    clock = np.arange(t)

    # A thread of our own poses. No training target can reach into a different play.
    def future(x, j):
        return x[:, np.minimum(clock + j, t - 1)]

    h = o[..., 10]
    cmd = q["controls"][:, :, 1]
    side = np.stack((np.ones_like(h), h), -1)
    prev = prior[..., 6:8] * side
    actual = cmd[..., 6:8] * side
    own = q["owner"] == 1
    tap = q["touch"][:, :, 2]
    valid = q["valid"]
    # Put the blade through the puck from its current side. Prefer a
    # clearing angle away from the opponent when either edge is available.
    x = o[..., 15] * h + 0.5
    z = o[..., 16] - 0.30
    r = np.hypot(x, z)
    height = o[..., 18]
    angle = np.rad2deg(np.arctan2(x, z))
    bx = o[..., 24] * h + 0.5
    bz = o[..., 25] - 0.30
    blade = np.rad2deg(np.arctan2(bx, bz))
    shaft = np.rad2deg(np.arccos((np.hypot(bx, bz) / 2.50).clip(0, 1)))
    can = (r < 2.72) & (r > 0.47) & (abs(angle) < 100) & (height < 0.36) & valid
    soon = np.logical_or.reduce([future(can, k) for k in range(2, 10)])
    now = np.logical_or.reduce([future(can, k) for k in range(1, 5)])
    stable = np.logical_or.reduce([future(own, k) & future(valid, k) for k in range(1, 12)])
    # Current request has its strongest correspondence to blade pose two
    # decisions later. Correct only repeatable lag, ignoring big deflections.
    dy = (future(blade, 2) - actual[..., 1]).clip(-4, 4)
    dp = (future(shaft, 2) - actual[..., 0]).clip(-3, 3)
    a = 0.74 * future(angle, 2) + 0.26 * future(angle, 3)
    radius = 0.74 * future(r, 2) + 0.26 * future(r, 3)
    # Aim the end of the working blade into the last half metre of reach.
    # Its centre need not reach the centre of the disk to make contact.
    floor = 31.6 - 0.285 * future(o[..., 4], 2).clip(0, 9)
    desired = np.rad2deg(np.arccos(((radius + 0.045) / 2.5).clip(0.16, 1)))
    pitch = np.maximum(floor, desired - 0.55 * dp)
    away = (o[..., 15] - o[..., 80] - 0.1 * o[..., 84]) * h
    across = np.tanh((a - prev[..., 1]) * 0.19 + 0.61 * away)
    yaw = a - 0.52 * dy + 3.9 * across * (1.0 - 0.55 * (radius - 1.8).clip(0, 1))
    out = np.stack((pitch, yaw.clip(-92.5, 92.5)), -1)
    # Fit the direct motion especially closely when it did regain the puck.
    # The wider set of near misses supplies the response for new angles.
    recovered = tap & stable
    expert = (0.63 * recovered + 0.23 * (tap & ~stable))[..., None].astype("f")
    request = out + (actual - out) * expert
    delta = (request - prev) / student.SCALE[1:]
    aim = ((out - prev) / np.array([28.0, 48.0], "f")).clip(-1.8, 1.8)
    return np.concatenate(
        [delta.clip(-1.12, 1.12), aim, np.stack([now, soon, tap, recovered], -1)], -1
    ).astype("f")


def examples(files, reader, device):
    for x, o, old, pred, q in poise.scenes(files, reader, device):
        true = q["owner"] == 2
        active = (true | (pred[..., 2] > 0.18)) & (o[..., 17] < 8.0)
        valid = q["valid"].sum(1)[:, None] - np.arange(o.shape[1])
        good = active & (valid > 4)
        y = target(o, old, q)
        w = (0.45 + 0.55 * true) * (0.42 + 0.58 * y[..., 5]) * (1 + 0.8 * y[..., 6] + 0.64 * y[..., 7])
        i, t = np.nonzero(good)
        yield [
            torch.as_tensor(z, device=device)
            for z in (x[i, t], y[i, t], w[i, t].astype("f"), q["row"][i, 0], true[i, t], valid[i, t])
        ]


def learn(a):
    torch.manual_seed(a.seed)
    if a.device == "cuda":
        torch.set_float32_matmul_precision("high")
    base = actor.load(a.parent)
    if base[13] is None:
        raise ValueError("Expected the backchecking skater")
    x, y, w, game, real, valid = [torch.cat(z) for z in zip(*examples(a.files, base[0], a.device))]
    val = game % 7 == 0
    fit = torch.where(~val)[0]
    if not len(fit) or not val.any():
        raise ValueError("Need separate fit and diagnostic games")
    mu = x[fit].double().mean(0).float()
    sd = x[fit].double().std(0).float().clamp_min(0.05)
    x = ((x - mu) / sd).clamp(-6, 6)
    net = Sweep(x.shape[-1]).to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0023, weight_decay=0.032)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0023, total_steps=a.steps, pct_start=0.09)
    print(
        "fit",
        len(fit),
        "read as theirs",
        int(real[fit].sum()),
        "eligible",
        int(y[fit, 4].sum()),
        "next contact",
        int(y[fit, 6].sum()),
        "recovery",
        int(y[fit, 7].sum()),
        flush=True,
    )
    for _ in range(a.steps):
        j = fit[torch.randint(len(fit), (1024,), device=a.device)]
        z = net(x[j])
        step = F.smooth_l1_loss(z[:, :2], y[j, :2], beta=0.19, reduction="none").mean(1)
        guide = F.smooth_l1_loss(z[:, 2:4], y[j, 2:4], beta=0.24, reduction="none").mean(1)
        prob = F.binary_cross_entropy_with_logits(z[:, 4:], y[j, 4:], reduction="none").mean(1)
        loss = ((step + 0.33 * guide) * w[j] + 0.62 * prob * (valid[j] / 12).clamp(0.25, 1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.4)
        opt.step()
        sched.step()
    with torch.inference_mode():
        test = val & real & (valid > 10)
        z = net.eval()(x[test])
        go = z[:, 4].sigmoid() > 0.5
        label = y[test, 4] > 0.5
        err = (z[:, :2] - y[test, :2]).abs()[label].mean(0)
        print(
            "diagnostic",
            len(label),
            "reach",
            int(label.sum()),
            "pred",
            int(go.sum()),
            "matched",
            int((label & go).sum()),
            "delta MAE degrees",
            err.cpu().numpy() * student.SCALE[1:],
            flush=True,
        )
    with np.load(a.parent, allow_pickle=False) as f:
        d = dict(f)
    cfg = json.loads(d["settings"].tobytes())
    if "sweep" in cfg:
        raise ValueError("Already calibrated")
    cfg["sweep"] = dict(cfg=net.cfg, gain=a.gain, seed=a.seed, steps=a.steps, fit=len(fit))
    d.update(mind.arrays(net, "sweep."))
    d.update(
        swmu=mu.cpu().numpy(),
        swsd=sd.cpu().numpy(),
        settings=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1"),
    )
    with a.dest.open("xb") as f:
        np.savez_compressed(f, **d)
    actor.load(a.dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["parent", "dest"]:
        p.add_argument(key, type=Path)
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--gain", type=float, default=0.88)
    p.add_argument("--seed", type=int, default=703194)
    p.add_argument("--steps", type=int, default=2150)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    learn(p.parse_args())
