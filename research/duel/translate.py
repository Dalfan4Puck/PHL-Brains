"""Infer a smooth wrist request from a short path in the skater's frame.

Only the future motion used to fit the inverse model comes from a tape.
An active skater receives a forecast in that same frame from its own sensors.
"""

import argparse
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from research.mentor import student
from . import battles, coast, imitate, mind, motion, run


def state(o, one, three, prior, feet, roll, phase):
    flip = student.flip(o[:, 10])
    cmd = prior * flip
    hand = flip[:, :2]
    here = battles.pos(o)
    old = battles.pos(one)
    rate = battles.pos(three)
    wrist = (o[:, 27:29] - o[:, 3:5]) * hand
    current = o[:, 3:5] * hand
    delta = mind.rot(three, o, three[:, 3:5]) - o[:, 3:5]
    aim = motion.wrist_map(cmd)
    dur = np.asarray(phase) % 3
    return np.column_stack(
        [
            current,
            o[:, 5:10],
            here,
            wrist,
            delta * hand,
            30 * (here - old),
            10 * (here - rate),
            cmd,
            aim,
            aim - here[:, :2],
            feet[:, 0] * hand[:, 0],
            feet[:, 1:5],
            roll * hand[:, 0],
            np.eye(3, dtype="f")[dur],
        ]
    ).astype("f")


def pieces(o, d):
    clock = np.arange(o.shape[1])[None, :]
    mask = (clock >= 3) & (clock + max(battles.FUTURE) < d["valid"].sum(1, keepdims=True))
    mask &= (o[..., 9] < 0.5) & (o[..., 17] < 6) & (o[..., 82] < 10) & (o[..., 18] < 0.75)
    # Older recordings occasionally jump across a reset. Discard the whole
    # prediction target and its input history when a step exceeds the live caps.
    u = d["controls"][:, :, 1, 5:8]
    jump = np.any(abs(np.diff(u, axis=1)) > student.LIMIT + 1e-4, axis=2)
    over = (u < student.LO - 1e-4).any(-1) | (u > student.HI + 1e-4).any(-1)
    jump = np.column_stack([np.zeros(len(u), bool), jump]) | over
    count = np.cumsum(jump, axis=1)
    i, t = np.where(mask)
    clear = count[i, t + max(battles.FUTURE)] == count[i, t - 3]
    i, t = i[clear], t[clear]
    actions = d["controls"][i, t, 1]
    prev = d["controls"][i, t - 1, 1, 5:8]
    obs = o[i, t]
    flip = student.flip(obs[:, 10])
    inp = state(obs, o[i, t - 1], o[i, t - 3], prev, actions[:, :5], actions[:, 5], t)
    dest = battles.path(obs, o[i[:, None], t[:, None] + battles.FUTURE])
    delta = (actions[:, 5:8] - prev) * flip
    close = (o[i, t, 29] < 1.35) & (o[i, t, 82] < 5.0)
    if (abs(delta[:, 1:]) - student.LIMIT[1:] > 1e-4).any():
        raise ValueError("Action above the rate limit")
    return dict(x=inp, y=delta[:, 1:] / student.LIMIT[1:], g=d["row"][i, 0], close=close, m=dest)


class Inverse(nn.Module):
    def __init__(self, n, look=True, width=128):
        super().__init__()
        self.cfg = dict(n=n, look=look, width=width)
        self.net = nn.Sequential(
            nn.Linear(n + 9, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 2),
        )
        self.register_buffer("scale", torch.tensor(imitate.SIGMA))
        self.look = look

    def forward(self, x, plan):
        z = (plan / self.scale).clamp(-6, 6) if self.look else torch.zeros_like(plan)
        return self.net(torch.cat([x, z.flatten(1)], 1)).tanh()


def train(a):
    table = []
    for o, r, d in coast.blocks(a.games):
        z = pieces(o, d)
        if len(z["g"]):
            table.append({k: torch.as_tensor(v, device=a.device) for k, v in z.items()})
    values = {k: torch.cat([v[k] for v in table]) for k in table[0]}
    del table
    x, hand, y, close, g = [values[name] for name in ("x", "m", "y", "close", "g")]
    learn = g % 7 != 0
    mu = x[learn].double().mean(0).float()
    sd = x[learn].double().std(0).float().clamp_min(0.04)
    x = ((x - mu) / sd).clamp(-6, 6)
    print(int(learn.sum()), int((~learn).sum()), x.shape[1], flush=True)
    if not torch.isfinite(x).all() or learn.all() or not learn.any():
        raise ValueError("Invalid inverse practice")
    results = {}
    for look, name in [(False, "state"), (True, "path")]:
        torch.manual_seed(a.seed)
        model = Inverse(x.shape[-1], look).to(a.device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.035)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 0.003, total_steps=a.steps, pct_start=0.08)
        ids = torch.where(learn)[0]
        scale = torch.as_tensor(student.LIMIT[1:], device=a.device)
        for step in range(a.steps):
            k = ids[torch.randint(len(ids), (768,), device=a.device)]
            noise = torch.randn_like(hand[k]) * model.scale * 0.028
            pred = model(x[k], hand[k] + noise)
            weight = 0.85 + 0.45 * close[k] + 0.25 * y[k].abs().mean(1)
            loss = (F.smooth_l1_loss(pred, y[k], reduction="none", beta=0.15).mean(1) * weight).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.3)
            opt.step()
            sch.step()
            if (step + 1) % 1500 == 0:
                print(name, step + 1, float(loss.detach()), flush=True)
        model.eval()
        result = results[name] = {}
        with torch.no_grad():
            for label, use in (("all", ~learn), ("near", ~learn & close)):
                pred = model(x[use], hand[use])
                err = (pred - y[use]) * scale
                ref = y[use] * scale
                active = ref[:, 1].abs() > 6
                result[label] = dict(
                    n=len(err),
                    error=err.abs().mean(0).tolist(),
                    idle=ref.abs().mean(0).tolist(),
                    large=int(active.sum()),
                    direction=float(((ref[active, 1] * pred[active, 1]) > 0).float().mean()),
                )
                print(name, label, result[label], flush=True)
    good = np.all(np.array(results["path"]["near"]["error"]) < results["state"]["near"]["error"])
    info = dict(
        cfg=model.cfg,
        seed=a.seed,
        steps=a.steps,
        passed=bool(good),
        games=[run.digest(p) for p in a.games],
        future=battles.FUTURE,
    )
    with a.report.open("x", encoding="utf8") as f:
        json.dump(dict(spec=info, checks=results), f, allow_nan=False, indent=2)
    if not good:
        return
    with a.dest.open("xb") as f:
        np.savez_compressed(
            f,
            inverse=np.frombuffer(json.dumps(info, sort_keys=True).encode(), "u1"),
            mu=mu.cpu().numpy(),
            sd=sd.cpu().numpy(),
            **mind.arrays(model),
        )


def read(data, meta, prefix=""):
    model = Inverse(**meta["cfg"])
    model.load_state_dict({k: torch.from_numpy(data[prefix + k]) for k in model.state_dict()})
    return model.eval(), torch.from_numpy(data[prefix + "mu"]), torch.from_numpy(data[prefix + "sd"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("games", nargs="+", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=7650)
    p.add_argument("--steps", type=int, default=3400)
    torch.set_num_threads(1)
    train(p.parse_args())
