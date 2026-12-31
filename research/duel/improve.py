"""Learn the relative control value of alternative touches. Keep a separate calibration split."""

from pathlib import Path
import argparse
import json
import time
import numpy as np
import torch
from torch.nn import functional as F
from . import mind, adjust


def targets(y, error, accuracy):
    # Compare the same state and future opponent commands within each group.
    # A poor unaltered replay reduces confidence in all of its alternative arms.
    horizon = y.shape[1]
    weight = torch.linspace(1.20, 0.62, horizon, device=y.device)[None, :]
    weight = weight * (0.31 + 0.69 * accuracy) * (0.33 + 0.67 * torch.exp(-2.5 * error))
    mean = (weight[:, :, None] * y).sum(1) / weight.sum(1, keepdim=True)
    diff = (mean - mean[:, :1]).clamp(-1.7, 1.7)
    rank = diff - 0.035 * torch.as_tensor(adjust.OPTIONS / 10, device=y.device).square().sum(-1)
    improve = rank.amax(-1)
    cost = (0.21 + weight.mean(-1)) * (
        0.36 + 1.5 * diff.abs().amax(-1).clamp(0, 1) + 0.94 * improve.clamp(0, 1)
    )
    return diff, (diff > 0.08).float(), (rank / 0.085).softmax(-1), cost


@torch.no_grad()
def compare(models, x, ix, who, target, settings):
    y = x[ix]
    z = tuple(torch.stack(r).mean(0) for r in zip(*(m(y) for m in models)))
    movement = adjust.action(z, **settings)
    pick = torch.cdist(3 * movement, torch.as_tensor(adjust.OPTIONS, device=y.device)).argmin(1)
    v = target[ix].gather(1, pick[:, None])[:, 0]
    for k in (0, 1, 2):
        a = who[ix] == k
        t = v[a]
        print(
            k,
            len(t),
            int((pick[a] > 0).sum()),
            round(float(t.mean()), 4),
            int((t > 0.04).sum()),
            int((t < -0.04).sum()),
            flush=True,
        )


def package(parent, dest, nets, mu, sd, info):
    with np.load(parent, allow_pickle=False) as f:
        out = dict(f)
    cfg = json.loads(out["settings"].tobytes())
    if cfg["format"] != "duel-press-1" or "counter" in cfg:
        raise ValueError("Supply one initial defender")
    cfg["counter"] = dict(nets=[m.cfg for m in nets], **info)
    out["settings"] = np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1")
    out.update(wmu=mu.cpu().numpy(), wsd=sd.cpu().numpy())
    for j, m in enumerate(nets):
        out.update(mind.arrays(m, f"judge{j}."))
    with dest.open("xb") as f:
        np.savez_compressed(f, **out)


def learn(a):
    torch.manual_seed(a.seed)
    if a.device == "cuda":
        torch.set_float32_matmul_precision("high")
    start = time.monotonic()
    q = []
    for path in a.sources:
        with np.load(path, allow_pickle=False) as f:
            if not np.array_equal(f["options"], adjust.OPTIONS):
                raise ValueError("Wrong moves")
            if not np.isin(f["route"][:, 0], [i for i in range(1, 41) if i % 8]).all():
                raise ValueError("Outside training")
            q.append({k: f[k] for k in ("x", "route", "reward", "proxy", "error", "truth", "who")})
    d = {k: torch.as_tensor(np.concatenate([b[k] for b in q]), device=a.device) for k in q[0]}
    x = d["x"]
    cal = d["route"][:, 0] % 7 == 0
    fit = torch.where(~cal)[0]
    check = torch.where(cal)[0]
    if not len(fit) or not len(check):
        raise ValueError("Need both training and calibration games")
    mu = x[fit].double().mean(0).float()
    sd = x[fit].double().std(0).float().clamp(min=0.04)
    x = ((x - mu) / sd).clamp(-6, 6)
    value, profitable, policy, weight = targets(
        d["reward"], d["error"], (d["proxy"] == d["truth"]).float()
    )
    print("fit", len(fit), "calibration", len(check), flush=True)
    settings = dict(gain=a.gain, sharp=a.sharp, penalty=a.penalty, threshold=a.threshold)
    nets = []
    for j in range(a.models):
        net = adjust.Judge(x.shape[-1], a.width).to(a.device)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.035)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0025, pct_start=0.08, total_steps=a.steps)
        for step in range(a.steps):
            idx = fit[torch.randint(len(fit), (a.batch,), device=a.device)]
            state = x[idx]
            estimate, likely, order = net(state)
            er = F.smooth_l1_loss(estimate, value[idx], reduction="none", beta=0.14)
            v = (er * (1.0 + 1.2 * profitable[idx])).mean(1)
            p = F.binary_cross_entropy_with_logits(likely, profitable[idx], reduction="none").mean(1)
            qloss = F.cross_entropy(order, policy[idx], reduction="none")
            loss = ((v * 3.2 + p * 0.55 + qloss * 0.38) * weight[idx]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
        print(
            "fit member",
            j + 1,
            round(float(loss.detach()), 4),
            round(time.monotonic() - start, 2),
            flush=True,
        )
        nets.append(net.eval())
    compare(nets, x, check, d["who"], value, settings)
    info = dict(
        attack=a.attack, chase=a.chase, settings=settings, steps=a.steps, seed=a.seed, examples=len(fit)
    )
    package(a.parent, a.dest, nets, mu, sd, info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=68424)
    p.add_argument("--width", type=int, default=144)
    p.add_argument("--batch", type=int, default=768)
    p.add_argument("--models", type=int, default=3)
    p.add_argument("--steps", type=int, default=1350)
    p.add_argument("--gain", type=float, default=1.12)
    p.add_argument("--threshold", type=float, default=0.02)
    p.add_argument("--sharp", type=float, default=1.50)
    p.add_argument("--penalty", type=float, default=0.045)
    p.add_argument("--attack", type=float, default=1.0)
    p.add_argument("--chase", type=float, default=1.0)
    learn(p.parse_args())
