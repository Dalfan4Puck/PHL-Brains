"""Supervise custody, current and next impulses, and the route of the puck using paired practice."""

import argparse
from hashlib import sha256
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from .data import expand
from .mind import HORIZONS, SCALES, Reader, perception, past, forecast, save, summary


def pack(q, device):
    index = q["row"][:, 0]
    if not np.isin(index, range(1, 41)).all() or not np.array_equal(index[::2], index[1::2]):
        raise ValueError("Expected paired training data")
    fit = index % 8 != 0
    ok = q["valid"].copy()
    ok[:, 0] = False
    o = expand(q["view"])
    x = perception(o, past(o, 1), past(o, 3))
    use = x[ok & fit[:, None]].astype("d")
    mu = use.mean(0).astype("f")
    sd = use.std(0).clip(0.04).astype("f")
    del use
    x = ((x - mu) / sd).clip(-6, 6)
    side = np.arange(len(index)) ^ 1
    touch = np.concatenate([q["touch"], q["touch"][side]], -1)
    route = forecast(o) / SCALES[:, None]
    end = q["valid"].sum(1)
    diff = end[:, None] - np.arange(ok.shape[1])
    live = (diff[:, :, None] > np.array(HORIZONS)) & ok[:, :, None]
    alive = (diff[:, :, None] >= np.array([1, 1, 5, 13] * 2)) & ok[:, :, None]

    def make(x, dtype=torch.float32):
        return torch.as_tensor(x, dtype=dtype, device=device)

    batch = dict(
        x=make(x),
        owner=make(q["owner"], torch.long),
        mask=make(ok),
        touch=make(touch),
        route=make(route),
        live=make(live),
        alive=make(alive),
    )
    return batch, mu, sd, fit


def select(b, i):
    return {k: v[i] for k, v in b.items()}


def loss(y, d):
    def value(x, mask):
        return (x * mask).sum() / mask.sum().clamp_min(1)

    score = F.cross_entropy(y[:, :, :3].transpose(1, 2), d["owner"], reduction="none")
    t = F.binary_cross_entropy_with_logits(y[:, :, 3:11], d["touch"], reduction="none")
    f = F.smooth_l1_loss(
        y[:, :, 11:].reshape(*y.shape[:2], -1, 2), d["route"], reduction="none", beta=0.3
    ).sum(-1)
    return value(score, d["mask"]) + 0.5 * value(t, d["alive"]) + 0.42 * value(f, d["live"])


@torch.no_grad()
def check(model, d):
    y = model(d["x"])[0]
    pred = summary(y)[:, :, :3].argmax(2)
    ix = d["mask"] > 0
    mat = torch.bincount((3 * d["owner"] + pred)[ix], minlength=9).reshape(3, 3)
    x = mat.float()
    p = x[2, 2] / x[:, 2].sum().clamp_min(1)
    r = x[2, 2] / x[2].sum().clamp_min(1)
    delta = y[:, :, 11:].reshape(*y.shape[:2], -1, 2) - d["route"]
    err = (delta.norm(dim=-1) * d["live"]).sum((0, 1)) / d["live"].sum((0, 1))
    return dict(
        loss=float(loss(y, d)),
        matrix=mat.tolist(),
        acc=float(x.diag().sum() / x.sum()),
        precision=float(p),
        recall=float(r),
        error=(err.cpu().numpy() * SCALES).round(4).tolist(),
    )


def train(src, out, steps, device, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    if device == "cuda":
        print(torch.cuda.get_device_name(), flush=True)
    with np.load(src, allow_pickle=False) as f:
        q = dict(f)
    batch, mu, sd, fit = pack(q, device)
    tr = torch.as_tensor(np.flatnonzero(fit), device=device)
    test = select(batch, torch.as_tensor(np.flatnonzero(~fit), device=device))
    print(len(tr), int(batch["mask"][tr].sum()), len(mu), flush=True)
    model = Reader(len(mu)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, fused=(device == "cuda"))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0025, steps, pct_start=0.08, cycle_momentum=False)
    start = time.monotonic()
    for k in range(steps):
        i = tr[torch.randint(len(tr), (120,), device=device)]
        d = select(batch, i)
        y = model(d["x"])[0]
        objective = loss(y, d)
        opt.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (k + 1) % 400 == 0 or k == steps - 1 or k == 49:
            stats = check(model, test)
            print(
                k + 1, round(time.monotonic() - start, 1), round(objective.item(), 4), stats, flush=True
            )
    notes = dict(
        training=sha256(src.read_bytes()).hexdigest(),
        steps=steps,
        seed=seed,
        check=stats,
        fit=int(batch["mask"][tr].sum()),
    )
    save(out, model, mu, sd, notes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--seed", type=int, default=40931)
    a = p.parse_args()
    train(a.source, a.out, a.steps, a.device, a.seed)
