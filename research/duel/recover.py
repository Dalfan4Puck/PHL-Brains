"""Fine tune Student 6 from played contests, emphasizing the second touch under pressure."""

from pathlib import Path
import argparse
import copy
import numpy as np
import torch
from torch.nn import functional as F
from research.mentor import retouch, student
from . import data, run


def example(q):
    x, y, w, g = retouch.labels(q)
    z = data.collate(q)
    if not np.array_equal(z["row"][:, 0], g):
        raise ValueError("Wrong rows")
    o = data.expand(z["view"])
    n = len(o)
    other = np.arange(n) ^ 1
    speed = o[:, :, 2]
    gap = o[other, :, 29]
    held = z["owner"] == 1
    lost = z["owner"] == 2
    live = z["valid"]
    width = held.shape[1]

    def window(a, b):
        return (np.arange(width)[:, None] + np.arange(a, b)).clip(0, width - 1)

    prev = window(-8, 1)
    coming = window(1, 7)
    nexts = window(5, 19)
    renew = window(7, 17)
    prior = lost[:, prev].any(-1)
    pressure = (gap[:, prev].min(-1) < 1.4) | (o[:, :, 82] < 2.8)
    contest = prior | pressure
    clean = held & ~z["touch"][other, :, 1] & z["touch"][:, :, 1]
    move = held & (speed > 4.0)
    playthrough = (move[:, nexts] & live[:, nexts]).mean(-1)
    win = (held[:, nexts] & live[:, nexts]).mean(-1)
    out = (gap[:, nexts].mean(-1) - gap).clip(0, 1)
    nextclean = (clean[:, renew] & live[:, renew]).any(-1)
    go = (clean[:, coming] & live[:, coming]).any(-1)
    # Discount persistent cupping. At least one real gap in the pressure
    # between touches makes this a more useful lesson.
    separate = (~z["touch"][:, coming, 1]).any(-1)
    regain = prior & go & nextclean & (win > 0.70)
    protect = pressure & held & nextclean & (playthrough > 0.68) & (out > 0.3)
    signal = (
        1.0
        + contest * (0.46 + 1.35 * win)
        + nextclean * contest * (1.0 + 1.6 * playthrough + 0.64 * out)
    )
    signal += 2.6 * regain + 2.2 * protect + 1.15 * (contest & separate & nextclean)
    signal *= np.where(y[:, :, 39] > 0.5, 0.33, 1.0)
    w[:, :, 0] *= signal
    w[:, :, 0] *= np.where((o[:, :, 17] > 5.0), 0.30, 1.0)
    # Actual legal corrections earn credit only when the pupil got through
    # the opponent. Else keep the original lesson from Link.
    played = z["controls"][:, :, 1, 5:8] * student.flip(o[:, :, 10])
    old = played[:, np.maximum(0, np.arange(width) - 1)]
    old[:, 0] = student.reset_wrist(o[:, 0])
    change = played - old
    legal = (np.abs(change) < student.LIMIT + 0.001).all(-1)
    use = (regain | protect) & legal & live & (y[:, :, 39] < 0.5)
    y[:, :, :3][use] = change[use] / student.SCALE
    y[:, :, 28][use] = np.rint(change[use][:, 0]).clip(-1, 1) + 1
    return x, y, w, g, contest


def train(a):
    torch.manual_seed(a.seed)
    if a.device == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
    if run.digest(a.parent) != run.SIX:
        raise ValueError("Expected Student 6")
    net, mu, sd, info = student.load(a.parent)
    net.to(a.device)
    raw = []
    for folder in a.sources:
        files = sorted(folder.glob("ice-*/link-*.npz"))
        if not files:
            raise ValueError("No practice shifts")
        for path in files:
            with np.load(path, allow_pickle=False) as f:
                q = {k: f[k] for k in ("obs", "ctrl", "trace", "cuts", "tcuts", "coord")}
            raw.append(example(q))
    x, y, w, g, contest = (np.concatenate(r) for r in zip(*raw))
    if not np.isin(g, [i for i in range(1, 41) if i % 8]).all():
        raise ValueError("Only training games")
    x = ((x - mu) / sd).clip(-6, 6)
    x, y, w, c = [torch.from_numpy(t).to(a.device) for t in (x, y, w[..., 0], contest)]
    train = torch.as_tensor(np.flatnonzero(g % 7 != 0), device=x.device)
    hold = torch.as_tensor(np.flatnonzero(g % 7 == 0), device=x.device)
    print("sequences", len(train), len(hold), "under pressure", int((c[train] & (w[train] > 0)).sum()))

    def pass_cost(net, indices):
        pred = torch.cat([net(x[ix])[0] for ix in indices.split(96)])
        return pred, retouch.loss_per_step(pred, y[indices])

    with torch.no_grad():
        # Anchor the rest of the wrist to the previous version.
        ref, old = pass_cost(net.eval(), torch.arange(len(x), device=x.device))

        def check(v):
            return float((v * w[hold]).sum() / w[hold].sum())

        print("starting cost", check(old[hold]))
    opt = torch.optim.AdamW(net.parameters(), lr=0.00014, weight_decay=0.008, fused=a.device == "cuda")
    lr = torch.optim.lr_scheduler.OneCycleLR(opt, 0.00023, total_steps=a.steps, pct_start=0.16)
    best = 1e9
    for i in range(a.steps):
        net.train()
        ix = train[torch.randint(len(train), (64,), device=x.device)]
        p = net(x[ix] + 0.004 * torch.randn_like(x[ix]))[0]
        loss = retouch.loss_per_step(p, y[ix])
        bias = F.smooth_l1_loss(p[:, :, :3], ref[ix, :, :3], beta=0.08, reduction="none").mean(-1)
        # Small penalty on abruptly reversing the teacher's motion.
        jerk = F.smooth_l1_loss(
            p[:, 1:, 1:3] - p[:, :-1, 1:3],
            ref[ix, 1:, 1:3] - ref[ix, :-1, 1:3],
            beta=0.14,
            reduction="none",
        ).mean(-1)
        distill = bias * torch.where(c[ix], 0.65, 2.0) + 0.16 * F.pad(jerk, (1, 0))
        cost = ((loss + distill) * w[ix]).sum() / w[ix].sum()
        opt.zero_grad(set_to_none=True)
        cost.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        lr.step()
        if (i + 1) % 200 == 0 or i + 1 == a.steps:
            with torch.no_grad():
                pred, error = pass_cost(net.eval(), hold)
                current = check(error)
                print(
                    i + 1,
                    round(current, 5),
                    round(float((pred[:, :, 1:3] - ref[hold, :, 1:3]).abs().mean()), 4),
                    flush=True,
                )
                if current < best:
                    snapshot = copy.deepcopy(net).cpu()
                    best = current
                    count = i + 1
    if a.dest.exists():
        raise FileExistsError(a.dest)
    info.update(pressure_fit=True, source=run.SIX, pressure_steps=count, pressure_validation=best)
    student.save(a.dest, snapshot, mu, sd, info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--seed", type=int, default=15741)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train(p.parse_args())
