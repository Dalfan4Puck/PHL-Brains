"""Offline neural critic. No recordings or poses exported in the weights."""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from phl_brains.ctu.protocol import timing

from .value import stack

starts = np.r_[0, np.cumsum([timing(j) for j in range(24)])[:-1]]


def labels(x, h):
    # The puck is in reach after this command, then still in reach as he moves.
    # Zero for a brief gap even if the scorer counted a tap.
    own = h[:, :, 0]
    move = own * np.clip((h[:, :, 2] - 0.8) / 3.2, 0.0, 1.0)
    near = np.exp(-np.maximum(0.0, h[:, :, 3] - 0.20) * 2.6)

    def sample(a, n):
        idx = starts + n - 1
        return a[:, idx.clip(max=79)], idx < 80

    def span(a, l, r):
        c = np.column_stack([np.zeros(len(a)), a.cumsum(1)])
        return (c[:, (starts + r).clip(max=80)] - c[:, (starts + l).clip(max=80)]) / (r - l), (
            starts + r
        ) <= 80

    target = [
        span(own, 2, 9),
        span(own, 7, 19),
        span(own, 15, 34),
        span(move, 22, 48),
        sample(near, 9),
        span(near, 10, 22),
    ]
    # Auxiliary error of the puck relative to the blade and the skater at contact.
    for k in (1, 3):
        b = x[:, (np.arange(24) + k).clip(max=23)]
        d = b[:, :, :2] - b[:, :, 3:5]
        for col in (d / 0.45, b[:, :, 6:8] / 4.0):
            for j in range(2):
                target.append((np.tanh(col[:, :, j]), np.arange(24) + k < 24))
    y = np.stack([v for v, _ in target], -1)
    keep = np.stack([v for _, v in target], -1)
    return y.reshape(-1, y.shape[-1]).astype("f"), np.tile(keep, (len(x), 1)).astype("f")


def get(tag, n):
    paths = sorted(Path(tag).glob("*.npz"))
    if n == 420:
        # The first fit used 420 already finished files from the seeded collector.
        # Reconstruct that exact sample independent of processing speed.
        chosen = sorted(np.random.default_rng(719).permutation(2400)[:522])[:420]
        paths = [Path(tag) / f"{int(i):04d}.npz" for i in chosen]
    elif n:
        paths = paths[:n]
    print(len(paths), "groups", flush=True)
    xs = []
    ys = []
    ws = []
    valid = []
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            x, h, c = z["x"], z["trace"], z["coord"]
        assert c[0] <= 40 and x.shape == (15, 24, 32)
        y, w = labels(x, h)
        x = x.reshape(-1, 32)
        xs.append(x)
        ys.append(y)
        ws.append(w)
        valid.append(c[0] % 8 == 0)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ws), np.array(valid)


def run(tag, name, n=0, models=2, device="cpu", steps=2500):
    t0 = time.monotonic()
    if models != 2 or steps < 10:
        raise ValueError("Use two critics and at least ten steps")
    torch.set_num_threads(1)
    torch.manual_seed(916)
    q, y, w, valid = get(tag, n)
    # Same catch stays in one split. No train/eval leakage via a different branch.
    ii = np.arange(len(q)).reshape(len(valid), 15, 24)
    assert len(ii[valid]) and len(ii[~valid])
    z = np.concatenate([stack(batch) for batch in np.array_split(q, 12)])
    sel = ii[~valid].ravel()
    mu = z[sel].mean(0)
    sd = z[sel].std(0).clip(min=0.04)
    dist = np.linalg.norm(q[:, :2] - q[:, 3:5], axis=1)
    ok = (dist < 2.8) & (q[:, 1] > 0.02) & (q[:, 1] < 3.8)
    sel = sel[ok[sel]]
    z -= mu
    z /= sd
    x = torch.as_tensor(z.clip(-5, 5), device=device)
    pairs = torch.as_tensor(ii[~valid, :, 0], device=device)
    probe = torch.as_tensor(ii[valid, :, 0], device=device)
    iv = ii[valid].ravel()
    iv = torch.as_tensor(iv[ok[iv]][::3], device=device)
    tr = torch.as_tensor(sel, device=device)
    weight = np.array([0.50, 0.97, 1.20, 0.80, 0.36, 0.50] + [0.5] * 8, "f")
    y = torch.as_tensor(y, device=device)
    w = torch.as_tensor(w * weight, device=device)
    del q, z
    print("train", len(sel), "val", len(iv), "pairs", len(probe), x.shape, round(time.monotonic() - t0, 2))

    def reads(y):
        return (y[:, :, :6] * key).sum(-1)

    key = torch.tensor([0.08, 0.22, 0.36, 0.19, 0.06, 0.09], device=device)
    state = []
    reference = reads(y[probe])
    print("mean branch0, oracle", reference[:, 0].mean().item(), reference.max(1).values.mean().item())
    for a in range(models):
        net = nn.Sequential(
            nn.Linear(x.shape[1], 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 80),
            nn.SiLU(),
            nn.Linear(80, y.shape[-1]),
        ).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.01, fused=device == "cuda")
        cycle = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.0028, total_steps=steps, pct_start=0.09)
        best = np.inf
        for i in range(steps):
            # Predict individual alternatives and relative preferences between paired actions.
            rr = tr[torch.randint(len(tr), (448,), device=device)]
            pp = pairs[torch.randint(len(pairs), (12,), device=device)].ravel()
            idx = torch.cat((rr, pp))
            out = net(x[idx])
            b = nn.functional.binary_cross_entropy_with_logits(out[:, :6], y[idx, :6], reduction="none")
            extra = (out[:, 6:] - y[idx, 6:]).square()
            main = (torch.cat([b, extra], 1) * w[idx]).sum() / w[idx].sum()
            val = out[-len(pp) :, :6].sigmoid().view(-1, 15, 6)
            want = y[pp, :6].view(-1, 15, 6)
            dif = val - want
            spread = (dif - dif.mean(1, keepdim=True)).square().mean()
            loss = main + 0.68 * spread
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            cycle.step()
            if (i + 1) % max(1, steps // 5) == 0 or i + 1 == steps:
                with torch.no_grad():
                    valid_loss = ((net(x[iv])[:, :6].sigmoid() - y[iv, :6]).square() * w[iv, :6]).sum() / w[
                        iv, :6
                    ].sum()
                    pred = reads(net(x[probe]).sigmoid())
                    gain = (reference.gather(1, pred.argmax(1)[:, None])[:, 0] - reference[:, 0]).mean()
                    err = valid_loss.item()
                    print(
                        a,
                        i + 1,
                        "mse %.4f selected difference %+.4f time %.1f"
                        % (err, gain.item(), time.monotonic() - t0),
                        flush=True,
                    )
                    if err < best:
                        keep = {k: v.detach().clone().cpu().numpy() for k, v in net.state_dict().items()}
                        best = err
        state.append(keep)
    data = dict(mean=mu, std=sd)
    for l in range(4):
        for key, name0 in [("w", "weight"), ("b", "bias")]:
            data[key + str(l)] = np.stack([s[f"{2 * l}.{name0}"] for s in state])
    with Path(name).open("xb") as f:
        np.savez_compressed(f, **data)
    print("saved", name, round(time.monotonic() - t0, 2))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], int(sys.argv[6]))
