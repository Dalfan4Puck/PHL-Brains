"""Train a shared receiver head and team decisions. Public PHL training games exclusively."""

import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from research.teamplay.lessons import FIT, VALIDATE

from .options import logits, make, outcome

D = 24


def samples(folder, ids):
    states = []
    if tuple(ids) not in (FIT, VALIDATE, FIT[:1]):
        raise ValueError("Use the predefined split")
    for g in ids:
        with np.load(Path(folder) / f"G{g:03d}.npz", allow_pickle=False) as data:
            x = data["obs"]
            y = data["y"]
            if y.shape != (len(x), 14) or not np.isfinite(y).all():
                raise ValueError("Bad labels")
            target = outcome(y)
        mine, team, present = make(x)
        if not present.all():
            raise ValueError("Training examples must have full lines")
        states.append((mine, team, target))
    return [np.concatenate(c) for c in zip(*states)]


def layers(a, b, c, d):
    return nn.Sequential(nn.Linear(a, b), nn.SiLU(), nn.Linear(b, c), nn.SiLU(), nn.Linear(c, d))


class Play(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = layers(86, 152, 96, 48)
        self.teammate = layers(31 + 48, 96, 64, D)
        self.actor = layers(48 + 2 * D, 128, 96, 11)
        self.recipient = layers(48 + 3 * D, 80, 48, 1)

    def forward(self, u, v, m):
        q = self.body(u)
        a = self.teammate(torch.cat([q[:, None].expand(-1, 3, -1), v], dim=2))
        b = (a * m[:, :, None]).sum(1) / 3.0
        z = torch.where(m[:, :, None], a, -200.0).amax(1)
        z = torch.where(m.any(1)[:, None], z, 0.0)
        w = torch.cat([q, b, z], dim=1)
        r = self.recipient(torch.cat([w[:, None].expand(-1, 3, -1), a], dim=2)).squeeze(2)
        return torch.cat([self.actor(w), torch.where(m, r, -22.0)], dim=1)


def report(model, q, t, p, start):
    with torch.no_grad():
        out = torch.cat(
            [
                model(i, j, torch.ones(j.shape[:2], device=i.device, dtype=torch.bool))
                for i, j in zip(q.split(4096), t.split(4096))
            ]
        )
        y = p.cpu().numpy()
        v = out.cpu().numpy()
        h = y[:, 2] > 0
        rate = np.mean(v[h, 11:].argmax(1) == y[h, 11:].argmax(1))
        res = []
        for k in [2, 3, 4, 10]:
            lbl = y[:, k] > 0
            a = lbl[np.argsort(-v[:, k])]
            pr = np.cumsum(a) / np.arange(1, len(a) + 1)
            res.append([np.mean(lbl), np.mean(pr[a])])
        print(
            "seconds",
            round(time.perf_counter() - start, 1),
            "pass windows",
            int(h.sum()),
            "correct",
            round(rate, 4),
            "freq/AP pass,shot,turnover,on",
            np.round(res, 3).ravel(),
            flush=True,
        )
        return v


def fit(folder, output, *, dev="cpu", steps=700, seed=81704, smoke=False):
    tic = time.perf_counter()
    if steps < 1 or not 0 <= seed < 2**31:
        raise ValueError("Use positive steps and a nonnegative seed below 2^31")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(1)
    if dev == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA unavailable. Use --device cpu")
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(seed)

    def T(x):
        return torch.as_tensor(x, dtype=torch.float32, device=dev)

    net = Play().to(dev)
    u, v, y = samples(folder, FIT[:1] if smoke else FIT)
    print("count", len(y), "ahead labels", y.mean(0).round(3), flush=True)

    def stats(x, dim):
        return x.mean(dim, dtype="f8").astype("f"), x.std(dim, dtype="f8").clip(0.10).astype("f")

    m, s = stats(u, 0)
    p, t = stats(v, (0, 1))

    def shift(z, a, b, pack=False):
        z -= a
        z /= b
        val = T(np.clip(z, -5.0, 5.0, out=z))
        return val.half() if pack else val

    h = shift(u, m, s, True)
    a = shift(v, p, t, True)
    w = T(y)
    del u, v, y
    v1, v2, v3 = samples(folder, FIT[:1] if smoke else VALIDATE)
    q = shift(v1.copy(), m, s).float()
    other = shift(v2.copy(), p, t).float()
    Y = T(v3)
    print(
        "smoke on training rows" if smoke else "validation",
        len(v3),
        round(time.perf_counter() - tic, 1),
        flush=True,
    )
    weight = np.array([1, 1, 5.1, 4.5, 4.1, 1.2, 1.35, 1.0, 5.3, 5.3, 5.5, 7.0, 7.0, 7.0], "f")
    scale = T([0.35, 0.61, 1.6, 1.45, 0.76, 0.47, 0.33, 0.48, 1.2, 0.78, 0.69, 1.85, 1.85, 1.85])
    pos = T(weight)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.055, fused=dev == "cuda")
    for step in range(steps):
        ids = torch.randint(len(h), (800,), device=dev)
        z = h[ids].float()
        r = a[ids].float()
        truth = w[ids]
        # Thin the set of available teammates without removing a real recipient.
        mask = (torch.rand(len(ids), 3, device=dev) > 0.12) | (truth[:, 11:] > 0)
        raw = net(z + 0.052 * torch.randn_like(z), r + 0.061 * torch.randn_like(r), mask)
        loss = F.binary_cross_entropy_with_logits(raw, truth, pos_weight=pos, reduction="none")
        relative = -(torch.log_softmax(raw[:, 11:], dim=1) * truth[:, 11:]).sum(1).mean()
        loss = (loss * scale).mean() + 0.28 * relative
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.4)
        opt.step()
        if step in (139, 389, steps - 1):
            print("update", step + 1, round(float(loss.detach()), 5), flush=True)
            pred = report(net, q, other, Y, tic)
    weights = dict(
        m=m,
        s=s,
        p=p,
        t=t,
        weight=weight,
        **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()},
    )
    if not all(np.isfinite(z).all() for z in weights.values()):
        raise ValueError("Non-finite weights")
    n = min(len(v1), 300)
    check = logits(weights, (v1[:n], v2[:n], np.ones((n, 3), bool))) + np.log(weight)
    error = np.max(abs(check - pred[:n]))
    print("PyTorch / NumPy max logit difference", float(error), flush=True)
    if error > 0.00025:
        raise ValueError("Forward pass mismatch")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        np.savez_compressed(f, **weights)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("examples", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--steps", type=int, default=700)
    parser.add_argument("--seed", type=int, default=81704)
    parser.add_argument(
        "--smoke", action="store_true", help="Fit and check on G059 only. No validation claim."
    )
    args = parser.parse_args()
    fit(args.examples, args.output, dev=args.device, steps=args.steps, seed=args.seed, smoke=args.smoke)


if __name__ == "__main__":
    main()
