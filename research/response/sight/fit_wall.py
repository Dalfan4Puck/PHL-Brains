import sys

import numpy as np
import torch
from torch import nn

from .wall import inputs, scene_features, target


def fit(src, dest, n=4, steps=1900):
    torch.manual_seed(7449)
    torch.set_num_threads(1)
    with np.load(src, allow_pickle=False) as z:
        raw, y, g = z["x"], z["y"], z["g"]
    x = inputs(raw)
    y = target(y)
    train = g % 8 != 0
    u = x[train].mean(0)
    s = x[train].std(0).clip(0.04)
    x = ((x - u) / s).clip(-5.0, 5.0)
    near = raw[:, 9] < 1.55
    xv, yv = [torch.tensor(v[~train]) for v in [x, y]]
    xa, ya = [torch.tensor(v[train]) for v in [x, y]]
    w = torch.tensor(np.where(near[train], 1.65, 1.0).astype("f"))[:, None]
    j = torch.tensor(near[~train])
    print("samples", train.sum(), len(yv), "width", x.shape[1], "rail", j.sum().item(), flush=True)
    print("constant", ((yv[j] - ya.mean(0)) ** 2).mean().item())
    models = []
    pred = []
    for k in range(n):
        net = nn.Sequential(
            nn.Linear(x.shape[1], 88),
            nn.SiLU(),
            nn.Linear(88, 72),
            nn.SiLU(),
            nn.Linear(72, 48),
            nn.SiLU(),
            nn.Linear(48, y.shape[1]),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.03)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.004, total_steps=steps, pct_start=0.09)
        best = np.inf
        for step in range(steps):
            i = torch.randint(len(xa), (320,))
            score = net(xa[i])
            loss = (
                nn.functional.binary_cross_entropy_with_logits(score, ya[i], reduction="none") * w[i]
            ).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if step % 100 == 99:
                with torch.no_grad():
                    z = net(xv).sigmoid()
                    d = (z - yv).square()
                    err = (d[j].mean() + 0.5 * d.mean()).item()
                    if err < best:
                        state = {s: t.detach().numpy().copy() for s, t in net.state_dict().items()}
                        top = step
                        best = err
                        val = z.clone()
        models.append(state)
        pred.append(val)
        z = torch.stack(pred).mean(0)
        print(
            "selected",
            top,
            "brier",
            torch.mean((z[j] - yv[j]) ** 2).item(),
            "exit",
            torch.mean((z[j, 9] - yv[j, 9]) ** 2).item(),
            flush=True,
        )
    a = dict(mean=u, scale=s)
    for k in range(4):
        for code, nm in [("w", "weight"), ("b", "bias")]:
            a[code + str(k)] = np.stack([m[f"{2 * k}.{nm}"] for m in models])
    with open(dest, "xb") as f:
        np.savez_compressed(f, **a)


def teach(x, y, g):
    torch.manual_seed(38489)
    torch.set_num_threads(1)
    normal = x[:, 4] * x[:, 10] + x[:, 5] * x[:, 11]
    tangent = x[:, 4] * x[:, 11] - x[:, 5] * x[:, 10]
    # Carry onward with the blade in reach and no prolonged wall contact.
    hit = (y[:, 2] > 0.5) & (y[:, 3] < 0.55) & (y[:, 7] > 0.56) & (y[:, 8] < 0.3)
    features = scene_features(x[:, 9], normal, tangent)
    tr = hit & (g % 8 != 0)
    te = hit & (g % 8 == 0)
    u = features[tr].mean(0)
    s = features[tr].std(0).clip(0.1)
    X = torch.tensor(((features - u) / s).clip(-4.0, 4.0))
    Y = torch.tensor(np.column_stack((x[:, 8], x[:, 7], y[:, 1], y[:, 11])))
    model = nn.Sequential(
        nn.Linear(X.shape[1], 24), nn.SiLU(), nn.Linear(24, 20), nn.SiLU(), nn.Linear(20, Y.shape[1])
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.007, weight_decay=0.025)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.012, total_steps=900, pct_start=0.13)
    a = X[tr]
    b = Y[tr]
    cost = torch.tensor([1.0, 1.0, 0.35, 0.3])
    for step in range(900):
        i = torch.randint(len(a), (96,))
        loss = (nn.functional.smooth_l1_loss(model(a[i]), b[i], beta=0.42, reduction="none") * cost).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        scheduler.step()
    with torch.no_grad():
        test = abs(model(X[te]) - Y[te]).mean(0)
        print(
            "trained",
            tr.sum(),
            "reserved validation cases",
            te.sum(),
            "mae",
            test.numpy(),
            "average baseline",
            abs(b.median(0).values - Y[te]).mean(0).numpy(),
        )
    return dict(mu=u, sd=s, **{k: v.detach().numpy().copy() for k, v in model.state_dict().items()})


if __name__ == "__main__":
    fit(sys.argv[1], sys.argv[2])
    with np.load(sys.argv[1], allow_pickle=False) as z:
        val = teach(z["x"], z["y"], z["g"])
    with open(sys.argv[3], "xb") as f:
        np.savez_compressed(f, **val)
