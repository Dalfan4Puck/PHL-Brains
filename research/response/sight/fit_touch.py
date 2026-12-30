"""Predict whether the last pickup really connected and will hold from motion."""

import sys
from pathlib import Path
import numpy as np
from phl_brains.ctu.protocol import timing
from .touch import describe, pressure, WINDOW


def load(folder, duels):
    data = []
    ends = np.cumsum([timing(i) for i in range(24)])
    starts = np.r_[0, ends[:-1]]
    for name in sorted(Path(folder).glob("*.npz")):
        with np.load(name, allow_pickle=False) as f:
            x, h, c = f["x"][:, :, :15], f["trace"], f["coord"]
        assert 1 <= c[0] <= 40 and h.shape == (15, 80, 5) and x.shape == (15, 24, 15)
        own, hit = h[:, :, 0], h[:, :, 1]
        prev = np.concatenate([x[:, :1], x[:, :-1]], 1)
        have = np.broadcast_to(starts > 0, (15, 24)).astype("f")
        features = describe(x, prev, have)
        y = np.zeros((15, 24, 6), "f")
        for j, k in enumerate(starts[1:], 1):
            y[:, j, 0] = own[:, k - 1]
            y[:, j, 1] = hit[:, starts[j - 1] : k].max(1)
            y[:, j, 2] = own[:, max(0, k - 10) : k].sum(1) / 10
            y[:, j, 3] = own[:, k : k + 17].mean(1)
        # Ignore truncated future targets, never pad a failed continuation.
        y[:, starts + 17 > 80, 3] = -1
        y[:, 0, 3] = -1
        close = (features[..., 3] < 0.88) & (features[..., 18] < 8) & (features[..., 6] < 0.5)
        data.append((np.pad(features, ((0, 0), (0, 0), (0, 4))), y, close, int(c[0])))
    if not data:
        raise ValueError("Need solo practice groups from sight.roll")
    a, y, c, game = map(np.stack, zip(*data, strict=True))
    a = a.reshape(-1, 24, 29)
    y = y.reshape(-1, 24, 6)
    c = c.reshape(-1, 24)
    game = np.repeat(game, 15)
    n_solo = len(a)
    for path in duels:
        with np.load(path, allow_pickle=False) as f:
            x = f["x"].reshape(-1, 24, 19)
            h = f["h"].reshape(-1, 80, 4)
            g = np.repeat(f["c"][:, 0], 2)
        assert g.max() <= 40 and g.min() >= 1
        prev = np.concatenate([x[:, :1], x[:, :-1]], 1)
        have = np.broadcast_to(starts > 0, (len(x), 24)).astype("f")
        fc = np.concatenate([describe(x, prev, have), pressure(x[..., 15:19])], -1)
        close = (fc[..., 3] < 0.88) & (fc[..., 18] < 8) & (fc[..., 6] < 0.5)
        out = np.zeros((len(x), 24, 6), "f")
        for who in [0, 2]:
            own, hit = h[:, :, who], h[:, :, who + 1]
            for j, k in enumerate(starts[1:], 1):
                if who == 0:
                    out[:, j, 0] = own[:, k - 1]
                    out[:, j, 1] = hit[:, starts[j - 1] : k].max(1)
                    out[:, j, 2] = own[:, max(0, k - 10) : k].sum(1) / 10
                    out[:, j, 3] = own[:, k : k + 17].mean(1)
                else:
                    out[:, j, 4] = own[:, k - 1]
                    out[:, j, 5] = hit[:, max(0, k - 10) : k].max(1)
        out[:, starts + 17 > 80, 3] = -1
        out[:, 0, 3] = -1
        a = np.concatenate((a, fc))
        y = np.concatenate((y, out))
        game = np.concatenate((game, g))
        c = np.concatenate((c, close))
    print(
        "starts/branches/decisions",
        a.shape,
        "train and held-out games",
        len(set(game)),
        len(set(game[game % 8 == 0])),
        flush=True,
    )
    return a, y, c, game, n_solo


def main(source, dest, steps=2700, device="cuda", *duels):
    if not duels:
        raise ValueError("Pass battle_roll practice files after device")
    if int(steps) < 16:
        raise ValueError("Use at least 16 steps")
    if Path(dest).exists():
        raise FileExistsError(dest)
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(363)
    torch.use_deterministic_algorithms(True)
    z, y, c, g, n_solo = load(source, duels)
    train = g % 8 != 0
    if not train[n_solo:].any() or train[n_solo:].all():
        raise ValueError("Need contested clips on both sides of the game split")
    mean = z[train].mean((0, 1), dtype="d").astype("f")
    sd = z[train].std((0, 1), dtype="d").astype("f").clip(0.02)
    s = np.clip((z - mean) / sd, -6.0, 6.0)
    s = np.pad(s, ((0, 0), (WINDOW - 1, 0), (0, 0)))
    s = np.lib.stride_tricks.sliding_window_view(s, WINDOW, axis=1)
    s = s.swapaxes(-1, -2)[..., ::-1, :].copy()
    f = s.shape[-1] * s.shape[-2]
    assert s.shape[:2] == y.shape[:2]
    X = torch.as_tensor(s.reshape(-1, f), device=device)
    Y = torch.as_tensor(y.reshape(-1, 6), device=device)
    T = np.broadcast_to(train[:, None], y.shape[:2])
    tr = torch.as_tensor(np.flatnonzero(T), device=device)
    both = torch.as_tensor(np.flatnonzero(T & (np.arange(len(T))[:, None] >= n_solo)), device=device)
    query = torch.as_tensor(np.flatnonzero(~T), device=device)
    test = c[~T]
    contested = np.broadcast_to(np.arange(len(T))[:, None] >= n_solo, T.shape)[~T]
    model = nn.Sequential(
        nn.Linear(f, 96),
        nn.SiLU(),
        nn.Linear(96, 64),
        nn.SiLU(),
        nn.Linear(64, 32),
        nn.SiLU(),
        nn.Linear(32, 6),
    ).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=0.0027, weight_decay=0.007)
    plan = torch.optim.lr_scheduler.OneCycleLR(optim, 0.0035, int(steps), pct_start=0.12)
    for i in range(int(steps)):
        k = tr[torch.randint(len(tr), (1024,), device=device)]
        k[:224] = both[torch.randint(len(both), (224,), device=device)]
        pred = model(X[k])
        label = Y[k]
        loss = nn.functional.binary_cross_entropy_with_logits(pred, label.clamp(min=0), reduction="none")
        v = ((label >= 0) * loss).mean()
        optim.zero_grad(set_to_none=True)
        v.backward()
        optim.step()
        plan.step()
        if i in (0, 199, 799, int(steps) - 1):
            with torch.no_grad():
                p = torch.sigmoid(model(X[query])).cpu().numpy()
                actual = Y[query, 0].cpu().numpy() > 0.5
                if i == int(steps) - 1:
                    print(
                        "contested TP FP FN",
                        [
                            (
                                int((pred & actual & contested).sum()),
                                int((pred & ~actual & contested).sum()),
                                int((~pred & actual & contested).sum()),
                            )
                            for pred in (test, p[:, 0] > 0.5)
                        ],
                        flush=True,
                    )
                print(
                    "step",
                    i,
                    "loss",
                    round(v.item(), 5),
                    "TP FP FN",
                    [
                        (
                            int((pred & actual).sum()),
                            int((pred & ~actual).sum()),
                            int((~pred & actual).sum()),
                        )
                        for pred in (test, p[:, 0] > 0.5)
                    ],
                    flush=True,
                )
    params = dict(mu=mean, scale=sd)
    for i, m in enumerate(model[::2]):
        params[f"w{i}"] = m.weight.detach().cpu().numpy().T.copy()
        params[f"b{i}"] = m.bias.detach().cpu().numpy()
    with Path(dest).open("xb") as out:
        np.savez_compressed(out, **params)


if __name__ == "__main__":
    main(*sys.argv[1:])
