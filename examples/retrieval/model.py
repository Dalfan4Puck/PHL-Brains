"""Learn changes in local velocity and yaw rate from 100 ms on real CTU ice."""

import gzip
import hashlib
import io
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

DATA = Path(__file__).resolve().parent
FILES = {
    "fit": (20409, "d6bd51916cc72277e9787731f4dec9df0daa86e91f1aefcbfacfafc9d620fbd6"),
    "check": (4792, "2828e48af1331e12cd4308d7ac2e575c74fbeb308e06eb264f7812b9415fb0ff"),
}


def net(d, h, out, depth=2):
    seq = []
    for k in range(depth):
        seq.extend([nn.Linear(d, h), nn.Tanh()])
        d = h
    return nn.Sequential(*seq, nn.Linear(h, out))


def samples(name, folder=None):
    """The supplied files contain one numeric row per interval, before reflection."""
    if name not in FILES:
        raise ValueError("Expected fit or check")
    loc = Path(folder) if folder else DATA
    with gzip.open(loc / (name + ".csv.gz"), "rb") as stream:
        content = stream.read(8_000_001)
    if len(content) > 8_000_000 or (not folder and hashlib.sha256(content).hexdigest() != FILES[name][1]):
        raise ValueError("Invalid skating data")
    rows = np.loadtxt(io.BytesIO(content), dtype=np.float32, delimiter=",", ndmin=2)
    if (
        rows.shape[1] != 15
        or not len(rows)
        or (not folder and len(rows) != FILES[name][0])
        or not np.isfinite(rows).all()
        or np.abs(rows).max() >= 30
    ):
        raise ValueError("Expected a finite 15-column skating table")
    x, y = rows[:, :12], rows[:, 12:]
    # Mirror lateral speed, yaw rate, turning and the corresponding response.
    return [
        torch.from_numpy(np.concatenate([v, v * sign]).astype("f"))
        for v, sign in [(x, [-1, 1, -1, 1, 1, 1, 1, -1, 1, 1, 1, 1]), (y, [-1, 1, -1])]
    ]


def fit(folder=None):
    torch.manual_seed(23)
    x, y = samples("fit", folder)
    valid, answer = samples("check", folder)
    model = net(x.shape[1], 48, 3, 3)
    optim = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.0002)
    n = 5200
    tic = time.perf_counter()
    for i in range(n):
        if i in (2400, 4000, 4800):
            optim.param_groups[0]["lr"] *= 0.4
        ids = torch.randint(len(x), (512,))
        pred = model(x[ids])
        err = pred - y[ids]
        loss = (err.square() + 0.45 * err.abs()).mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        if i % 1300 == 0 or i + 1 == n:
            with torch.no_grad():
                e = (model(valid) - answer).abs() * torch.tensor([1.0, 0.5, 0.5])
                print(
                    "100 ms model",
                    i,
                    "seconds",
                    round(time.perf_counter() - tic, 1),
                    "mean absolute error and 95th percentile",
                    e.mean(0).numpy().round(3),
                    e.quantile(0.95, dim=0).numpy().round(3),
                )

    return model
