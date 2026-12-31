"""Recover the wrist command that tends to produce a measured blade pose.
For high extended blades the horizontal radius alone loses most of the pitch.
Train this inverse on native practice only. Use it to interpret human targets.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import data
from research.mentor import student


def feature(vec, height, roll, velocity):
    radial = vec + np.array([0.5, -0.30], "f")
    distance = np.linalg.norm(radial, axis=1)
    angle = student.angles(vec)
    return np.column_stack(
        [
            vec,
            height,
            roll,
            velocity,
            angle,
            distance,
            abs(vec[:, 0]),
            np.sqrt(np.maximum(height, 0)),
            (height < 0.08).astype("f"),
        ]
    ).astype("f")


def fit(source, device):
    with np.load(source, allow_pickle=False) as f:
        row = f["row"]
        if not np.isin(row[:, 0], range(1, 41)).all():
            raise ValueError("Expected practice")
        o = data.expand(f["view"])
        ok = f["valid"] & (o[:, :, 9] < 0.5) & (o[:, :, 17] > 2.8) & (o[:, :, 2] > 2)
        window = np.lib.stride_tricks.sliding_window_view(ok, 6, axis=1).all(-1)
        i, j = np.nonzero(window & (row[:, 0, None] % 8 != 0))
        q = f["controls"][i, j, 1]
    # Use the measured pose 2 to 4 decisions after the request.
    k = j[:, None] + np.arange(2, 5)
    pose = o[i[:, None], k]
    h = student.flip(o[i, j, 10])
    vec = pose[:, :, 24:26].mean(1) * h[:, :2]
    height = pose[:, :, 26].mean(1)
    roll = q[:, 5] * h[:, 0]
    velocity = pose[:, :, 3:5].mean(1) * h[:, :2]
    feat = feature(vec, height, roll, velocity)
    y = q[:, 6:] * h[:, 1:]
    use = row[i, 0] % 7 != 0
    train = torch.as_tensor(np.flatnonzero(use), device=device)
    test = torch.as_tensor(np.flatnonzero(~use), device=device)
    s = torch.as_tensor(feat, device=device)
    mu = s[train].double().mean(0).float()
    sd = s[train].double().std(0).float().clamp_min(0.04)
    x = ((s - mu) / sd).clamp(-5, 5)
    ratio = torch.tensor([17.0, 38.0], device=device)
    center = torch.tensor([21.0, 0.0], device=device)
    truth = torch.as_tensor(y, device=device)
    z = (truth - center) / ratio
    model = nn.Sequential(
        nn.Linear(x.size(1), 72), nn.SiLU(), nn.Linear(72, 72), nn.SiLU(), nn.Linear(72, 2)
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    for _ in range(1250):
        idx = train[torch.randint(len(train), (1536,), device=device)]
        y = F.smooth_l1_loss(model(x[idx]), z[idx], beta=0.09)
        opt.zero_grad(set_to_none=True)
        y.backward()
        opt.step()
    with torch.inference_mode():
        raw = s[test, 6:8]
        pred = model.eval()(x[test]) * ratio + center

        def report(v):
            return np.round(abs(v - truth[test]).mean(0).cpu().numpy(), 3)

        print(
            "inverse",
            len(train),
            len(test),
            "pitch yaw MAE",
            report(raw),
            "to",
            report(pred),
            flush=True,
        )

    @torch.inference_mode()
    def infer(vec, height, roll, velocity):
        features = torch.as_tensor(feature(vec, height, roll, velocity), device=device)
        y = model(((features - mu) / sd).clamp(-5, 5)) * ratio + center
        return y.cpu().numpy().clip(student.LO[1:], student.HI[1:])

    return infer
