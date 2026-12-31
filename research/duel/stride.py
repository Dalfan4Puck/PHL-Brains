"""Learn 0.267 s of body motion from actual CTU skating. Training use only.

Each example starts and ends in the skater's own frame. Learn the change in
turn rate and velocity plus the error of coasting. Obstacles are scored by
the route teacher, so this fit uses free skating. No contact or future frame
becomes a player input.
"""

from pathlib import Path
import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import data, mind

STRIDE = 8
SECONDS = STRIDE / 30
SCALE = (0.18, 0.17, 1.15, 1.32, 0.19, 0.83)


class Stride(nn.Module):
    def __init__(self, width=112):
        super().__init__()
        self.cfg = {"width": width}
        self.mapping = nn.Sequential(
            nn.Linear(28, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 6),
        )
        self.register_buffer("scale", torch.tensor(SCALE))

    def forward(self, inputs):
        return self.mapping(inputs) * self.scale


def parameters(vr, vf, rate, bar, dash, slide, controls):
    # The sprint key only changes the stride when stamina is available.
    eligible = bar > torch.where(dash > 0.5, 0.0, 0.25)
    grip = bar / (SECONDS * 0.714)
    effort = grip.clamp(0, 1) * eligible
    vals = torch.stack([vr / 3.0, vf / 7.0, rate / 1.5, bar, dash, slide, eligible, effort], -1)
    return torch.cat((vals, controls.flatten(-2)), -1)


def gather(z, device):
    row = z["row"]
    if not np.isin(row[:, 0], range(1, 41)).all():
        raise ValueError("Practice games only")
    o = data.expand(z["view"])
    # Cull collisions, wall and net contacts from the free skating fit.
    edge = np.minimum(o[..., 32], o[..., 35])
    free = (o[..., 36] > 0.78) & (o[..., 82] > 1.80) & (edge > 1.95) & (o[..., 9] < 0.5) & z["valid"]
    ok = np.lib.stride_tricks.sliding_window_view(free, STRIDE + 1, axis=1).all(-1)
    ok[:, :2] = False
    i, j = np.nonzero(ok & (row[:, 0, None] % 8 != 0))
    k = j + STRIDE
    a = o[i, j]
    b = o[i, k]

    def rate(at):
        q = o[i, at - 2]
        p = o[i, at]
        return (q[:, 13] * p[:, 14] - q[:, 14] * p[:, 13]) * 15

    dr = rate(j)
    ex, ez = a[:, 13], a[:, 14]
    cs = ex * b[:, 13] + ez * b[:, 14]
    sn = ex * b[:, 14] - ez * b[:, 13]
    dx, dz = (b[:, 11:13] - a[:, 11:13]).T
    x = ez * dx + ex * dz
    f = ez * dz - ex * dx
    target = np.stack(
        [
            x - SECONDS * a[:, 3],
            f - SECONDS * a[:, 4],
            b[:, 3] - a[:, 3],
            b[:, 4] - a[:, 4],
            np.arctan2(sn, cs) - dr * SECONDS,
            rate(k) - dr,
        ],
        1,
    )
    act = (
        z["controls"][i[:, None], j[:, None] + np.arange(STRIDE), 1, :5].reshape(len(i), 4, 2, 5).mean(2)
    )
    src = np.column_stack([a[:, 3], a[:, 4], dr, a[:, 5], a[:, 6], a[:, 7]])
    return [torch.as_tensor(v, device=device) for v in (src, act, target, row[i, 0])]


def fit(a):
    torch.manual_seed(a.seed)
    parts = []
    for path in a.inputs:
        with np.load(path, allow_pickle=False) as z:
            d = dict(z)
            for start in range(0, len(d["row"]), 320):
                parts.append(gather({k: v[start : start + 320] for k, v in d.items()}, a.device))
    src, act, t, game = [torch.cat(z) for z in zip(*parts)]
    if not torch.isfinite(t).all() or not torch.isfinite(src).all():
        raise ValueError("Bad motion")
    keep = (t.abs() < t.new_tensor([3.0, 3.0, 12.0, 12.0, 1.8, 7.0])).all(1)
    valid = (game % 7 == 0) & keep
    ids = torch.where((game % 7 != 0) & keep)[0]
    print(
        len(t),
        len(ids),
        int(valid.sum()),
        "coast errors",
        t[valid].abs().mean(0).cpu().numpy(),
        flush=True,
    )
    model = Stride().to(a.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.003, pct_start=0.12, total_steps=a.steps)
    sign = t.new_tensor([-1.0, 1.0, -1.0, 1.0, -1.0, -1.0])
    X = torch.stack(
        [
            parameters(
                *(src * torch.cat((flip[:3], flip.new_ones(3)))).unbind(1),
                act * torch.cat((flip[:1], flip.new_ones(4))),
            )
            for flip in (torch.ones_like(sign), sign)
        ]
    )
    Y = torch.stack([t, t * sign])
    for i in range(a.steps):
        r = ids[torch.randint(len(ids), (2048,), device=a.device)]
        h = i % 2
        error = (model(X[h, r]) - Y[h, r]) / model.scale
        loss = F.smooth_l1_loss(error, torch.zeros_like(error), beta=0.18)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    with torch.inference_mode():
        pred = model.eval()(X[0, valid])
        err = (pred - t[valid]).abs().mean(0).cpu().numpy()
    cfg = dict(
        cfg=model.cfg, frames=STRIDE, seed=a.seed, steps=a.steps, fit=len(ids), eval=int(valid.sum())
    )
    print(cfg, "abs error", err, flush=True)
    with a.dest.open("xb") as f:
        np.savez_compressed(f, spec=np.frombuffer(json.dumps(cfg).encode(), "u1"), **mind.arrays(model))


def read(path, device):
    with np.load(path, allow_pickle=False) as f:
        cfg = json.loads(f["spec"].tobytes())
        if cfg["frames"] != STRIDE:
            raise ValueError("Wrong stride length")
        model = Stride(**cfg["cfg"])
        model.load_state_dict({k: torch.from_numpy(f[k]) for k in model.state_dict()})
        return model.eval().to(device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--steps", type=int, default=2900)
    parser.add_argument("--seed", type=int, default=314932)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    fit(parser.parse_args())
