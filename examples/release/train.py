"""Fit local 1v0 shot scorers with PyTorch, on CPU or CUDA."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import choose, features, load, score


def targets(obs, y):
    """Training targets only. Classification first, then continuous estimates."""
    sign = np.where(obs[:, 30] < obs[:, 15], 1.0, -1.0).astype("f")
    hit, shot, on, placed, _, speed, _, t, x, h, peak = np.moveaxis(y[..., :11], -1, 0)
    err = sign[:, None] * np.arctan2(x, obs[:, 32, None])
    binary = np.stack([
        hit, shot, on, placed, on * (speed >= 32), shot * (speed >= 32),
        shot * (x * sign[:, None] < 0), shot * (h > 0.2), shot * (h >= 1.60), shot * (abs(x) <= 3),
    ], axis=2)
    real = np.stack([
        np.clip((t - 18) / 4, -4, 3), (speed - 25) / 11, np.clip(err * 5, -3, 3),
        np.clip(h, 0, 3) - 0.65, (peak - 30) / 5,
    ], axis=2)
    return np.concatenate((binary, real), axis=2).astype("f")


def fit(x, y, device, seed, steps):
    """Sample whole postures so all motions from a start stay in the same batch."""
    torch.manual_seed(seed)
    xt, yt = (torch.as_tensor(v, device=device) for v in (x, y))
    mu = xt.mean((0, 1))
    sd = xt.std((0, 1)).clamp(min=0.025)
    xt = ((xt - mu) / sd).clamp(-6, 6)
    net = nn.Sequential(
        nn.Linear(69, 160), nn.SiLU(),
        nn.Linear(160, 160), nn.SiLU(),
        nn.Linear(160, 160), nn.SiLU(),
        nn.Linear(160, 15),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.016, fused=device == "cuda")
    weight = torch.tensor([0.3, 0.45, 2, 1, 2, 1, 0.45, 0.55, 0.65, 1], device=device)
    for i in range(steps):
        if i in (steps // 2, steps * 4 // 5):
            opt.param_groups[0]["lr"] *= 0.32
        sel = torch.randint(len(xt), (25,), device=device)
        xb, yb = xt[sel], yt[sel]
        out = net(xb + 0.02 * torch.randn_like(xb))
        cls = F.binary_cross_entropy_with_logits(out[:, :, :10], yb[:, :, :10], reduction="none")
        reg = F.smooth_l1_loss(out[:, :, 10:], yb[:, :, 10:], reduction="none", beta=0.3)
        hit = yb[:, :, 0:1]
        shot = yb[:, :, 1:2]
        mask = torch.cat((hit, hit, shot, shot, torch.ones_like(shot) * 0.5), dim=-1)
        loss = (cls * weight).mean() + 0.50 * (reg * mask).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    params = {k: t.detach().cpu().numpy() for k, t in net.state_dict().items()}
    return {"mu": mu.cpu().numpy(), "sd": sd.cpu().numpy(), **params}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New .npz file for your scorer")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--members", type=int, default=1)
    parser.add_argument("--steps", type=int, default=2020)
    args = parser.parse_args()
    if not (1 <= args.members <= 12 and args.steps >= 1):
        parser.error("Choose 1 to 12 models and at least one step")
    if args.output.suffix != ".npz" or args.output.exists():
        parser.error("Choose a fresh .npz file")
    torch.set_num_threads(1)
    if args.device == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA unavailable. Use --device cpu")
        torch.cuda.set_per_process_memory_fraction(0.22, 0)
        print(torch.cuda.get_device_name(0))
    data = load()
    train = data["split"][:, 1] == 0
    x = features(data["obs"][train], data["arms"][train])
    y = targets(data["obs"][train], data["outcomes"][train])
    models = []
    for j in range(args.members):
        models.append(fit(x, y, args.device, 212 + j, args.steps))
        print("Fitted", j + 1, "of", args.members, flush=True)
    nets = {k: np.stack([m[k] for m in models]) for k in models[0]}
    choices = choose(data["obs"][~train], data["arms"][~train], nets)
    print(score(data["outcomes"][~train], choices))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("xb") as f:
        np.savez_compressed(f, **nets)


if __name__ == "__main__":
    main()
