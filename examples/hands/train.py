"""Imitate the blade crossing, catch and roll in short PHL transfers."""

import time
from argparse import ArgumentParser
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from examples.retrieval.train import feat

from .data import load
from .entry import build, teacher


class Wrist(nn.Module):
    """Freeze the loose-puck controller. Train 13 new input columns and three outputs."""

    def __init__(self):
        super().__init__()
        self.M = nn.Parameter(torch.randn(32, 13) * 0.12)
        self.hands = nn.Linear(32, 3)
        layers = teacher()["network"]["layers"]
        for j, key in enumerate(("first", "second")):
            self.register_buffer(key, torch.tensor(layers[j]["weights"]), persistent=False)
            self.register_buffer(key + "_bias", torch.tensor(layers[j]["bias"]), persistent=False)

    def forward(self, x):
        h = (x[:, :19] @ self.first.T + self.first_bias + x[:, 19:] @ self.M.T).tanh()
        return self.hands((h @ self.second.T + self.second_bias).tanh())


def features(z, side, phase):
    def col(i):
        return z[:, i : i + 1]

    state = torch.cat((z[:, 1:4], col(17), z[:, 13:16]), 1)
    skater = feat(z[:, 4:6], z[:, 8:10], state)
    x, y = col(6), col(7)
    angle = torch.atan2(x + 0.5, y - 0.30)
    reach = torch.hypot(x + 0.5, y - 0.3)
    return torch.cat(
        [
            skater,
            torch.ones_like(x),
            x / 2,
            y / 2,
            col(10) / 8,
            col(11) / 8,
            x - col(4),
            y - col(5),
            angle,
            reach - 2,
            phase.abs(),
            side,
            phase,
            side * phase,
        ],
        1,
    )


def target_angles(q):
    # Estimate targets from the blade's measured location, height and forward lean.
    x, y = q[:, :, 6] + 0.5, q[:, :, 7] - 0.3
    theta = torch.atan2(x, y)
    height = q[:, :, 12]
    top = torch.asin(((1.55 - height - 0.016 * q[:, :, 2] * q[:, :, 7]) / 2.5).clamp(0.08, 0.96))
    pitch = torch.acos((torch.hypot(x, y) / 2.5).clamp(0.18, 0.995))
    pitch = torch.lerp(pitch, top, 0.39) + 0.056 * (height < 0.085)
    return theta, pitch, q[:, :, 16] * q[:, :, 0]


def examples(lead=1.65):
    ids, motion = load()
    q = torch.tensor(motion, dtype=torch.float32)
    tags = torch.tensor(ids, dtype=torch.float32)
    # Align the demonstrations around the face change. At play time use the skater's own timer.
    t = torch.arange(1, 19)
    phase = (t - 10).float()[None, :].repeat(len(q), 1) / 7
    side = tags[:, 1:2].expand(-1, len(t))
    x = features(q[:, t].reshape(-1, q.shape[-1]), side.reshape(-1, 1), phase.reshape(-1, 1)).reshape(
        len(q), len(t), -1
    )
    theta, pitch, roll = target_angles(q)
    puck = torch.atan2(q[:, :, 4] + 0.5, q[:, :, 5] - 0.30)

    # Only labels and loss weights look ahead. Predict an angle relative to the puck now.
    def ahead(z):
        return z[:, t + 1] + (lead - 1) * (z[:, t + 2] - z[:, t + 1])

    y = torch.stack(
        (
            (ahead(theta) - puck[:, t]).clamp(-0.9, 0.9) * 1.65,
            (ahead(pitch) - 0.61) * 2.05,
            roll[:, t + 1] / 4,
        ),
        dim=2,
    )
    displacement = (q[:, 16, 4] - q[:, 4, 4]) * tags[:, 1]
    strength = 0.28 + 1.26 * torch.exp(
        -(((displacement - 0.96) / 0.71) ** 2 + ((q[:, 10, 2] - 7.3) / 4) ** 2 + (q[:, 10, 3] / 3.0) ** 2)
    )
    weight = (1.0 + 0.47 * (abs(t - 10) <= 3))[None, :] * strength[:, None]
    return x, y, weight, tags[:, 0] < 115


def train(device, steps=4000, seed=1851):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    x, y, w, train = examples()
    inputs, targets, weights = [v[train].to(device) for v in (x, y, w)]
    check, truth = x[~train].to(device), y[~train].to(device)
    model = Wrist().to(device)
    print(f"{device} · fit {len(inputs)} · check {len(check)}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.012, fused=device == "cuda")
    scale = torch.tensor([2.8, 2.25, 0.71], device=device)
    # Perturb self-observations so small mistakes do not amplify over a complete stroke.
    eps = torch.tensor(
        [0.030] * 19 + [0, 0.085, 0.085, 0.22, 0.22, 0.22, 0.22, 0.125, 0.2, 0.018, 0, 0.020, 0.026],
        device=device,
    )
    angle_units = torch.tensor([34.725, 27.95, 4], device=device)
    minimum = float("inf")
    best = None
    now = time.monotonic()
    for step in range(steps + 1):
        if step % 400 == 0 or step == steps:
            with torch.inference_mode():
                predicted = model(check.flatten(0, 1)).view(truth.shape)
                val = (predicted - truth).abs().mean((0, 1)) * angle_units
                metric = float(val[0] + val[1] + 0.4 * val[2])
                if metric < minimum:
                    minimum = metric
                    best = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
                print(
                    step,
                    "check MAE (yaw degrees, pitch degrees, roll steps)",
                    val.cpu().numpy().round(3),
                    round(time.monotonic() - now, 1),
                    "s",
                    flush=True,
                )
        if step == steps:
            break
        if step in (1400, 2700, 3500):
            opt.param_groups[0]["lr"] *= 0.46
        j = torch.randint(len(inputs), (128,), device=device)
        x = inputs[j]
        b = targets[j]
        z = model((x + torch.randn_like(x) * eps).flatten(0, 1)).view(b.shape)

        def difference(order):
            return (
                F.smooth_l1_loss(
                    z.diff(n=order, dim=1), b.diff(n=order, dim=1), beta=0.12, reduction="none"
                )
                * scale
            )

        loss = F.smooth_l1_loss(z, b, beta=0.122, reduction="none") * weights[j, :, None] * scale
        objective = loss.mean() + 0.18 * difference(1).mean() + 0.12 * difference(2).mean()
        opt.zero_grad(set_to_none=True)
        objective.backward()
        opt.step()
    if best is None:
        raise ValueError("No finite validation result")
    return best


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=1851)
    a = parser.parse_args()
    if a.out.exists() or not a.out.name.endswith(".brain.json"):
        parser.error("Use a new .brain.json file")
    if a.steps <= 0:
        parser.error("Choose a positive number of steps")
    device = a.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        if not torch.cuda.is_available():
            parser.error("No CUDA device available")
        print(torch.cuda.get_device_name())
        torch.cuda.set_per_process_memory_fraction(0.22, 0)
    weights = train(device, a.steps, a.seed)
    player = build(weights)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("xb") as f:
        f.write(player.canonical + b"\n")
    print(player.name, player.digest)


if __name__ == "__main__":
    main()
