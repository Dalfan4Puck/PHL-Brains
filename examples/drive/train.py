"""Fit Drive's moving wrist or shot selector. Training examples are separate from the practice set."""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from examples.release import _read
from . import weights
from .features import features, signs

DRAW_STEPS = 5450
URL = "https://github.com/Dalfan4Puck/PHL-Brains/releases/download/ctu-drive-v1/"
ARTIFACTS = {
    "draw": (
        "draw-training-v1.npz",
        72522435,
        "419cb9754132bbc5fa8432d714421450a0d8f21fc734000b604163cc3801141f",
    ),
    "strike": (
        "strike-training-v1.npz",
        10735165,
        "b32ea148d34f7ffdd59dba7e1707d6bf476a7fc06697d8d4fddb51a1134f9a11",
    ),
}


def fetch(folder, kind, open_url=None):
    """Download only the requested anonymous training table. Never overwrite an existing file."""
    from hashlib import sha256
    from urllib.request import urlopen

    name, size, digest = ARTIFACTS[kind]
    dest = folder / name
    if dest.exists():
        if dest.is_file() and dest.stat().st_size == size and sha256(dest.read_bytes()).hexdigest() == digest:
            return dest
        raise FileExistsError(f"Unexpected file at {dest}. Choose a fresh data folder.")
    with (open_url or urlopen)(URL + name, timeout=120) as response:
        buf = response.read(size + 1)
    if len(buf) != size or sha256(buf).hexdigest() != digest:
        raise ValueError(f"Unexpected response for {name}")
    folder.mkdir(exist_ok=True, parents=True)
    with dest.open("xb") as f:
        f.write(buf)
    return dest


def labels(y, s):
    hit, shot, on, placed, corner, speed, change, tick, x, h, peak = np.moveaxis(y[:, :, :11], -1, 0)
    quick = (tick > 0) & (tick <= 18)
    snap = (tick > 0) & (tick <= 15)
    hard = on * (speed >= 32)
    strong = on * (speed >= 35)
    x = x * s[:, None]
    side = abs(x) > 0.82
    high = h >= 0.58
    scores = [
        hit,
        shot,
        on,
        placed,
        corner,
        hard,
        hard * placed,
        hard * quick,
        hard * snap,
        strong,
        strong * snap,
        strong * quick,
        hard * (tick > 0) * (tick <= 13),
        on * high,
        on * side,
        on * high * side,
        shot * (x < -1.72),
        shot * (x > 1.72),
        shot * (h > 1.55),
        on * (speed >= 38),
        on * snap,
        shot * (speed >= 32),
        shot * (speed >= 35),
        on * (abs(x) < 0.65) * (h < 0.48),
    ]
    reg = [
        (tick - 15) / 4,
        (speed - 31) / 7,
        x / 3,
        h - 0.6,
        (peak - 34) / 6,
        (change - 24) / 7,
        np.tanh(x * 0.59),
        np.tanh((h - 0.75) * 2),
    ]
    return np.stack(scores + [np.clip(w, -2.6, 2.6) for w in reg], -1).astype("f")


def training_games(g):
    return ((59 <= g) & (g <= 84)) | ((90 <= g) & (g <= 104))


def raw(folder, kind):
    """Only numeric arrays from the public releases, with fixed names, sizes and digests."""
    name, size, digest = ARTIFACTS[kind]
    path = folder / name
    if path.stat().st_size != size:
        raise ValueError(f"Wrong byte count for {name}")
    if kind == "draw":
        n = 244532
        schema = {
            "x": ("<f4", (n, 67)),
            "y": ("<f4", (n, 36)),
            **{k: ("<i4", (n,)) for k in ("roll", "intent", "game")},
        }
    else:
        n = 6770
        schema = {
            "game": ("<i8", (n,)),
            "obs": ("<f4", (n, 160)),
            "arms": ("<f4", (n, 16, 13, 3)),
            "spin": ("<f4", (n,)),
            "results": ("<f4", (n, 16, 11)),
            "source": ("<i8", (n,)),
        }
    d = _read(path, digest, schema)
    if not training_games(d["game"]).all():
        raise ValueError("Game outside the training set")
    return d


def grouped(d):
    """Rebuild 16 candidate trajectories per pose without looking at the results."""
    obs = d["obs"]
    x = np.concatenate(
        [
            features(obs[i : i + 72], d["arms"][i : i + 72], d["spin"][i : i + 72])
            for i in range(0, len(obs), 72)
        ]
    )
    return dict(x=x, y=labels(d["results"], signs(obs)), source=d["source"], game=d["game"])


def draw(d, j, steps=DRAW_STEPS):
    import torch
    from torch import nn
    from torch.nn import functional as F

    x, y, r, k = (d[key] for key in ("x", "y", "roll", "intent"))
    torch.manual_seed(49200 + j)

    def to(q, t=torch.float):
        return torch.tensor(q, dtype=t, device="cuda")

    a, b = to(x), to(y)
    roll = to(r, torch.long)
    idx = to(k, torch.long)
    mu = a.mean(0)
    sd = a.std(0).clamp(min=0.095)
    a = ((a - mu) / sd).clamp(-5.0, 5.0)
    classes = int(k.max() + 1)
    targets = b.shape[1] + 4
    width = [224, 256, 192][j % 3]
    model = nn.Sequential(
        nn.Linear(a.shape[1], width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, classes * targets),
    ).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.06, fused=True)
    scales = torch.tensor(
        [
            2.0,
            2.25,
            1.02,
            1.18,
            0.61,
            0.73,
            0.69,
            0.60,
            0.50,
            0.98,
            0.92,
            0.63,
            0.88,
            0.94,
            0.92,
            0.64,
            0.49,
            0.76,
        ]
        + [1.36, 0.79, 0.50, 0.56, 0.76, 0.76] * 3,
        device="cuda",
    )
    # Give more weight to carries where the blade moves across the body.
    weights = (
        1
        + 0.62 * torch.minimum(1.8 * torch.ones_like(b[:, 0]), b[:, 17])
        + 0.21 * b[:, 16]
        + 0.26 * (abs(b[:, 11]) > 0.58)
    )
    count = 640
    ii = torch.arange(count, device="cuda")
    var = (0.030, 0.055, 0.078)[j % 3]
    for i in range(steps):
        if i in (int(0.54 * steps), int(0.76 * steps), int(0.91 * steps)):
            opt.param_groups[0]["lr"] *= 0.38
        ix = torch.randint(len(a), (count,), device="cuda")
        z = a[ix]
        t = idx[ix]
        q = b[ix]
        # Jitter the pose a little. There is no live view of a contact label.
        pred = model(z + torch.randn_like(z) * var).reshape(count, classes, targets)
        sel = pred[ii, t]
        prior = F.cross_entropy(pred[:, :, 0], t, reduction="none", label_smoothing=0.012)
        error = sel[:, 1:-3] - q
        loss = ((torch.sqrt(error.square() + 0.012) + 0.23 * error.square()) * scales).sum(1) / 26
        switch = F.cross_entropy(sel[:, -3:], roll[ix], reduction="none")
        cost = (weights[ix] * (loss + 0.10 * switch + 0.124 * prior)).mean()
        opt.zero_grad(set_to_none=True)
        cost.backward()
        opt.step()
    return dict(
        mu=mu.cpu().numpy(),
        sd=sd.cpu().numpy(),
        **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()},
    )


def strike(d, j, steps=3560):
    import torch
    from torch import nn
    from torch.nn import functional as F

    seed = 65192 + j
    torch.manual_seed(seed)

    def dev(z):
        return torch.as_tensor(z, dtype=torch.float32, device="cuda")

    x = dev(d["x"])
    y = dev(d["y"])
    mu = x.mean((0, 1))
    sd = x.std((0, 1)).clamp(min=0.023)
    x = ((x - mu) / sd).clamp(-5.0, 5.0)
    # Matched options for each pose receive cross-entropy, trajectory and relative-value gradients.
    w = dev(np.array([1.0, 0.85, 1.33, 2.39 if j % 2 else 1.54])[d["source"]])
    d0 = (192, 256, 224, 192)[j % 4]
    net = nn.Sequential(
        nn.Linear(x.shape[-1], d0),
        nn.SiLU(),
        nn.Linear(d0, d0),
        nn.SiLU(),
        nn.Linear(d0, d0),
        nn.SiLU(),
        nn.Linear(d0, 32),
    ).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.084, fused=True)
    scale = dev(
        [
            0.24,
            0.6,
            2.53,
            1.42,
            0.59,
            2.04,
            1.76,
            1.86,
            2.35,
            1.74,
            1.99,
            1.22,
            1.07,
            0.95,
            1.0,
            0.84,
            0.77,
            0.77,
            0.93,
            0.68,
            1.24,
            0.8,
            0.67,
            0.78,
        ]
    )
    cont = dev([0.98, 2.21, 2.21, 1.58, 0.86, 0.78, 1.37, 1.07])
    coeff = dev(
        [
            0,
            0,
            1.52,
            0.84,
            0,
            1.4,
            0.96,
            1.14,
            1.1,
            0.89,
            0.71,
            0.36,
            0.37,
            0.32,
            0.24,
            0.27,
            0,
            0,
            0,
            0.17,
            0.34,
            0,
            0,
            -0.26,
        ]
    )
    rank = (0.29, 0.083, 0.52)[j % 3]
    for i in range(steps):
        if i in (int(steps * 0.54), int(steps * 0.79), int(steps * 0.93)):
            opt.param_groups[0]["lr"] *= 0.42
        idx = torch.randint(len(x), (54,), device="cuda")
        t = y[idx]
        a = x[idx]
        p = net(a + (0.023 + 0.016 * (j % 4)) * torch.randn_like(a))
        lab = F.binary_cross_entropy_with_logits(p[:, :, :24], t[:, :, :24], reduction="none")
        err = p[:, :, 24:] - t[:, :, 24:]
        loss = (lab * scale).sum(-1) + ((torch.sqrt(0.015 + err.square()) + 0.085 * err.square()) * cont).sum(
            -1
        )
        advantage = ((p[:, :, :24].sigmoid() - t[:, :, :24]) * coeff).sum(-1)
        centered = advantage - advantage.mean(1, keepdim=True)
        obj = ((loss + rank * centered.square()).mean(1) * w[idx]).mean() / 32.0
        opt.zero_grad(set_to_none=True)
        obj.backward()
        opt.step()
    return dict(
        mu=mu.cpu().numpy(),
        sd=sd.cpu().numpy(),
        **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()},
    )


def evaluate(name, nets, d):
    """In-sample reproduction diagnostics. Use different plays for a performance claim."""
    print("Training rows", len(d["x"]), "in games", len(np.unique(d["game"])))
    if name == "draw":
        from .load import predict

        z = d["x"][:4096]
        p = np.concatenate([predict(nets, z[i : i + 512]).mean(0) for i in range(0, len(z), 512)])
        chosen = p[:, :, 0].argmax(1)
        print(
            "First 4096 training poses, fraction matching recorded stroke",
            round(float(np.mean(chosen == d["intent"][: len(z)])), 5),
        )
    else:
        from .choose import predict, value

        z = d["x"]
        selected = np.concatenate(
            [value(predict(nets, z[i : i + 64])).argmax(1) for i in range(0, len(z), 64)]
        )
        y = d["y"][np.arange(len(z)), selected]
        print(
            "Training choices before the Pulse prior, on target / hard / quick hard",
            *y[:, [2, 5, 7]].sum(0).astype(int),
        )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("draw", "strike"))
    parser.add_argument("data", type=Path)
    parser.add_argument(
        "--fit", type=Path, help="A new .npz file for the CUDA fit. Otherwise evaluate published weights."
    )
    parser.add_argument("--fetch", action="store_true", help="Fetch the published table if missing")
    args = parser.parse_args()
    baseline = weights(args.kind)
    if args.fit and (args.fit.exists() or args.fit.suffix != ".npz"):
        parser.error("Choose a new .npz file")
    if args.fetch:
        fetch(args.data, args.kind)
    data = raw(args.data, args.kind)
    if args.kind == "strike":
        data = grouped(data)
    nets = baseline
    if args.fit:
        import torch

        if not torch.cuda.is_available():
            parser.error("The reference fit needs CUDA")
        torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(0.22)
        print(torch.cuda.get_device_name(), flush=True)
        fit = draw if args.kind == "draw" else strike
        nets = []
        for j, expected in enumerate(baseline):
            output = fit(data, j)
            if any(not np.isfinite(x).all() for x in output.values()):
                raise ValueError("Non-finite fit")
            print(
                "Member",
                j + 1,
                "max difference from published arrays",
                max(abs(v - expected[k]).max() for k, v in output.items()),
                flush=True,
            )
            nets.append(output)
        args.fit.parent.mkdir(parents=True, exist_ok=True)
        with args.fit.open("xb") as stream:
            np.savez_compressed(
                stream, **{f"{i}.{k}": v for i, item in enumerate(nets) for k, v in item.items()}
            )
    evaluate(args.kind, nets, data)


if __name__ == "__main__":
    main()
