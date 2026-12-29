"""Regenerate the two wrist ensembles from numeric examples on CUDA."""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from examples.release import _read
from examples.craft import weights
from examples.craft.hands import predict
from examples.craft.contact import model

HUMAN = "1ae13c4aaf2609211e55e9f8c8518ba1e6d0dc7ebacbbdf95c20ce2e9072dbff"
CONTACT = "71523ad1b9b9552ba2b6c91156388c1749c99a0515d3e9731839bef6e5941ef9"


URL = "https://github.com/Dalfan4Puck/PHL-Brains/releases/download/ctu-wrists-v1/"
ARTIFACTS = {"reach": ("human.npz", 48561876, HUMAN), "contact": ("contact.npz", 278603492, CONTACT)}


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


def dataset(path, kind):
    if kind == "reach":
        n = 179878
        d = _read(
            path / "human.npz",
            HUMAN,
            {
                "x": ("<f4", (n, 67)),
                "y": ("<f4", (n, 18)),
                **{k: ("i1", (n,)) for k in ("roll", "intent", "game")},
                "angle": ("<f4", (n,)),
            },
        )
        return tuple(d[k] for k in ("x", "y", "roll", "intent", "game", "angle"))
    if kind != "contact":
        raise ValueError("Unknown model")
    n = 703627
    d = _read(
        path / "contact.npz",
        CONTACT,
        {"game": ("i1", (n,)), "decision": ("i1", (n,)), "x": ("<f4", (n, 105)), "y": ("<f4", (n, 23))},
    )
    return np.column_stack([d["game"], d["decision"], d["x"], d["y"]])


def reach(src, j, steps=4230):
    import torch
    from torch import nn
    from torch.nn import functional as F

    x, y, r, k, g, angle = src
    torch.manual_seed(59812 + j)

    def to(q, t=torch.float):
        return torch.tensor(q[g < 85], dtype=t, device="cuda")

    a, b = to(x), to(y)
    roll = to(r, torch.long)
    idx = to(k, torch.long)
    mu = a.mean(0)
    sd = a.std(0).clamp(min=0.095)
    a = ((a - mu) / sd).clamp(-5.0, 5.0)
    classes = 10
    targets = b.shape[1] + 4
    width = [192, 224, 160][j % 3]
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
        ],
        device="cuda",
    )
    # A low weight for abrupt changes when the player was already stationary.
    weights = (
        1 + 0.29 * (abs(to(angle)) > 1.12) + 0.17 * torch.minimum(2 * torch.ones_like(b[:, 0]), b[:, -1])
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
        loss = ((torch.sqrt(error.square() + 0.012) + 0.23 * error.square()) * scales).mean(1)
        switch = F.cross_entropy(sel[:, -3:], roll[ix], reduction="none")
        cost = (weights[ix] * (loss + 0.139 * switch + 0.143 * prior)).mean()
        opt.zero_grad(set_to_none=True)
        cost.backward()
        opt.step()
    return dict(
        mu=mu.cpu().numpy(),
        sd=sd.cpu().numpy(),
        **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()},
    )


def contact(data, num, steps=5230):
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(78045 + num)

    def f(a):
        return torch.as_tensor(a, dtype=torch.float32, device="cuda")

    x = f(data[:, 2:-23])
    y = f(data[:, -23:])
    mu = x.mean(0)
    sd = x.std(0).clamp(0.025)
    x = ((x - mu) / sd).clamp(-5, 5)
    d = [192, 192, 244, 224][num % 4]
    model = nn.Sequential(
        nn.Linear(x.shape[1], d),
        nn.SiLU(),
        nn.Linear(d, d),
        nn.SiLU(),
        nn.Linear(d, d),
        nn.SiLU(),
        nn.Linear(d, 23),
    ).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0038, weight_decay=0.045, fused=True)
    scale = f(
        [
            1.9,
            0.84,
            0.84,
            0.19,
            0.79,
            0.82,
            1.18,
            0.23,
            2.11,
            1.52,
            1.02,
            1.02,
            0.59,
            1.07,
            1.07,
            0.56,
            1.0,
            1.0,
            1.48,
            0.45,
            0.81,
            0.81,
            0.56,
        ]
    )
    w = f(1.0 + 0.58 * (data[:, 1] <= 4) + 0.32 * (data[:, 1] == 0))
    for j in range(steps):
        if j in (int(0.58 * steps), int(0.8 * steps), int(0.94 * steps)):
            opt.param_groups[0]["lr"] *= 0.39
        ix = torch.randint(len(x), (896,), device="cuda")
        z = x[ix]
        truth = y[ix]
        pred = model(z + (0.009 + 0.008 * (num % 3)) * torch.randn_like(z))
        b = F.binary_cross_entropy_with_logits(pred[:, :8], truth[:, :8], reduction="none")
        a = pred[:, 8:] - truth[:, 8:]
        score = (b * scale[:8]).sum(1) + (
            (torch.sqrt(0.0006 + a.square()) + 0.13 * a.square()) * scale[8:]
        ).sum(1)
        loss = (score * w[ix]).mean() / len(scale)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return {
        "mu": mu.cpu().numpy(),
        "sd": sd.cpu().numpy(),
        **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()},
    }


def evaluate(name, nets, data):
    if name == "reach":
        x, y, r, k, g, angle = data
        q = x[g >= 85]
        p = np.concatenate([predict(nets, q[i : i + 1024]).mean(0) for i in range(0, len(q), 1024)])
        choice = p[:, :, 0].argmax(1)
        delta = abs(p[np.arange(len(q)), choice, 1:3] - y[g >= 85, :2]) * [5.5, 7.5]
        print("Diagnostics", len(q), "mean absolute pitch and yaw error in degrees", delta.mean(0).round(3))
    else:
        q = data[data[:, 0] >= 85]
        x = q[:, 2:-23]
        p = np.concatenate([model(nets, x[i : i + 1024]).mean(0) for i in range(0, len(q), 1024)])
        hits = q[:, -23]
        print(
            "Diagnostics",
            len(q),
            "Brier of constant check frequency",
            round(float(hits.var()), 5),
            "predicted",
            round(float(((p[:, 0] - hits) ** 2).mean()), 5),
        )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("reach", "contact"))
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
    data = dataset(args.data, args.kind)
    nets = baseline
    if args.fit:
        import torch

        if not torch.cuda.is_available():
            parser.error("The reference fit needs CUDA")
        torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(0.25)
        print(torch.cuda.get_device_name(), flush=True)
        fit = reach if args.kind == "reach" else contact
        training = data if args.kind == "reach" else data[data[:, 0] < 85]
        nets = []
        for j, expected in enumerate(baseline):
            output = fit(training, j)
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
