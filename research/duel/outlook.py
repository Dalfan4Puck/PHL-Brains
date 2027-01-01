"""Hold out a whole game before using its wrist snapshots to teach a longer carry."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import deflect, horizon, run

VERSION = "outlook-1"


def tested(path):
    report = json.loads(path.read_bytes())
    card = report["combined"]["model"]
    if (
        report["version"] != horizon.VERSION
        or not report["passed"]
        or not report["held"]["passed"]
        or card["correct"] * 2 <= card["material"]
        or report["seed"] != horizon.SEED
        or report["steps"] != horizon.STEPS
        or report["count"] != horizon.BAG
    ):
        raise ValueError("Incomplete forecast check")
    return report


def prepare(a):
    report = tested(a.report)
    x, games, last, y = horizon.gather(a.folders)
    train, held = horizon.fold(games)
    dim = report["features"]
    if x.shape[1] != dim or train.sum() != report["training"] or held.sum() != report["held"]["n"]:
        raise ValueError("Unexpected training histories")
    arrays = {}
    with np.load(a.forecast, allow_pickle=False) as f:
        if f["report"].item() != run.digest(a.report) or not np.array_equal(
            f["config"], [horizon.STEPS, horizon.BAG, horizon.SEED, dim]
        ):
            raise ValueError("Forecast changed")
        arrays.update({"5." + k: f[k] for k in f if k not in ("report", "config")})
    counts = []
    for part in range(5):
        fit, val = horizon.fold(games, part)
        if not val.any() or (fit & held).any() or np.intersect1d(games[fit], games[val]).size:
            raise ValueError("Unpaired fold")
        m = horizon.fit(x, y, fit, a.device, seed=horizon.SEED + 11 * (part + 1))
        mu, sd, nets = m
        tag = str(part) + "."
        arrays[tag + "mu"] = mu.cpu().numpy()
        arrays[tag + "sd"] = sd.cpu().numpy()
        for j, net in enumerate(nets):
            arrays.update(
                {tag + f"{j}." + k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
            )
        q = horizon.diagnostic(y[val], last[val], horizon.predict(m, x[val]))
        counts.append(q)
        print(part, q, flush=True)
    if sum(c["n"] for c in counts) != train.sum():
        raise ValueError("Incomplete coverage")
    cfg = dict(
        training=int(train.sum()),
        controls=counts,
        version=VERSION,
        features=dim,
        games=sorted(map(int, np.unique(games))),
        report=run.digest(a.report),
    )
    with a.dest.open("xb") as f:
        np.savez_compressed(
            f, **arrays, meta=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1")
        )


def read(z, dim, group, device):
    prefix = str(group) + "."
    nets = []
    for i in range(horizon.BAG):
        net = horizon.Estimate(dim)
        net.load_state_dict({k: torch.from_numpy(z[f"{prefix}{i}." + k]) for k in net.state_dict()})
        nets.append(net.to(device).eval())
    stats = [torch.tensor(z[prefix + k], device=device) for k in ("mu", "sd")]
    return (*stats, nets)


def which(game):
    return np.where(game % 7 == 0, 5, game % 5)


def values(path, report, q, scores, device):
    """The check games always use the teacher fitted exclusively to other games."""
    tested(report)
    points = deflect.points(scores[..., : len(deflect.FIELDS)])[..., -3:, :]
    games = q["route"][:, 0]
    group = which(games)
    out = np.full((len(games), deflect.N + 1, 2), np.nan, "f")
    if points.shape != out.shape[:2] + (3, 12) or tuple(deflect.TIMES[-3:]) != (20, 30, 40):
        raise ValueError("Wrong recorded endpoints")
    with np.load(path, allow_pickle=False) as f:
        cfg = json.loads(f["meta"].tobytes())
        if (
            cfg["version"] != VERSION
            or cfg["report"] != run.digest(report)
            or set(cfg["games"]) != set(games)
        ):
            raise ValueError("Wrong training games or teacher")
        for j in range(6):
            mask = group == j
            if not mask.any():
                raise ValueError("Missing practice fold")
            net = read(f, cfg["features"], j, device)
            seat = np.repeat(q["seat"][mask], deflect.N + 1)
            x = horizon.inputs(points[mask].reshape(-1, 3, 12), seat)
            out[mask] = horizon.predict(net, x).reshape(-1, deflect.N + 1, 2)
    if not np.isfinite(out).all() or (out < 0).any() or (out.sum(-1) > 1.00001).any():
        raise ValueError("Invalid forecast")
    out[
        (scores[..., deflect.FIELDS.index("last")] < 40)
        | (scores[..., deflect.FIELDS.index("ended")] != 0)
    ] = 0
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("report", "forecast", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--device", default="cpu")
    torch.set_num_threads(1)
    prepare(p.parse_args())
