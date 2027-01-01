"""Learn blade motion relative to the puck from both sides of recorded PHL contests."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from research import replays
from . import mind, pace, pool, rating, separation

VERSION = "relative-blade-1"
CLOCK = np.arange(1, 4, dtype="f")[None, :, None] / 30.0
# Keep only perception fields common to the human and CTU views.
# Missing entries include off-puck flags, spin and rival blade height.
USE = np.delete(np.arange(121), [11, 12, 15, 16, 20, 21, 23, 24, 81])
SCALE = np.array([0.14, 0.27, 0.44], "f")[None, :, None]


def features(x, role):
    if x.ndim != 2 or x.shape[1] < 121 or not np.isin(role, (1, 2)).all():
        raise ValueError("Need a player's view and current role estimate")
    return np.column_stack([x[:, USE], role == 1, role == 2]).astype("f")


def references(x):
    """Offsets in the initial skater's handed coordinates, with unscaled vertical distance."""
    unit = np.column_stack([x[:, 5], np.ones(len(x), "f")])
    horizontal = (x[:, 37:39] - x[:, 33:35]) * unit
    relative = (x[:, 39:41] - x[:, 35:37]) * unit
    static = np.column_stack([horizontal, x[:, 10] - x[:, 8]])[:, None, :] + CLOCK * 0.0
    speed = np.column_stack([relative, -x[:, 9]])[:, None, :]
    return static, static + CLOCK * speed


def examples(game):
    for t, i, obs, role, dist in separation.play(game, paths=True):
        visible = (dist <= 6) & (obs[0][:, 29] < 3.0) & (obs[0][:, 18] < 0.46)
        if not visible.any():
            continue
        x = mind.perception(*[a[visible] for a in obs])
        t, i = t[visible], i[visible]
        r = role[visible]
        now = game.body[t, i]
        at = t[:, None] + np.arange(1, 4)
        later = game.body[at, i[:, None]]
        delta = later[:, :, 7:10] - game.puck[at, :3]
        horizontal = pace.frame(now[:, None, :], delta[:, :, [0, 2]])
        horizontal[:, :, 0] *= x[:, 5:6]
        y = np.concatenate([horizontal, delta[:, :, 1:2]], axis=-1).astype("f")
        # Detect shifted field definitions or a changed interpretation of handedness.
        gap = now[:, 7:10] - game.puck[t, :3]
        h = pace.frame(now, gap[:, [0, 2]])
        h[:, 0] *= x[:, 5]
        expected = np.column_stack([h, gap[:, 1]])
        if np.max(abs(expected - references(x)[0][:, 0])) > 0.0001:
            raise ValueError("Mismatch between replay and live coordinates")
        yield x, r, y


def gather(path):
    replays.ARRAYS = path
    batches = []
    for num in pool.GROUPS["learn"]:
        game = replays.load(f"G{num:03d}")
        if str(game.build) != "1572":
            raise ValueError("Unexpected game build")
        for x, r, y in examples(game):
            batches.append((x, r, y, np.full(len(r), num, "i4")))
    x, roles, y, games = (np.concatenate(group) for group in zip(*batches, strict=True))
    if set(games) != set(pool.GROUPS["learn"]) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Missing or invalid human contest")
    return x, roles, y, games


class Track(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(len(USE) + 2, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Linear(160, 160),
            nn.SiLU(),
            nn.Linear(160, 96),
            nn.SiLU(),
            nn.Linear(96, 9),
        )

    def forward(self, x):
        return self.layers(x).reshape(-1, 3, 3)


def summary(y, est, mask):
    residual = est[mask] - y[mask]
    avg = np.linalg.norm(residual, axis=2).mean(0)
    horiz = np.linalg.norm(residual[:, :, :2], axis=2).mean(0)
    vertical = abs(residual[:, :, 2]).mean(0)
    return dict(error=avg.tolist(), horizontal=horiz.tolist(), height=vertical.tolist())


def accepted(reports):
    return all(
        r["n"] > 0 and r["prediction"]["error"][2] < min(r[k]["error"][2] for k in ("velocity", "hold"))
        for r in reports.values()
    )


def train(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    x, roles, y, games = gather(a.arrays)
    first, linear = references(x)
    fit = games % 7 != 0
    if len(np.unique(games[fit])) != 30 or len(np.unique(games[~fit])) != 5:
        raise ValueError("Unexpected game split")
    print("practice", np.bincount(roles[fit]), "check", np.bincount(roles[~fit]), flush=True)

    def tensor(z):
        return torch.as_tensor(z, device=a.device)

    obs = tensor(features(x, roles))
    idx = torch.nonzero(tensor(fit)).flatten()
    mu, sd = rating.scale(obs[idx])
    z = rating.apply(obs, mu, sd)
    before = 0.50 * (linear + first)
    want = tensor((y - before) / SCALE)
    model = Track().to(a.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0028, weight_decay=0.019)
    label = tensor(roles)
    row = tensor(fit)
    # Draw each role equally, even when only one side was visible.
    samples = []
    for k in (1, 2):
        items = torch.nonzero(row & (label == k)).flatten()
        samples.append(items[torch.randint(len(items), (a.steps, 128), device=a.device)])
    for j, take in enumerate(torch.cat(samples, 1)):
        if j == int(0.72 * a.steps):
            opt.param_groups[0]["lr"] = 0.00061
        pred = model(z[take])
        loss = F.smooth_l1_loss(pred, want[take], beta=0.4)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
    model.eval()
    with torch.inference_mode():
        est = torch.cat([model(block) for block in z.split(8192)]).cpu().numpy() * SCALE + before
    metrics = {}
    for k, name in ((1, "carry"), (2, "check")):
        sel = (~fit) & (roles == k)
        stats = {
            tag: summary(y, v, sel)
            for tag, v in [("hold", first), ("velocity", linear), ("prediction", est)]
        }
        metrics[name] = dict(n=int(sel.sum()), **stats)
        print(
            name,
            stats["prediction"]["error"],
            stats["hold"]["error"][-1],
            stats["velocity"]["error"][-1],
        )
    cfg = dict(
        version=VERSION,
        steps=a.steps,
        seed=a.seed,
        roles=metrics,
        fitting=int(fit.sum()),
        fitGames=sorted(map(int, np.unique(games[fit]))),
        passed=accepted(metrics),
    )
    with a.report.open("x", encoding="utf8") as f:
        json.dump(cfg, f, indent=2, allow_nan=False)
    if cfg["passed"]:
        data = {"track." + k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
        data.update(
            {
                "track.mu": mu.cpu().numpy(),
                "track.sd": sd.cpu().numpy(),
                "trackcfg": np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1"),
            }
        )
        with a.dest.open("xb") as f:
            np.savez_compressed(f, **data)


def read(f, cfg):
    if (
        cfg["version"] != VERSION
        or not cfg["passed"]
        or set(cfg["roles"]) != {"carry", "check"}
        or not accepted(cfg["roles"])
        or cfg["fitGames"] != sorted(k for k in pool.GROUPS["learn"] if k % 7)
    ):
        raise ValueError("Unqualified wrist path")
    model = Track()
    model.load_state_dict({k: torch.from_numpy(f["track." + k]) for k in model.state_dict()})
    mu, sd = [torch.from_numpy(f["track." + k]) for k in ("mu", "sd")]
    return model.eval(), mu, sd


@torch.inference_mode()
def predict(bundle, x, roles):
    model, mu, sd = bundle
    inp = torch.from_numpy(features(x, roles))
    first, velocity = references(x)
    return model(rating.apply(inp, mu, sd)).numpy() * SCALE + 0.50 * (first + velocity)


def residual(keys, expected):
    if keys.shape != (len(expected), 3, 42) or expected.shape[1:] != (3, 3):
        raise ValueError("Expected three native requests and three human frames")
    # Encounter magnifies height in its contact distance, convert back to metres.
    path = keys[:, :, 14:23].reshape(-1, 3, 3, 3).copy()
    path[:, :, :, 2] /= 1.65
    error = path - expected[:, None]
    norm = np.linalg.norm(error, axis=-1)
    return np.concatenate([keys, error.reshape(-1, 3, 9), norm, norm - norm[:, :1]], axis=2).astype("f")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("arrays", "report", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--steps", type=int, default=4500)
    p.add_argument("--seed", type=int, default=424892)
    p.add_argument("--device", default="cpu")
    train(p.parse_args())
