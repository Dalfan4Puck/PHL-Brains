"""Select a single small control change while in possession using actual randomized trials."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from phl_brains.ctu import geometry as g
from . import breakup, contrast, rejoin, rally

LOOK = 75
LABELS = ("retention", "moving", "possession")


def active(x):
    # Our own estimate, puck height, and current horizontal blade gap only.
    return (x[..., 1] >= 0.55) & (x[..., 29] < 1.20) & (x[..., -17] < 1.25)


def near_after_expiry(owner, contact, blocked, gap, slip, opposing, height, down, player):
    """Partial practice credit only, always report the normal control clock independently."""
    tick = np.arange(len(owner))
    last = np.maximum.accumulate(np.where(blocked | contact.any(1), tick, -100))
    ix = last.clip(min=0)
    return (
        (owner < 0)
        & (last >= 0)
        & (tick - last > 30)
        & (tick - last <= 55)
        & contact[ix, player]
        & (contact[ix].sum(1) == 1)
        & ~blocked[ix]
        & ~down
        & (gap < 0.55)
        & (slip < 3.5)
        & (height < 0.28)
        & (opposing > gap + 0.28)
    )


def measured(b, h, puck, owner, k, starts, goal):
    starts = np.asarray(starts)
    if (
        not len(starts)
        or starts.min() < 0
        or starts.max() >= len(puck)
        or (not goal and starts.max() + LOOK > len(puck))
    ):
        raise ValueError("Incomplete shift")
    i = 5 * k
    mine = owner == i
    theirs = owner == 5 - i
    gap = g.length(g.blade(b[:, i])[0] - puck[:, :3])
    other = g.length(g.blade(b[:, 5 - i])[0] - puck[:, :3])
    v = g.flat(b[:, i, 11:14])
    pace = g.length(v)
    slip = g.length(v - g.flat(puck[:, 3:6]))
    contacts = (h[..., 0] > 0) & (h[..., 1] > 0.003)
    blocked = (h[..., 6:8] > 0).any((1, 2))
    untroubled = near_after_expiry(
        owner, contacts, blocked, gap, slip, other, puck[:, 1], b[:, i, 3] > 0.5, i
    )
    close = mine.astype("f") + 0.52 * untroubled
    # Getting further away while drifting out of reach is worse than briefly coasting.
    spill = (owner < 0) & ~untroubled & ((gap > 1.10) | (slip > 6.4)) & (puck[:, 1] < 0.6)
    pressing = rally.duration(mine & contacts[:, i]) > 42
    exposed = (other < 0.7) & (other < gap + 0.12)
    space = (other - gap).clip(0, 1.8) / 1.8
    stopped = pace < 1
    retain = (
        close * (0.90 + 0.24 * space - 0.22 * exposed)
        - 0.25 * spill
        - 1.22 * theirs
        - 0.27 * pressing
        - 0.18 * stopped
    )
    moving = mine & (pace >= 4)
    margin = mine.astype("f") - theirs
    t = starts[:, None] + np.arange(LOOK)
    valid = t < len(owner)
    pos = t.clip(max=len(owner) - 1)
    # Once the opponent gets it the original carry is broken, even if we win again.
    quiet = ~np.maximum.accumulate(theirs[pos], axis=1)
    credit = retain[pos] + 0.22 * quiet * close[pos] + 0.16 * moving[pos]
    if goal:
        credit[t == len(owner) - 1] += 180.0 * goal * (1 - 2 * k)
    scores = np.stack([credit, moving[pos], margin[pos]], axis=-1)
    return (0.01 * (valid[..., None] * scores).sum(1)).astype("f")


def collect(root, begin, stop):
    return breakup.extract(root, begin, stop, selector=active, grade=measured)


def cache(root, begin, stop, path):
    data, spec, counts = collect(root, begin, stop)
    print(begin, stop, counts, flush=True)
    meta = json.dumps([begin, stop, spec, counts]).encode()
    with path.open("xb") as f:
        np.savez(f, **data, header=np.frombuffer(meta, "u1"))


def inputs(root, begin, stop, path):
    if path is None:
        return collect(root, begin, stop)
    from . import pool, spar

    with np.load(path, allow_pickle=False) as f:
        i, j, spec, counts = json.loads(f["header"].tobytes())
        z = {k: f[k] for k in f.files if k != "header"}
    with np.load(root / f"policy-{stop:04d}.npz", allow_pickle=False) as f:
        if spec != json.loads(f["meta"].tobytes()) or (i, j) != (begin, stop):
            raise ValueError("Mismatched lessons")
    n = counts["eligible"]
    if (
        z["x"].shape != (n, spar.INPUT)
        or not active(z["x"]).all()
        or not (np.isin(z["game"], pool.GROUPS["learn"]) & (z["game"] % 7 != 0)).all()
        or z["y"].shape != (n, 3)
        or any(not np.isfinite(v).all() for v in z.values())
    ):
        raise ValueError("Invalid practice")
    return z, spec, counts


class Player(rejoin.Player):
    """Surprise a carrier as little as possible. The ordinary input wins ties."""

    def select(self, effects, mask):
        estimate = contrast.changes(effects.mean(0).transpose(-1, -2))
        use = (estimate[:, 0] > 0) & (estimate[:, 1] >= 0) & (estimate[:, 2] > 0)
        score = 0.50 * effects[..., 0] + 0.20 * effects[..., 1] + 0.30 * effects[..., 2]
        gains = contrast.changes(score).masked_fill(~use[None], 0.0)
        return contrast.recommend(gains, mask, self.threshold)

    def decide(self, x, allowed):
        out = x.new_zeros(1, contrast.COUNT)
        if not bool(active(x)[0]):
            return out
        mask = torch.as_tensor([allowed], dtype=torch.bool, device=x.device)
        choice = self.select(self(x), mask)
        return out.scatter_(1, choice[:, None], 1.0)


def restore(cfg):
    if (
        cfg["mode"] != "both"
        or cfg["horizon"] != LOOK
        or not 1 <= cfg["voters"] <= 8
        or not 0 <= cfg["threshold"] <= 1
    ):
        raise ValueError("Wrong adjustment")
    return Player(cfg["voters"], cfg["threshold"])


def train(a):
    if not breakup.START < a.updates < a.through:
        raise ValueError("Need separate practice shifts")
    torch.manual_seed(a.seed)
    z, settings, counts = inputs(a.root, breakup.START, a.updates, a.fit)
    check, spec, valid = inputs(a.root, a.updates, a.through, a.check)
    if spec != {**settings, "trained": a.through}:
        raise ValueError("Incompatible policies")
    meta = {
        **settings,
        "algorithm": "stay-1",
        "horizon": LOOK,
        "voters": 5,
        "seed_stay": a.seed,
        "threshold": 0.012,
        "epochs": a.epochs,
    }
    net = contrast.fit(z, restore(meta).to(a.device), a.device, a.epochs)
    plain = contrast.fit(
        {**z, "y": z["base"]}, contrast.Panel(4, 0.008).to(a.device), a.device, a.epochs
    )
    data = rejoin.report(net, plain, check, a.device)
    for k, field in zip(rejoin.LABELS, LABELS, strict=True):
        if k != field:
            data[field] = data.pop(k)
    ok = all(
        data[key]["supported"] >= 250 and data[key].get("corrected", 0) > 0
        for key in (*LABELS, "original")
    )
    data.update(train=counts, check=valid, settings=meta, through=a.through, try_in_practice=ok)
    print(data, flush=True)
    with a.report.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=2)
    if ok and not a.preview:
        rally.save(a.player, net, meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(required=True)
    cmd = commands.add_parser("cache")
    cmd.add_argument("root", type=Path)
    cmd.add_argument("begin", type=int)
    cmd.add_argument("stop", type=int)
    cmd.add_argument("out", type=Path)
    cmd.set_defaults(fn=lambda a: cache(a.root, a.begin, a.stop, a.out))
    cmd = commands.add_parser("train")
    for k in ("root", "report", "player", "--fit", "--check"):
        cmd.add_argument(k, type=Path)
    for k, value in [("updates", 168), ("through", 208), ("seed", 94511), ("epochs", 26)]:
        cmd.add_argument("--" + k, type=int, default=value)
    cmd.add_argument("--device", default="cpu")
    cmd.add_argument("--preview", action="store_true")
    cmd.set_defaults(fn=train)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.fn(args)
