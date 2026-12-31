"""Small tactical value model from two real CTU rollouts of the same practice state."""

from pathlib import Path
import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import pool, mind


def geometry(o):
    # Both members of the pair get the same input, just before the first move.
    def dot(x, y):
        return (x * y).sum(1)

    def length(v):
        return np.linalg.norm(v, axis=1)

    def unit(v):
        return v / length(v).clip(0.05)[:, None]

    def cross(a, b):
        return (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) * o[:, 10]

    p = o[:, 15:17]
    v = o[:, 3:5]
    body, tip, opp = mind.relative(o)
    blade = o[:, 24:26]
    vel = o[:, 19:21]
    to = unit(o[:, 33:35] - body)
    ray = unit(p)
    delta = unit(p - body)
    goal = dot(body, to)
    along = dot(opp, to)
    reach = unit(p - blade)
    z = length(p)
    spine = np.column_stack([np.zeros(len(p)), np.ones(len(p))])
    cols = [
        o[:, 2],
        o[:, 4],
        o[:, 5],
        o[:, 6],
        o[:, 17],
        o[:, 23],
        o[:, 29],
        o[:, 36].clip(0, 9),
        o[:, 39],
        o[:, 82],
        o[:, 88].clip(0, 6),
        dot(vel, ray),
        dot(v, ray),
        goal.clip(-5, 5),
        along,
        dot(v, to),
        dot(ray, spine),
        cross(ray, spine),
        dot(vel - v, reach),
        dot(delta, to),
        cross(delta, to),
        dot(ray, unit(opp)),
        dot(ray, unit(v)),
        dot(ray, unit(body)),
        cross(ray, unit(body)),
        length(p - body),
        length(v - opp),
        length(vel - opp),
        length(p - tip),
        length(blade - tip),
        np.tanh(goal),
        np.tanh(z - 3),
        np.tanh(along / 5),
    ]
    for t in (0.2, 0.5, 0.95, 1.6):
        step = p + t * (0.8 * opp + 0.2 * vel - v)
        cols.extend(
            [
                length(step),
                dot(ray, step),
                cross(ray, unit(step)),
                length(step - blade).clip(0, 8),
                dot(body + (opp - v) * t, to).clip(-5, 5),
            ]
        )
    return np.column_stack(cols).astype("f")


def hold(mask, n):
    first = np.diff(np.r_[0, mask, 0])
    return float(np.any(np.flatnonzero(first < 0) - np.flatnonzero(first > 0) >= n))


def scored(o, trace, rival, attack):
    own, touch, moving, back, fore = trace.astype(bool).T
    theirs, stick = rival[:, :2].astype(bool).T
    before = np.r_[False, theirs[:-1]]
    # A possession switch carries more credit than contact with a contested disk.
    clean = own & touch & ~stick
    interrupt = touch & before
    sustained = hold(own, 50)
    future = np.arange(len(own))[:, None] + np.arange(30)
    future = future.clip(0, len(own) - 1)
    winning = bool((interrupt & (own[future].mean(1) > 0.74)).any())
    clear = bool((interrupt & ~theirs[future].any(1) & (np.arange(len(own)) < len(own) - 30)).any())
    two = float(np.any(clean & fore) and np.any(clean & back))
    # Avoid giving a long shove the same return as separate controlled touches.
    pressure = hold(touch & own, 50)
    play = np.sum(own & moving) / 100.0
    held = own.sum() / 100.0
    against = theirs.sum() / 100.0
    blocked = np.count_nonzero((o[:, 36] < 0.66) | (o[:, 2] < 1.0)) / 30.0
    score = (
        0.30 * held
        + 0.55 * play
        + 0.68 * sustained
        - 0.43 * against
        + 0.18 * two
        - 0.22 * pressure
        - 0.20 * blocked
    )
    if attack:
        score += 0.25 * hold(own, 100) - 0.28 * hold(theirs, 45)
    else:
        score += 0.38 * clear + 0.55 * winning + 0.12 * interrupt.any()
    return np.array(
        [score, held, play, sustained, against, float(clear), float(winning), pressure, blocked], "f"
    )


def records(folder, lookup, attack):
    records = {}
    for p in sorted(folder.glob("ice-*/link-*.npz")):
        with np.load(p, allow_pickle=False) as f:
            row, obs, cuts, ticks, t = [f[k] for k in ("coord", "obs", "cuts", "tcuts", "trace")]
        for k in range(0, len(row), 2):
            key = tuple(row[k, :2])
            if key in records or key not in lookup or not np.array_equal(row[k, :2], row[k + 1, :2]):
                raise ValueError("Wrong training example")
            i = k + ((lookup[key] // 5) ^ int(not attack))
            j = i ^ 1
            x = obs[cuts[i] : cuts[i + 1]]
            a, b = t[ticks[i] : ticks[i + 1]], t[ticks[j] : ticks[j + 1]]
            records[key] = x[0], scored(x, a, b, attack)
    return records


def dataset(source, a, b, attack=False):
    d = pool.load(source, "learn")
    focus = dict(zip(zip(d["game"], d["tick"]), d["focus"]))
    v, w = records(a, focus, attack), records(b, focus, attack)
    keys = sorted(set(v) & set(w))
    if not keys:
        raise ValueError("No matching starts")
    err = np.array([np.max(np.abs(v[k][0] - w[k][0])) for k in keys])
    # A reused practice host can occasionally produce a different initial pose.
    # No branch with a mismatching observation can supply a paired label.
    use = [k for k, e in zip(keys, err) if e < 0.002]
    print("matched", len(use), "of", len(keys), "scheduled", len(v), len(w), flush=True)
    o = np.stack([v[k][0] for k in use])
    x = geometry(o)
    pair = np.stack([[v[k][1], w[k][1]] for k in use])
    return x, pair, np.asarray(use)


class Selector(nn.Module):
    def __init__(self, inputs, width=24):
        super().__init__()
        self.cfg = dict(inputs=inputs, width=width)
        self.net = nn.Sequential(
            nn.Linear(inputs, width),
            nn.Tanh(),
            nn.Dropout(0.23),
            nn.Linear(width, width // 2),
            nn.SiLU(),
            nn.Linear(width // 2, 4),
        )

    def forward(self, x):
        return self.net(x)


def outcome(model, o):
    nets, mu, sd, settings = model
    x = torch.from_numpy(((geometry(o) - mu) / sd).clip(-3, 3))
    decision = torch.stack([m(x) for m in nets]).mean(0)[0]
    return float(decision[0]), settings


def fit(x, pair, ix, n):
    mu = x[ix].mean(0)
    sd = x[ix].std(0).clip(0.14)
    inputs = torch.from_numpy(((x - mu) / sd).clip(-3, 3))
    diff = pair[:, 1] - pair[:, 0]
    target = torch.from_numpy(np.clip(diff[:, [0, 3, 4, 5]], -2, 2))
    nets = []
    for _ in range(n):
        model = Selector(len(mu))
        sample = np.random.choice(ix, len(ix))
        opt = torch.optim.AdamW(model.parameters(), lr=0.007, weight_decay=0.24)
        for j in range(29):
            out = model(inputs[sample])
            loss = F.smooth_l1_loss(out, target[sample], beta=0.82)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        nets.append(model.eval())
    return nets, mu, sd, inputs


def crossfit(x, pair, keys):
    vote = np.zeros(len(x), "f")
    for i in range(5):
        use = keys[:, 0] % 5 != i
        if use.all():
            continue
        nets, mu, sd, inp = fit(x, pair, np.flatnonzero(use), 12)
        with torch.inference_mode():
            vote[~use] = torch.stack([m(inp[~use])[:, 0] for m in nets]).mean(0).numpy()
    for title, mask in [
        ("steady", vote > 999),
        ("pressure", vote < 999),
        ("forecast", vote > 0),
        ("conservative", vote > 0.12),
        ("permissive", vote > -0.12),
    ]:
        group = pair[np.arange(len(x)), mask.astype(int)]
        print(title, int(mask.sum()), group.mean(0).round(3), flush=True)
    return vote


def load(f, spec):
    nets = []
    for i, conf in enumerate(spec["nets"]):
        model = Selector(**conf)
        model.load_state_dict({k: torch.from_numpy(f[f"tactic{i}." + k]) for k in model.state_dict()})
        nets.append(model.eval())
    return nets, f["tmu"], f["tsd"], spec


def train(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    x, pair, keys = dataset(a.source, a.steady, a.alternate, a.attack)
    if len(pair) < 64:
        raise ValueError("Not enough games")
    crossfit(x, pair, keys)
    if not a.parent:
        return
    nets, mu, sd, _ = fit(x, pair, np.arange(len(x)), a.ensemble)
    with np.load(a.parent, allow_pickle=False) as f:
        w = dict(f)
    cfg = json.loads(w["settings"].tobytes())
    if cfg["format"] != "duel-press-1" or "tactic" in cfg:
        raise ValueError("Bad policy")
    cfg["tactic"] = dict(
        nets=[n.cfg for n in nets], attack=a.attack, limit=a.limit, seed=a.seed, samples=len(x)
    )
    w.update(tmu=mu, tsd=sd, settings=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1"))
    for i, m in enumerate(nets):
        w.update(mind.arrays(m, f"tactic{i}."))
    with a.dest.open("xb") as f:
        np.savez_compressed(f, **w)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "steady", "alternate"):
        p.add_argument(k, type=Path)
    p.add_argument("--parent", type=Path)
    p.add_argument("--dest", type=Path)
    p.add_argument("--attack", action="store_true")
    p.add_argument("--seed", type=int, default=7272)
    p.add_argument("--ensemble", type=int, default=12)
    p.add_argument("--limit", type=float, default=0.0)
    train(p.parse_args())
