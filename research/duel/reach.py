"""Learn the value of a reach using neural predictions of both blades.

The contact exercise changes a request at the current decision. Its clock
starts at phase zero. A match uses the player's real phase. Only the current
actor's own observations and prior request enter either model.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from . import data, lifeline, mind, motion, native, observer, physical, pool, run
from research.mentor import student


@torch.inference_mode()
def views(path, eye, q, ids, device):
    """Recover the observer's history. Neither opponent observations nor the
    ownership label are needed. Confirm the actual sequence before joining.
    """
    with np.load(path, allow_pickle=False) as f:
        rows, source, commands = f["row"], f["view"], f["controls"][:, :, 1]
    if not np.isin(rows[:, 0], pool.GROUPS["learn"]).all():
        raise ValueError("Practice only")
    lookup = {}
    for j, key in enumerate(rows):
        lookup.setdefault(tuple(key), []).append(j)
    pos = []
    for i in ids:
        t = int(q["tick"][i])
        seat = int(q["seat"][i])
        match = [
            j
            for j in lookup[tuple(q["route"][i])]
            if np.array_equal(source[j, t], q["raw"][i, data.SELECT])
            and np.array_equal(commands[j, t], q["keys"][i, 0, seat])
            and np.array_equal(commands[j, t - 1, 5:8], q["prior"][i])
        ]
        if not match or t < 1:
            raise ValueError("Missing exact training view")
        if any(not np.array_equal(source[j, : t + 1], source[match[0], : t + 1]) for j in match):
            raise ValueError("Ambiguous history")
        pos.append(match[0])
    if not eye[-1].get("sticks"):
        raise ValueError("Need the blade predictor")
    net, mu, sd, spec = eye
    net.to(device)
    predicted = []
    for start in range(0, len(rows), 96):
        o = data.expand(source[start : start + 96])
        x = observer.batch(o, True)
        inp = torch.from_numpy(((x - mu) / sd).clip(-6, 6)).to(device)
        y = net(inp)[0]
        owner = (y[..., :3] / spec["temperature"]).softmax(-1)
        predicted.append(torch.cat((owner, y[..., 12:16]), -1).cpu().numpy())
    reading = np.concatenate(predicted)[pos, q["tick"][ids]]
    belief = q["pred"][ids].copy()
    belief[:, :3] = reading[:, :3]
    blade = observer.anticipate.estimate(q["raw"][ids]) + reading[:, 3:]
    return belief, blade


def geometry(path, x, rival, heights):
    """Gap and relative velocity through the nearest point on each segment."""

    # path is N x actions x intervals x (blade XYZ, puck XYZ), in a stationary
    # right, forward, up frame. Mirror into a single handedness at the input.
    def length(a):
        return a.square().sum(-1, keepdim=True).sqrt()

    def dot(a, b):
        return (a * b).sum(-1, keepdim=True)

    def block(a):
        return a.flatten(-2)

    gap = path[..., 3:] - path[..., :3]
    start = torch.cat((x[..., 18:20], heights), -1).unsqueeze(-2)
    prior = torch.cat((start, gap[:, :, :-1]), -2)
    change = gap - prior
    frac = (-dot(prior, change) / dot(change, change).clamp_min(1e-6)).clamp(0, 1)
    reach = prior + frac * change
    yaw = torch.deg2rad(x[:, :, None, 70:71])
    normal = torch.cat((yaw.cos(), -yaw.sin()), -1)
    hand = torch.cat((yaw.sin(), yaw.cos()), -1)
    edge = dot(normal, reach[..., :2])
    delta = dot(normal, change[..., :2])
    along = dot(hand, reach[..., :2])
    # The rival is estimated by the single-player tracker, not the opposing policy.
    at = torch.tensor([1 / 3, 2 / 3, 1.0], dtype=x.dtype, device=x.device)[None, None, :, None]
    opp = rival[:, None, None, :2] * (1 - at) + rival[:, None, None, 2:] * at
    zone = x[:, :, None, 39:41]
    point = length(reach)
    contact = torch.exp(-((point - 0.159).clamp_min(0) / 0.18).square())
    closing = dot(change, prior) / length(prior).clamp_min(0.06)
    away = dot(change[..., :2], zone)
    near = length(gap)
    out = torch.cat(
        [
            gap,
            change,
            reach,
            point,
            near,
            closing,
            edge,
            delta,
            along,
            contact,
            dot(change[..., :2], opp),
            dot(reach[..., :2], opp),
            away,
            away * contact,
            contact * delta,
            contact * edge,
            torch.exp(-4 * near),
            path[..., 2:3],
        ],
        -1,
    )
    return block(out).clamp(-7, 7)


def panel(o, prior, order, belief, enemy, phase, forward, device):
    n = len(o)
    flip = student.flip(o[:, 10])
    a = physical.features(o, prior, order, belief)
    choices = np.broadcast_to(order[:, None, :], (n, len(native.ACTIONS), 8)).copy()
    choices[:, :, 5:] = a[:, :, 68:71] * flip[:, None]
    choices[:, 0] = order
    ask = motion.command(o[:, None], prior[:, None], choices)
    z = motion.sensors(o, prior, phase)
    base = motion.reference(o, phase)
    net, (xm, xs, um, us, ym, ys), _ = forward

    def asf(v):
        return torch.as_tensor(v, dtype=torch.float32, device=device)

    t = asf((z - xm) / xs).clamp(-7, 7)
    u = asf((ask - um) / us).clamp(-7, 7)
    t = t[:, None].expand(-1, u.shape[1], -1)
    motion_delta = net(t.flatten(0, 1), u.flatten(0, 1)).view(n, u.shape[1], 3, 6)
    predicted = motion_delta * asf(ys) + asf(ym) + asf(base)[:, None]
    height = asf(o[:, 18] - o[:, 26])[:, None, None].expand(-1, u.shape[1], 1)
    rival = asf(enemy * flip[:, [0, 1, 0, 1]])
    x = asf(a)
    geo = geometry(predicted, x, rival, height)
    reach = torch.cat([geo, geo - geo[:, :1]], -1)
    # Both ablations get identical wrist, position and old geometric features.
    # One also sees the learned trajectory of our blade and the other one.
    return x, reach, choices


def load_motion(path, device):
    with np.load(path, allow_pickle=False) as f:
        m = motion.read(f, json.loads(f["motioncfg"].tobytes()))
    m[0].to(device)
    return m


@torch.inference_mode()
def lesson(args):
    device = args.device
    _, _, _, weight, game, who, raw, late, drift, _, ids = physical.gather(args.source, args.trials)
    clean = (np.abs(raw[:, 0, [0, 1]] - raw[:, -1, [0, 1]]).max(1) < 0.08) & (drift <= 1e-4)
    clean &= (raw[:, 0, 7:9] == raw[:, -1, 7:9]).all(1)
    ids = ids[clean]
    if not np.isin(game[clean], pool.GROUPS["learn"]).all():
        raise ValueError("Wrong games")
    with np.load(args.source, allow_pickle=False) as f:
        q = {k: f[k] for k in ("route", "tick", "raw", "keys", "prior", "pred", "seat")}
    with np.load(args.reader, allow_pickle=False) as f:
        eye = observer.read(f, json.loads(f["eyeinfo"].tobytes()))
    belief, enemy = views(args.samples, eye, q, ids, device)
    forward = load_motion(args.motion, device)
    steps = []
    for i in range(0, len(ids), 384):
        s = slice(i, i + 384)
        j = ids[s]
        o = q["raw"][j]
        u = q["keys"][j, 0, q["seat"][j]]
        x, g, _ = panel(o, q["prior"][j], u, belief[s], enemy[s], 0, forward, device)
        steps.append(torch.cat([x, g], -1).cpu().numpy())
    table = np.concatenate(steps)
    print("rows", len(ids), "omitted", int((~clean).sum()), "dimensions", table.shape, flush=True)
    vals = raw[clean, :-1].copy()
    vals[:, 0] = 0.5 * (raw[clean, 0] + raw[clean, -1])
    return table, vals, game[clean], who[clean], late[clean], weight[clean]


def evaluate(name, idx, ranks, utility, vals, threshold):
    j = np.flatnonzero(idx)
    scores = ranks[j]
    best = np.where(scores.max(1) > threshold, scores.argmax(1), 0)
    d = utility[j, best] - utility[j, 0]
    core = [
        "own",
        "theirs",
        "speedOwn",
        "lateOwn",
        "lateTheirs",
        "ownHit",
        "exact",
        "clear",
        "safe",
        "bad",
        "battle",
        "follow",
        "frozen",
        "ended",
    ]
    before = vals[j, 0]
    after = vals[j, best]
    scores = {
        k: [float(a.sum()), float(b.sum())]
        for k, a, b in zip(native.MEASURES, before.T, after.T)
        if k in core
    }
    result = dict(
        n=len(j),
        chosen=np.bincount(best, minlength=11).tolist(),
        benefit=float(d.mean()),
        wins=int((d > 0.1).sum()),
        losses=int((d < -0.1).sum()),
        counts=scores,
    )
    print(
        name,
        len(j),
        int((best != 0).sum()),
        "picked",
        round(float(d.mean()), 4),
        "win/loss",
        result["wins"],
        result["losses"],
        "sum change",
        *[
            k + (" %.2f" % (scores[k][1] - scores[k][0]))
            for k in ("own", "theirs", "ownHit", "exact", "clear", "bad")
        ],
        flush=True,
    )
    return result


def train(args):
    d = args.device
    a, vals, g, who, late, w = lesson(args)
    mask = g % 7 != 0
    utility = physical.utility(vals, late[:, None])
    aux = vals[:, :, [0, 1, 3, 4, 6, 7, 8, 10]]
    if not np.isfinite(a).all() or not np.isfinite(utility).all():
        raise ValueError("Nonfinite choice")

    def t(a):
        return torch.as_tensor(a, dtype=torch.float32, device=d)

    fit = torch.as_tensor(mask, device=d)
    weight = t(w.clip(0.08, 1.2))
    weight /= weight[fit].mean()
    game = torch.as_tensor(g, device=d)
    checks = {}
    for learned in (False, True):
        torch.manual_seed(args.seed)
        x = t(a)
        if not learned:
            x = x.clone()
            x[..., 109:] = 0
        mu = x[fit].double().mean((0, 1)).float()
        sd = x[fit].double().std((0, 1)).float().clamp_min(0.015)
        norm = ((x - mu) / sd).clamp(-6.0, 6.0)
        nets = [lifeline.Contact(x.shape[-1], width=112).to(d) for _ in range(args.count)]
        lifeline.fit(nets, norm, t(utility), t(aux), weight, game, fit, args.steps, args.seed, 0.002)
        with torch.inference_mode():
            score = lifeline.predict(nets, norm).cpu().numpy()
        label = "predicted" if learned else "without"
        print(label, flush=True)
        checks[label] = {
            k: evaluate(k, m, score, utility, vals, args.threshold)
            for k, m in (
                ("attack", ~mask & (who == 1)),
                ("contest", ~mask & (who == 2)),
                ("behind", ~mask & late),
            )
        }
    spec = dict(
        architecture=nets[0].cfg,
        seed=args.seed,
        count=args.count,
        threshold=args.threshold,
        fit=int(mask.sum()),
        check=int((~mask).sum()),
        reader=run.digest(args.reader),
        motion=run.digest(args.motion),
        steps=args.steps,
    )
    params = {"reach.mu": mu.cpu().numpy(), "reach.sd": sd.cpu().numpy()}
    for i, net in enumerate(nets):
        params.update(mind.arrays(net, f"reach.{i}."))
    with args.dest.open("xb") as f:
        np.savez_compressed(
            f, **params, reachcfg=np.frombuffer(json.dumps(spec, sort_keys=True).encode(), "u1")
        )
    with args.report.open("x", encoding="utf8") as f:
        json.dump(dict(config=spec, held=checks), f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("samples", "source", "trials", "reader", "motion", "dest", "report"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=29333)
    p.add_argument("--steps", type=int, default=390)
    p.add_argument("--threshold", type=float, default=0.19)
    p.add_argument("--count", type=int, default=7)
    torch.set_num_threads(1)
    train(p.parse_args())
