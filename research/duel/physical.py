"""Rank bounded wrist changes from paired, short native trials.

Every candidate sees the same *observed* pose and original neural request.
Input geometry is expressed relative to the stick and projected onto its blade.
The native label describes the value of departing from that request.
"""

from pathlib import Path
import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from research.mentor import student
from . import native, mind

STEPS = native.ACTIONS
fields = native.MEASURES


def features(o, prior, order, belief, steps=STEPS):
    """No current contact, true ownership, stored coordinates or opponent order."""
    h = o[:, 10]
    flip = student.flip(h)
    local = flip[:, :2]
    old = prior * flip
    ask = order[:, 5:8] * flip
    velocity = o[:, 3:5] * local
    puck = o[:, 15:17] * local
    speed = o[:, 19:21] * local
    blade = o[:, 24:26] * local
    tip = o[:, 27:29] * local
    body, enemy, rv = mind.relative(o)
    enemy, rv, body = (y * local for y in (enemy, rv, body))
    angle = student.angles(blade)
    target = student.angles(puck)
    shift = puck - blade
    inside = enemy - puck

    def gap(u):
        return np.linalg.norm(u, axis=-1)

    to = o[:, 33:35] * local - body
    away = to / gap(to)[:, None].clip(0.01)
    threat = (away * body).sum(-1)
    toward = (rv * away).sum(-1)
    common = np.column_stack(
        [
            h,
            old,
            (ask - old),
            order[:, 0] * h,
            order[:, 1:5],
            velocity,
            blade,
            tip - velocity,
            shift,
            speed - tip,
            speed - velocity,
            body,
            enemy - blade,
            rv - velocity,
            o[:, [18, 21, 26, 29, 88]],
            inside,
            threat,
            toward,
            away,
            gap(inside),
            gap(body),
            gap(puck - body),
            gap(rv - velocity),
            belief[:, 1:11],
            angle,
            angle - old[:, 1:],
            target - angle,
            (belief[:, 11:15].reshape(-1, 2, 2) * local[:, None]).reshape(len(h), 4),
        ]
    )
    acts = ask[:, None, :] + (steps[None] if steps.ndim == 2 else steps)
    aim = np.clip(
        old[:, None] + np.clip(acts - old[:, None], -student.LIMIT, student.LIMIT),
        student.LO,
        student.HI,
    )
    pitch, yaw = np.moveaxis(np.deg2rad(aim[:, :, 1:]), -1, 0)
    shaft = np.stack([np.sin(yaw), np.cos(yaw)], axis=-1)
    edge = np.stack([np.cos(yaw), -np.sin(yaw)], axis=-1)
    point = shaft * (2.50 * np.cos(pitch))[..., None] + np.array([-0.5, 0.30], "f")

    def rel(u):
        u = np.broadcast_to(u, edge.shape)
        return np.stack([(u * edge).sum(-1), (u * shaft).sum(-1), gap(u)], axis=-1)

    components = [
        np.broadcast_to(common[:, None], (*aim.shape[:2], common.shape[1])),
        np.broadcast_to(steps, aim.shape),
        aim,
        aim - ask[:, None],
        aim - old[:, None],
        (target[:, None] - aim[:, :, 1:]).clip(-35, 35),
        rel(point - blade[:, None]),
        rel(inside[:, None]),
        rel(shift[:, None]),
    ]
    for dt in (0.045, 0.089, 0.145):
        held = belief[:, 11:13] * local * 0.45
        drift = 0.59 * speed + 0.41 * held / 0.1
        x = puck + dt * (drift - velocity)
        intercept = body + dt * (rv - velocity)
        diff = x[:, None] - point
        components.extend(
            [rel(diff), rel(intercept[:, None] - point), np.exp(-5 * gap(diff))[..., None]]
        )
    return np.concatenate(components, -1).astype("f")


def utility(values, behind):
    # Continuous terms value control at speed and a second clean touch.
    # Defenders can earn a separate benefit for a verified interruption even
    # if the next touch is impossible. A clear toward our own goal costs them.
    y = {k: values[..., j] for j, k in enumerate(fields)}
    take = (
        1.17 * y["own"]
        + 0.57 * y["speedOwn"]
        + 0.91 * y["lateOwn"]
        + 0.81 * y["best"]
        + 0.22 * y["follow"]
    )
    deny = -1.17 * y["theirs"] - 0.65 * y["lateTheirs"]
    poke = (
        (0.35 + 0.35 * behind) * y["exact"]
        + (0.5 + 0.91 * behind) * y["clear"]
        + (0.15 + 0.45 * behind) * y["safe"]
    )
    exit = (
        0.105 * y["progress"].clip(-2.0, 2.0)
        + 0.14 * y["separation"]
        - 0.5 * y["bad"]
        - 0.35 * y["battle"]
        - 0.12 * y["frozen"]
    )
    return take + deny + poke + exit + 5 * y["ended"]


def gather(path, root, partial=False):
    with np.load(path, allow_pickle=False) as z:
        q = dict(z)
    records = []
    lost = []
    for p in sorted(root.glob("part-*/b-*.npz")):
        with np.load(p, allow_pickle=False) as a:
            if not np.array_equal(a["options"], STEPS) or list(a["fields"]) != fields:
                raise ValueError("Actions")
            ids = a["ids"]
            if not np.array_equal(q["route"][ids], a["route"]) or not np.array_equal(
                q["tick"][ids], a["tick"]
            ):
                raise ValueError("Practice mixup")
            lost.extend(a["lost"])
            records.append([a[k] for k in ("ids", "scores", "drift", "miss")])
    ids, raw, drift, miss = [np.concatenate(parts) for parts in zip(*records)]
    order = np.argsort(ids)
    ids, raw, drift, miss = [x[order] for x in (ids, raw, drift, miss)]
    n = len(q["who"])
    taken = np.r_[ids, np.asarray(lost, dtype=int)]
    if len(taken) != len(np.unique(taken)) or (not partial and len(taken) != n):
        raise ValueError("Every practice pose required exactly once")
    game = q["route"][ids, 0]
    if not np.isin(game, [i for i in range(1, 41) if i % 8]).all():
        raise ValueError("Practice only")
    o = q["raw"][ids]
    belief = q["pred"][ids]
    order = q["keys"][ids, 0, q["seat"][ids]]
    x = features(o, q["prior"][ids], order, belief)
    who = q["who"][ids]
    # Privileged label only. The player has to infer urgency from lagged views.
    b = q["rig"][ids]
    slot = q["seat"][ids] * 5
    i = np.arange(len(ids))
    d = gather_lead(b[i, slot][:, [4, 6]], b[i, 5 - slot][:, [4, 6]], slot)
    trailing = (d > 0.65) & (who == 2)
    y = utility(raw, trailing[:, None])
    k = native.CLONE
    noise = abs(y[:, 0] - y[:, k])
    zero = abs(raw[:, 0, 0] - raw[:, k, 0])
    spread = np.ptp(raw[:, :k, 0], axis=1)
    print(
        "resets",
        len(ids),
        "lost",
        len(lost),
        "null >.1",
        sum(zero > 0.1),
        "spread >.1",
        sum(spread > 0.1),
        "null changed",
        int((noise > 0.2).sum()),
        "offset",
        int((drift > 1e-5).sum()),
        flush=True,
    )
    print("puck error, m", np.median(miss, axis=(0, 1)), flush=True)
    avg = y[:, :k].copy()
    avg[:, 0] = y[:, [0, k]].mean(1)
    label = avg - avg.mean(1, keepdims=True)
    aux = raw[:, :k, [0, 1, 3, 4, 6, 7, 8, 9, 10]]
    aux[:, 0] = (raw[:, [0, k]][:, :, [0, 1, 3, 4, 6, 7, 8, 9, 10]]).mean(1)
    # Downweight mismatched examples and all noisy duplicate resets. A large
    # change of starting pose is never a positive target.
    distance = miss.mean(1) @ np.array([0.5, 0.3, 0.15, 0.05], "f")
    quality = np.exp(-noise * 1.2) * (drift <= 0.0001) * (0.11 + 0.89 * np.exp(-4.5 * distance))
    fidelity = (q["truth"][ids][:, 2::3] == who[:, None]).mean(1)
    quality *= 0.8 + 0.2 * (fidelity > 0.0)
    weight = quality * (0.15 + 0.85 * np.std(label, axis=1).clip(0, 1.35))
    print("cases", x.shape, "valid weight", float(weight.sum()), "late", sum(trailing), flush=True)
    if not all(np.isfinite(t).all() for t in (x, label, weight, aux)):
        raise ValueError("Invalid contact")
    return x, label, aux, weight, game, who, raw, trailing, drift, noise, ids


def gather_lead(me, other, slot):
    from phl_brains.ctu.geometry import NET

    target = np.column_stack([np.zeros_like(slot), (slot * 0.4 - 1) * NET])
    line = target - other
    return ((other - me) * line).sum(-1) / np.linalg.norm(line, axis=-1).clip(0.1)


class Rank(nn.Module):
    def __init__(self, inputs, width=104):
        super().__init__()
        self.cfg = dict(inputs=inputs, width=width)
        self.shared = nn.Sequential(
            nn.Linear(inputs, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
        )
        self.head = nn.Linear(width, 10)

    def forward(self, x):
        z = self.head(self.shared(x))
        return z[..., 0] - z[..., 0].mean(-1, keepdim=True), z[..., 1:]


def read(f, spec):
    models = []
    for n in range(spec["count"]):
        m = Rank(**spec["cfg"])
        m.load_state_dict({k: torch.from_numpy(f[f"rank{n}." + k]) for k in m.state_dict()})
        models.append(m.eval())
    return models, f["knmu"], f["knsd"], spec


def choose(values, penalty=0.08):
    advantage = values - values[..., :1]
    risk = advantage.std(0, unbiased=False)
    cost = torch.as_tensor(STEPS, device=values.device) / torch.tensor(
        [1.0, 5.0, 10.0], device=values.device
    )
    return advantage.mean(0) - 0.48 * risk - penalty * cost.square().sum(-1)


def score_training(q, picks, used, who, late, raw, trial):
    rows = []
    for name, case in (("attack", who == 1), ("defense", who == 2), ("trailing", late)):
        j = np.flatnonzero(used & case)
        take = picks[j]
        x = q[j]
        truth = x - x[:, :1]
        chosen = truth[np.arange(len(j)), take]
        p = raw[j, take]
        r = raw[j, 0]
        stats = dict(
            part=name,
            cases=len(j),
            active=int((take > 0).sum()),
            gain=float(chosen.mean()),
            oracle=float(truth.max(-1).mean()),
            favorable=int((chosen > 0.15).sum()),
            worse=int((chosen < -0.15).sum()),
            neutral=float((abs(chosen) <= 0.15).mean()),
            delta=list(map(float, (p - r).mean(0))),
            actions=np.bincount(take, minlength=len(STEPS)).tolist(),
        )
        rows.append(stats)
        print(
            trial,
            name,
            len(j),
            stats["active"],
            round(chosen.mean(), 4),
            round(stats["oracle"], 3),
            stats["favorable"],
            stats["worse"],
            np.round((p - r)[:, [0, 1, 7, 8, 10]].mean(0), 4),
            flush=True,
        )
    return rows


def fit(a):
    torch.manual_seed(a.seed)
    if a.device == "cuda":
        torch.set_float32_matmul_precision("high")
    parts = gather(a.source, a.trials, a.partial)
    feats, y, aux, w, game, who, raw, behind, drift, noise, ids = parts
    check = game % 7 == 0
    dev = a.device
    z, val, observed, weight = [
        torch.as_tensor(t, dtype=torch.float32, device=dev) for t in (feats, y, aux, w)
    ]
    train = torch.as_tensor(np.flatnonzero(~check), device=dev)
    mu = z[train].double().mean((0, 1)).float()
    sd = z[train].double().std((0, 1)).float().clamp_min(0.045)
    z = ((z - mu) / sd).clamp(-5, 5)
    # Each fit uses a fresh initialization and a separate draw of mini-batches.
    fits = []
    packs = {}
    for n in range(a.count):
        net = Rank(z.shape[-1]).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=0.00275, weight_decay=0.07)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 0.00275, total_steps=a.steps, pct_start=0.085)
        for k in range(a.steps):
            i = train[torch.randint(len(train), (256,), device=dev)]
            xx = z[i]
            xx = xx + 0.02 * torch.randn_like(xx[:, :1])
            prediction, details = net(xx)
            value = F.smooth_l1_loss(prediction, val[i], reduction="none", beta=0.64).mean(1)
            goals = F.binary_cross_entropy_with_logits(details, observed[i], reduction="none").mean(
                (1, 2)
            )
            policy = F.cross_entropy(prediction * 1.7, (val[i] * 1.8).softmax(-1), reduction="none")
            loss = (weight[i] * (value + 0.19 * policy + 0.52 * goals)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.1)
            opt.step()
            sch.step()
        with torch.inference_mode():
            fits.append(net.eval()(z)[0].cpu())
            packs.update(mind.arrays(net, f"rank{n}."))
    predictions = torch.stack(fits)
    quality = choose(predictions).numpy()
    best = quality.argmax(-1)
    gain = quality.max(-1)
    using = np.where(gain > a.limit, best, 0)
    rows = score_training(y, using, check, who, behind, raw, "game check")
    print("action counts", [r["actions"] for r in rows], flush=True)
    if a.partial:
        return
    cfg = dict(cfg=net.cfg, seed=a.seed, fit=len(train), count=a.count, steps=a.steps, limit=a.limit)
    with a.dest.open("xb") as f:
        np.savez_compressed(
            f,
            params=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1"),
            knmu=mu.cpu().numpy(),
            knsd=sd.cpu().numpy(),
            **packs,
        )
    if a.report:
        with a.report.open("x", encoding="utf8") as f:
            json.dump(
                dict(
                    model=cfg,
                    fields=fields,
                    readout=rows,
                    resetDelta=float(np.median(drift)),
                    noisy=int((noise > 0.2).sum()),
                ),
                f,
                indent=2,
                allow_nan=False,
            )


def apply(bundle, o, prior, order, belief, wait):
    """Revalue the current request. A previous intervention cannot prescribe a follow-up."""
    members, mu, sd, spec = bundle
    own, rival = map(float, belief[0, 1:3])
    mode = 1 if own > rival else 2
    prev, rest = wait or (0, 0)
    blank = [0.0, 0.0, 0.0, 0.0]
    if max(own, rival) < 0.50:
        return order, None, blank
    if prev == mode and rest > 0:
        return order, (mode, rest - 1), blank
    # Training covers contests with a nearby skater and a low puck. Keep
    # the underlying wrist for races, distant plays and shots in flight.
    if (
        not spec["enabled"][mode - 1]
        or o[0, 18] >= 0.38
        or o[0, 17] >= 3.4
        or o[0, 82] >= 5.0
        or o[0, 9] > 0.5
    ):
        return order, None, blank
    if mode == 1:
        reach = min(1.0, float(belief[0, 10]) * 2.4)
    else:
        reach = min(1.0, float(belief[0, 6]) * 3.2)
        if o[0, 29] >= 2.1:
            return order, None, blank
    if reach < 0.26:
        return order, None, blank
    x = features(o, prior[:, 5:8], order, belief)
    z = torch.from_numpy(((x - mu) / sd).clip(-5, 5))
    values = choose(torch.stack([m(z)[0] for m in members]))[0]
    pick = int(values.argmax())
    quality = float(values[pick])
    if not pick or quality < spec["limit"]:
        return order, None, [float(mode), 0.0, quality, 0.0]
    # Require confident pressure and leave room for the player's next
    # response to the real puck, including any change of possession.
    gain = (
        spec["gain"]
        * reach
        * min(1.0, max(own, rival) * 1.35)
        * min(1.0, 0.53 + (quality - spec["limit"]) * 1.8)
    )
    change = STEPS[pick].copy()
    change[0] = change[0] if gain >= 0.56 else 0
    change[1:] *= gain
    old = prior[:, 5:8]
    request = order.copy()
    aimed = order[:, 5:8] + change * student.flip(o[:, 10])
    request[:, 5:8] = np.clip(
        old + np.clip(aimed - old, -student.LIMIT, student.LIMIT), student.LO, student.HI
    )
    if not np.any(abs(request - order) > 1e-4):
        return order, None, [float(mode), 0.0, quality, 0.0]
    return request, (mode, 2), [float(mode), float(pick), quality, gain]


def attach(a):
    with np.load(a.parent, allow_pickle=False) as f:
        d = dict(f)
    cfg = json.loads(d["settings"].tobytes())
    with np.load(a.ranks, allow_pickle=False) as f:
        spec = json.loads(f["params"].tobytes())
        d.update({k: f[k] for k in f.files if k != "params"})
    if cfg["format"] != "duel-press-1" or "native" in cfg:
        raise ValueError("Unmatched player")
    spec.update(enabled=[a.role != "defend", a.role != "attack"], gain=a.gain)
    cfg["native"] = spec
    d["settings"] = np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1")
    with a.output.open("xb") as f:
        np.savez_compressed(f, **d)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "trials", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("--seed", type=int, default=67147)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--steps", type=int, default=1460)
    p.add_argument("--limit", type=float, default=0.23)
    p.add_argument("--partial", action="store_true", help="Inspect only. Never save partial weights.")
    p.add_argument("--report", type=Path)
    torch.set_num_threads(1)
    fit(p.parse_args())
