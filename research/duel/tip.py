"""Decide when to quiet, turn or reach the last few centimetres.

Outcomes are predictions of a two-decision change relative to the original
choice. They are kept separate from the player's estimates at the time.
"""

from pathlib import Path
from collections import Counter
import argparse
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from research.mentor import student
from . import gesture, physical, mind, motion, observer, pool, reach, run


def gather(source, root, partial=False):
    with np.load(source, allow_pickle=False) as f:
        q = dict(f)
    if not np.isin(q["route"][:, 0], pool.GROUPS["learn"]).all():
        raise ValueError("Training games only")
    seen = set()
    groups = []
    for p in sorted(root.glob("part-*/b-*.npz")):
        with np.load(p, allow_pickle=False) as f:
            ids = f["ids"]
            if (
                not np.array_equal(f["options"], gesture.ACTIONS)
                or f["fields"].tolist() != gesture.FIELDS
                or not np.array_equal(f["route"], q["route"][ids])
                or not np.array_equal(f["tick"], q["tick"][ids])
            ):
                raise ValueError("Mixed lessons")
            pending = np.r_[ids, f["lost"]].tolist()
            if seen.intersection(pending) or len(pending) != len(set(pending)):
                raise ValueError("Repeated contest")
            seen.update(pending)
            groups.append(tuple(f[k] for k in ("ids", "scores", "drift", "miss")))
    if not partial and seen != set(range(len(q["who"]))):
        raise ValueError("Incomplete contest set")
    if not groups:
        raise ValueError("No trials")
    ids, raw, drift, miss = [np.concatenate(a) for a in zip(*groups)]
    ix = np.argsort(ids)
    ids, raw, drift, miss = [z[ix] for z in (ids, raw, drift, miss)]
    same = abs(raw[:, 0, :] - raw[:, -1, :])
    i = [gesture.FIELDS.index(k) for k in ("exact", "clear", "safeLoose", "ourCarry", "ended")]
    stable = (drift <= 1e-4) & (same[:, 0:2].max(1) < 0.08) & (same[:, i].max(1) == 0)
    if not np.isfinite(raw).all():
        raise ValueError("Invalid labels")
    meta = dict(
        attempted=len(seen),
        discarded=len(seen) - int(stable.sum()),
        initial=int((drift > 1e-4).sum()),
        control=int((same[:, :2].max(1) >= 0.08).sum()),
        changed=int((same[:, i].max(1) > 0).sum()),
        reset_median=np.median(miss[stable], axis=(0, 1)).tolist(),
    )
    ids = ids[stable]
    vals = raw[stable, :-1].copy()
    vals[:, 0] = 0.5 * (vals[:, 0] + raw[stable, -1])
    slot = 5 * q["seat"][ids]
    lead = physical.gather_lead(q["rig"][ids, slot][:, [4, 6]], q["rig"][ids, 5 - slot][:, [4, 6]], slot)
    who = q["who"][ids]
    return q, ids, vals, q["route"][ids, 0], who, (lead > 0.65) & (who == 2), meta


@torch.no_grad()
def inputs(o, prior, order, belief, enemy, phase, forward, device):
    """The current player supplies this entire argument list without a tape."""
    n = len(o)
    flip = student.flip(o[:, 10])
    choices = gesture.choices(prior, o[:, 10], order[:, 5:8])
    # Angles after the first decision drive the forecaster. No request beyond
    # the decision horizon, actual or recorded, is used to project the puck.
    steps = (choices[:, :, 0] - order[:, None, 5:8]) * flip[:, None]
    a = physical.features(o, prior, order, belief, steps)
    first = np.repeat(order[:, None], len(gesture.ACTIONS), axis=1)
    first[:, :, 5:8] = choices[:, :, 0]

    def t(z):
        return torch.as_tensor(z, dtype=torch.float32, device=device)

    net, (xm, xs, um, us, ym, ys), _ = forward
    z = motion.sensors(o, prior, phase)
    ask = motion.command(o[:, None], prior[:, None], first)
    shared = t((z - xm) / xs).clamp(-7, 7)
    u = t((ask - um) / us).clamp(-7, 7)
    h = shared[:, None].expand(-1, u.shape[1], -1)
    path = net(h.flatten(0, 1), u.flatten(0, 1)).view(n, u.shape[1], 3, 6)
    path = path * t(ys) + t(ym) + t(motion.reference(o, phase))[:, None]
    rival = t(enemy * flip[:, [0, 1, 0, 1]])
    height = t(o[:, 18] - o[:, 26])[:, None, None].expand(-1, u.shape[1], 1)
    p = t(a)
    g = reach.geometry(path, p, rival, height)
    offset = t((choices[:, :, 1] - choices[:, :, 0]) * flip[:, None])
    core = torch.cat(
        [p[:, 0, :65], rival, t(o[:, [2, 6, 7, 8, 36, 39]]), t(o[:, 37:39] * flip[:, :2])], -1
    )
    same = torch.zeros_like(offset[:, :, :1])
    same[:, 0] = 1
    delta = g - g[:, :1]
    moves = torch.cat([p[:, :, 65:], offset, same, g, delta], -1)
    if not torch.isfinite(core).all() or not torch.isfinite(moves).all():
        raise ValueError("Nonfinite motion")
    return core, moves


def truth(vals, late):
    d = {k: vals[..., i] for i, k in enumerate(gesture.FIELDS)}
    # A short try can diagnose the initial recovery and exit direction.
    # Full match scoring still requires the regular uninterrupted hold.
    own = 1.45 * d["ourTime"] + 0.67 * d["gainOur"] + 0.36 * d["movingTime"] + 0.33 * d["best"]
    opp = 1.39 * d["opponentTime"] + 0.61 * d["gainRival"]
    turn = 0.44 * d["first"] + 0.59 * d["ourCarry"] + 0.13 * d["follow"]
    relief = (0.30 + 1.35 * late[:, None]) * d["safeLoose"] + 0.13 * d["safe"]
    danger = 0.58 * d["bad"] + 0.46 * d["threat"] + 0.16 * d["battle"]
    value = (
        own
        - opp
        + turn
        + relief
        - danger
        + 0.11 * d["progress"].clip(-2, 2)
        - 0.20 * d["continuous"]
        + 5 * d["ended"]
    )
    margin = d["ourTime"] - d["opponentTime"]
    acute = np.stack(
        [
            d[k]
            for k in (
                "first",
                "safeLoose",
                "ourCarry",
                "ownHit",
                "follow",
                "threat",
                "gainOur",
                "gainRival",
            )
        ],
        -1,
    )
    timeline = vals[..., -len(gesture.OBSERVED) * len(gesture.WINDOWS) :]
    timeline = timeline.reshape(*margin.shape, len(gesture.WINDOWS), -1)
    return value.astype("f"), margin, acute, timeline


class Edge(nn.Module):
    """Shared contextual action effect, plus an independent time-course target."""

    def __init__(self, n, m, width=112):
        super().__init__()
        self.cfg = dict(n=n, m=m, width=width)
        self.view = nn.Sequential(nn.Linear(n, width), nn.SiLU(), nn.Linear(width, width * 2))
        self.action = nn.Linear(m, width)
        self.trunk = nn.Sequential(nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.main = nn.Linear(width, 2)
        self.outcome = nn.Linear(width, 8)
        self.time = nn.Linear(width, len(gesture.OBSERVED) * len(gesture.WINDOWS))

    def forward(self, x, u, aux=True):
        bias, scale = self.view(x).chunk(2, -1)
        h = self.action(u) * (1 + 0.4 * scale[:, None].tanh()) + bias[:, None]
        z = self.trunk(h)
        y = self.main(z)
        if not aux:
            return y
        return y, self.outcome(z), self.time(z).unflatten(-1, (len(gesture.WINDOWS), -1))


def centered(z):
    return z - z.mean(1, keepdim=True)


def losses(model, x, u, goals, occupancy, series):
    value, outcome, path = model(x, u)
    effect = centered(value)
    target = centered(goals)
    direct = F.smooth_l1_loss(effect, target, beta=0.7, reduction="none").mean(1)
    first = F.binary_cross_entropy_with_logits(outcome, occupancy, reduction="none").mean((1, 2))
    events = F.binary_cross_entropy_with_logits(path[..., :8], series[..., :8], reduction="none").mean(
        (1, 2, 3)
    )
    distance = F.smooth_l1_loss(path[..., 8:], series[..., 8:], reduction="none", beta=0.4).mean(
        (1, 2, 3)
    )
    # Pairs at the same decision remove variation in how easy the play is.
    order = F.cross_entropy(value[:, :, 0] * 1.3, (goals[:, :, 0] * 1.3).softmax(1), reduction="none")
    return (
        direct[:, 0] + 2.6 * direct[:, 1] + 0.16 * order + 0.53 * first + 0.52 * events + 0.32 * distance
    ).mean()


def train(x, u, truths, g, fit, args):
    target, margin, acute, track = truths
    series = track.clone()
    dims = torch.tensor([1.5, 1.5, 1.0, 2.0, 8.0, 9.0], device=x.device)
    series[..., 8:] = (series[..., 8:] / dims).clamp(-3, 3)
    goals = torch.stack([target, margin], -1)
    nets = []
    for seed in range(args.count):
        torch.manual_seed(args.seed + seed)
        mask = fit & ((g + seed) % 9 != 0)
        idx = torch.where(mask)[0]
        if len(idx) < 32:
            raise ValueError("Not enough practice")
        model = Edge(x.shape[1], u.shape[2]).to(x.device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.04)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0025, total_steps=args.steps, pct_start=0.09)
        for _ in range(args.steps):
            j = idx[torch.randint(len(idx), (192,), device=x.device)]
            view = x[j]
            moves = u[j]
            loss = losses(
                model, view + 0.025 * torch.randn_like(view), moves, goals[j], acute[j], series[j]
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.2)
            opt.step()
            sch.step()
        if not torch.isfinite(loss):
            raise FloatingPointError("Unstable contact model")
        nets.append(model.eval())
    return nets


def rank(nets, x, u):
    estimates = torch.stack([net(x, u, False) for net in nets])
    change = estimates - estimates[:, :, :1]
    mean = change.mean(0)
    err = change.std(0, unbiased=False)
    # A large departure needs evidence of a gain over the current neural request.
    return mean[..., 0] - 0.60 * err[..., 0] + 0.67 * (mean[..., 1] - 0.35 * err[..., 1])


def normalize(x, fit):
    a = x[fit].reshape(-1, x.shape[-1]).double()
    mu = a.mean(0).float()
    sigma = a.std(0).float().clamp_min(0.02)
    return ((x - mu) / sigma).clamp(-6, 6), mu, sigma


def check(scores, mask, vals, y, control, threshold):
    top = scores.argmax(1)
    ids = np.flatnonzero(mask)
    if not len(ids):
        return dict(n=0, enable=False)
    pick = np.where(scores.max(1) > threshold, top, 0)[ids]
    d = y[ids, pick] - y[ids, 0]
    gap = control[ids, pick] - control[ids, 0]
    keys = "ourTime opponentTime gainOur gainRival first safeLoose ourCarry threat continuous ownHit speedOwn".split()
    counts = {}
    for k in keys:
        v = vals[:, :, gesture.FIELDS.index(k)]
        counts[k] = [float(v[ids, 0].sum()), float(v[ids, pick].sum())]
    return dict(
        n=len(ids),
        changed=int((pick > 0).sum()),
        choices=np.bincount(pick, minlength=len(gesture.ACTIONS)).tolist(),
        value=float(d.mean()),
        margin=float(gap.mean()),
        win=int((d > 0.05).sum()),
        loss=int((d < -0.05).sum()),
        counts=counts,
        enable=bool(d.mean() > 0 and gap.mean() > 0),
    )


def cache(args):
    q, ids, vals, game, who, late, meta = gather(args.source, args.root, args.preview)
    print(meta, flush=True)
    device = args.device
    with np.load(args.reader, allow_pickle=False) as f:
        eye = observer.read(f, json.loads(f["eyeinfo"].tobytes()))
    belief, enemy = reach.views(args.samples, eye, q, ids, device)
    forward = reach.load_motion(args.motion, device)
    xs, us = [], []
    for start in range(0, len(ids), 256):
        r = slice(start, start + 256)
        take = ids[r]
        o = q["raw"][take]
        initial = q["keys"][take, 0, q["seat"][take]]
        x, u = inputs(o, q["prior"][take], initial, belief[r], enemy[r], 0, forward, device)
        xs.append(x.cpu().numpy())
        us.append(u.cpu().numpy())
    meta.update(
        reader=run.digest(args.reader),
        motion=run.digest(args.motion),
        source=run.digest(args.source),
        partial=args.preview,
    )
    with args.cache.open("xb") as f:
        np.savez(
            f,
            x=np.concatenate(xs),
            u=np.concatenate(us),
            game=game,
            who=who,
            late=late,
            values=vals,
            metadata=np.frombuffer(json.dumps(meta, sort_keys=True).encode(), "u1"),
        )
    print("cached", len(game), dict(Counter(who.tolist())), flush=True)


def fit(args):
    def t(a):
        return torch.as_tensor(a, dtype=torch.float32, device=args.device)

    with np.load(args.cache, allow_pickle=False) as f:
        meta = json.loads(f["metadata"].tobytes())
        vals, g, who, late = f["values"], f["game"], f["who"], f["late"]
        if not np.isin(g, pool.GROUPS["learn"]).all() or meta["partial"] and not args.preview:
            raise ValueError("Need complete practice")
        train_rows = g % 7 != 0
        mask = torch.as_tensor(train_rows, device=args.device)
        x, mx, sx = normalize(t(f["x"]), mask)
        u, mu, su = normalize(t(f["u"]), mask)
    labels = truth(vals, late)
    nets = train(x, u, list(map(t, labels)), torch.as_tensor(g, device=args.device), mask, args)
    with torch.no_grad():
        scores = torch.cat(
            [rank(nets, x[i : i + 384], u[i : i + 384]).cpu() for i in range(0, len(g), 384)]
        ).numpy()
    checks = {}
    for name, grp in [
        ("carry", who == 1),
        ("contest", who == 2),
        ("behind", late),
        ("square", (who == 2) & ~late),
    ]:
        r = check(scores, ~train_rows & grp, vals, *labels[:2], args.threshold)
        checks[name] = r
        print(
            name,
            {
                k: (round(v, 5) if type(v) is float else v)
                for k, v in r.items()
                if k not in {"choices", "counts"}
            },
            flush=True,
        )
    if args.preview:
        return
    spec = dict(
        lesson=meta,
        seed=args.seed,
        steps=args.steps,
        count=args.count,
        architecture=nets[0].cfg,
        threshold=args.threshold,
        fit=int(train_rows.sum()),
        carry=checks["carry"]["enable"],
        contest=checks["contest"]["enable"],
    )
    with args.report.open("x") as f:
        json.dump(dict(spec=spec, checks=checks), f, indent=2, allow_nan=False)
    if not (spec["carry"] or spec["contest"]):
        print("Neither role improved")
        return
    state = {"edge." + k: v.cpu().numpy() for k, v in dict(mx=mx, sx=sx, mu=mu, su=su).items()}
    for i, m in enumerate(nets):
        state.update(mind.arrays(m, f"edge.{i}."))
    with args.dest.open("xb") as f:
        np.savez_compressed(
            f, **state, edgecfg=np.frombuffer(json.dumps(spec, sort_keys=True).encode(), "u1")
        )


def read(f, spec):
    forward = motion.read(f, spec["forward"])
    nets = []
    for j in range(spec["count"]):
        net = Edge(**spec["architecture"])
        net.load_state_dict({k: torch.from_numpy(f[f"edge.{j}." + k]) for k in net.state_dict()})
        nets.append(net.eval())
    mx, sx, mu, su = [torch.from_numpy(f["edge." + k]) for k in ("mx", "sx", "mu", "su")]

    @torch.inference_mode()
    def select(o, prior, order, belief, rival, phase):
        x, u = inputs(o, prior, order, belief, rival, phase, forward, "cpu")
        scores = rank(nets, ((x - mx) / sx).clamp(-6, 6), ((u - mu) / su).clamp(-6, 6))[0]
        value, index = scores.max(0)
        return (int(index) if value > spec["threshold"] else 0), float(value)

    return select, spec


class Grip:
    """Short adjustment on a genuine contest. Re-read on the second decision."""

    def __init__(self, model):
        self.choose, self.spec = model
        self.reset()

    def reset(self):
        self.remaining = None
        self.action = self.role = self.pause = 0
        self.score = 0.0
        self.output = [0.0] * 4

    def act(self, o, prior, order, belief, tracker):
        self.output = [0.0] * 4
        self.pause = max(0, self.pause - 1)
        if tracker is None or tracker.blade is None:
            raise ValueError("Need a current blade estimate")
        # Ownership is inferred, never read from the referee.
        close = o[0, 82] < 5 and o[0, 17] < 3.4 and o[0, 18] < 0.38 and o[0, 9] < 0.5
        if self.remaining is not None:
            aim = self.remaining
            self.remaining = None
            # Do not drive through a turnover, even on a short gesture.
            if not close or belief[0, self.role] < 0.30 or belief[0, 3 - self.role] > 0.4:
                return order
            step = 2
        else:
            if not close or self.pause or tracker.n < 2:
                return order
            role = int(belief[0, :3].argmax())
            if role == 0 or belief[0, role] < 0.54:
                return order
            if role == 1:
                possible = self.spec["carry"] and np.linalg.norm(tracker.blade[0, :2]) < 1.5
            else:
                possible = self.spec["contest"] and o[0, 29] < 1.25
            if not possible:
                return order
            self.role = role
            self.action, self.score = self.choose(
                o, prior[:, 5:8], order, belief, tracker.blade, (tracker.n - 1) % 3
            )
            self.pause = 2
            if not 0 <= self.action < len(gesture.ACTIONS):
                raise ValueError("Unexpected contact action")
            if not self.action:
                self.output = [0.0, self.score, 0.0, 0.0]
                return order
            path = gesture.choices(prior[:, 5:8], o[:, 10], order[:, 5:8])[0, self.action]
            aim, self.remaining = path
            # No second swing for the remainder of the practice horizon.
            self.pause = gesture.native.HORIZON
            step = 1
        old = prior[0, 5:8]
        aim = np.clip(np.clip(aim, old - student.LIMIT, old + student.LIMIT), student.LO, student.HI)
        changed = bool(np.max(abs(aim - order[0, 5:8])) > 1e-5)
        self.output = [self.action * (1 if self.role == 1 else -1), self.score, step, float(changed)]
        if changed:
            order = order.copy()
            order[0, 5:8] = aim
        return order


def equip(args):
    import io
    from . import actor

    with np.load(args.parent, allow_pickle=False) as f:
        data = dict(f)
    cfg = json.loads(data["settings"].tobytes())
    if not cfg.get("observer", {}).get("sticks") or any(
        k in cfg for k in ("edge", "transfer", "rescue")
    ):
        raise ValueError("Need the unaltered observer wrist")
    with np.load(args.value, allow_pickle=False) as f:
        spec = json.loads(f["edgecfg"].tobytes())
        lesson = spec["lesson"]
        if (
            lesson["partial"]
            or lesson["reader"] != cfg.get("assembled", {}).get("observer")
            or lesson["motion"] != run.digest(args.motion)
        ):
            raise ValueError("Wrong practice or parent")
        if args.only != "both":
            if not spec[args.only]:
                raise ValueError("Role did not pass the diagnostic")
            spec["contest" if args.only == "carry" else "carry"] = False
        data.update({k: f[k] for k in f if k.startswith("edge.")})
    with np.load(args.motion, allow_pickle=False) as f:
        spec["forward"] = json.loads(f["motioncfg"].tobytes())
        data.update({k: f[k] for k in f if k.startswith("motion.")})
    cfg["edge"] = spec
    data["settings"] = np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1")
    buf = io.BytesIO()
    np.savez_compressed(buf, **data)
    buf.seek(0)
    actor.load(buf)
    with args.dest.open("xb") as f:
        f.write(buf.getvalue())
    print(run.digest(args.dest))


def parser():
    args = argparse.ArgumentParser(description=__doc__)
    modes = args.add_subparsers(required=True)

    def command(name, fn, paths):
        p = modes.add_parser(name)
        for k in paths.split():
            p.add_argument(k, type=Path)
        p.set_defaults(fn=fn)
        if name in ("cache", "fit"):
            p.add_argument("--preview", action="store_true")
            p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        return p

    command("cache", cache, "samples source root reader motion cache")
    b = command("fit", fit, "cache dest report")
    b.add_argument("--steps", type=int, default=480)
    b.add_argument("--count", type=int, default=7)
    b.add_argument("--seed", type=int, default=109433)
    b.add_argument("--threshold", type=float, default=0.21)
    c = command("equip", equip, "parent value motion dest")
    c.add_argument("--only", choices=["both", "carry", "contest"], default="both")
    return args


if __name__ == "__main__":
    a = parser().parse_args()
    torch.set_num_threads(1)
    a.fn(a)
