"""Predict the change of puck travel caused by the player's own wrist action."""

import argparse
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from phl_brains.ctu import geometry as g
from research.mentor import student
from . import deflect, mind, motion, pool, rating, reach, run

K = deflect.N
VERSION = "deflection-1"
DELAY = (10, 20)
# State, wrist trajectory, measured possession and location changes.
EVENTS = "own theirs speedOwn lateOwn lateTheirs exact clear bad battle safe separation follow".split()
SCALE = np.array([0.10, 0.25], "f")


def gather(source, path, preview=False, *, open_carry=False, exercise=None):
    fields, count, options = deflect.FIELDS, 7417, deflect.ACTIONS
    if exercise is not None:
        if open_carry:
            raise ValueError("Conflicting exercise")
        fields, count, options = exercise
    if open_carry:
        from . import glide

        fields, count = glide.FIELDS, 3672
    with np.load(source, allow_pickle=False) as f:
        q = {k: f[k] for k in ("seat", "tick", "route", "keys", "who", "raw", "prior", "disk")}
    games = q["route"][:, 0]
    if not np.isin(games, pool.GROUPS["learn"]).all():
        raise ValueError("Training games only")
    used = set()
    bins = []
    for file in sorted(path.glob("part-*/b-*.npz")):
        with np.load(file, allow_pickle=False) as f:
            ids = f["ids"]
            indices = np.r_[ids, f["lost"]]
            if (
                len(indices) != len(np.unique(indices))
                or used.intersection(indices)
                or (indices < 0).any()
                or (indices >= len(games)).any()
            ):
                raise ValueError("Invalid or repeated trial")
            used.update(indices)
            if (
                f["fields"].tolist() != fields
                or not np.array_equal(f["options"], options)
                or any(not np.array_equal(f[k], q[k][ids]) for k in ("tick", "route"))
            ):
                raise ValueError("Trial inputs changed")
            # Fitting previews never include the reserved games.
            mask = games[ids] % 7 != 0 if preview else np.ones(len(ids), bool)
            if mask.any():
                bins.append((ids[mask], f["scores"][mask], f["drift"][mask]))
    if not bins or not preview and (len(used) != len(games) or len(games) != count):
        raise ValueError("Expected complete contact trials")
    ids, raw, drift = [np.concatenate(s) for s in zip(*bins, strict=True)]
    order = np.argsort(ids)
    ids, raw, drift = ids[order], raw[order], drift[order]
    if raw.shape[-1] != len(fields) or not np.isfinite(raw).all():
        raise ValueError("Invalid play measurements")
    core = raw[..., : len(deflect.FIELDS)]
    ok = deflect.stable(core, drift, count=len(options))
    points = deflect.points(core)
    noise = np.linalg.norm(points[:, 0, :, :3] - points[:, -1, :, :3], axis=-1)
    report = dict(
        attempts=len(used),
        seen=len(ids),
        kept=int(ok.sum()),
        drift=int((drift > 0.01).sum()),
        repeat_m=noise.mean(0).tolist(),
        bad_clock=int((raw[..., deflect.FIELDS.index("last")] < 20).any(1).sum()),
        source=run.digest(source),
        preview=preview,
    )
    ids = ids[ok]
    sample = {k: v[ids] for k, v in q.items()}
    sample["indices"] = ids
    o = sample["raw"]
    # Verify the mapping for both orientations instead of trusting a seat label.
    s, c = o[:, 13], o[:, 14]
    a, b = o[:, 15], o[:, 16]
    world = (o[:, 11:13] + np.stack([c * a - s * b, s * a + c * b], axis=-1)) * (
        1 - 2 * sample["seat"].astype("f")
    )[:, None]
    if not np.allclose(world, sample["disk"][:, [4, 6]], atol=0.0001, rtol=0):
        raise ValueError("Mismatched start")
    return sample, raw[ok], report


def local(o, seat, delta):
    """Rotate a world vector to the initial, common-hand frame."""
    if delta.ndim != 4 or delta.shape[0] != len(o) or delta.shape[-1] != 2:
        raise ValueError("Expected horizontal vectors")
    s, c = o[:, None, None, 13], o[:, None, None, 14]
    hand = o[:, None, None, 10]
    sign = (1 - 2 * seat.astype("f"))[:, None, None]
    x, z = delta[..., 0] * sign, delta[..., 1] * sign
    return np.stack([(c * x + s * z) * hand, c * z - s * x], -1)


def truth(o, seat, y, ref=0, *, count=K):
    if y.shape[1] != count + 1:
        raise ValueError("Missing repeat or wrong number of interventions")
    if ref not in (0, -1):
        raise ValueError("Need an ordinary run")
    z = deflect.points(y)[:, :, [2, 3]]

    def change(v):
        return v[:, :count] - v[:, ref][:, None]

    puck = local(o, seat, change(z[..., [0, 2]]))
    velocity = local(o, seat, change(z[..., [3, 5]]))
    blade = local(o, seat, change(z[..., [6, 8]]))
    events = change(y[..., [deflect.FIELDS.index(k) for k in EVENTS]])
    return np.concatenate(
        [
            a.reshape(len(o), count, -1)
            for a in (puck / SCALE[:, None], velocity / 3, blade / 0.24, events)
        ],
        -1,
    ).astype("f")


def normalized(x):
    return x / g.length(x)[..., None].clip(1e-4)


def behind(o):
    rival, _, _ = mind.relative(o)
    line = normalized(o[:, 33:35] - rival)
    return (line * rival).sum(1) > 0.65


@torch.inference_mode()
def encode(o, old, order, response, *, poses=False, phase=None, plans=None):
    """No team identifier, second view, true ownership or future command."""
    n = len(o)
    net, (xm, xs, um, us, ym, ys), _ = response
    side = student.flip(o[:, 10])
    plane = side[:, :2]
    # Original resets always start on the first interval. Continued
    # approaches start on the same phase as the skater's current decision.
    clock = np.zeros(n, "i") if phase is None else np.asarray(phase)
    if clock.shape != (n,) or not np.isin(clock, [0, 1, 2]).all():
        raise ValueError("Invalid wrist phase")
    state = motion.sensors(o, old, clock)
    aims = deflect.menu(old, o[:, 10], order[:, 5:8]) if plans is None else plans
    if (
        aims.ndim != 4
        or aims.shape[0] != n
        or aims.shape[3] != 3
        or not np.array_equal(aims[:, 0, 0], order[:, 5:8])
    ):
        raise ValueError("First action must be the original proposal")
    count = aims.shape[1]
    ask = np.broadcast_to(order[:, None], (n, count, 8)).copy()
    ask[..., 5:8] = aims[:, :, 0]
    action = motion.command(o[:, None], old[:, None], ask)
    z = torch.from_numpy((state - xm) / xs).clamp(-7, 7)
    u = torch.from_numpy((action - um) / us).clamp(-7, 7)
    forecast = net(z.repeat_interleave(count, 0), u.flatten(0, 1)).reshape(n, count, 3, 6).numpy()
    forecast = forecast * ys + ym + motion.reference(o, clock)[:, None]

    def flat(x):
        return x.reshape(n, count, -1)

    blade = forecast[..., :3]
    miss = blade - forecast[..., 3:]
    counter = miss[:, :1]
    gap = np.linalg.norm(miss, axis=-1)
    wrist = (aims - old[:, None, None]) * side[:, None, None] / student.LIMIT
    plan = motion.wrist_map(aims * side[:, None, None])
    swing = blade[:, :, 2, :2] - blade[:, :, 0, :2]
    relative = swing - (forecast[:, :, 2, 3:5] - forecast[:, :, 0, 3:5])
    across = (relative * normalized(miss[..., 0, :2])).sum(-1, keepdims=True)
    normal = (np.arange(count) == 0).astype("f")
    base = np.broadcast_to(normal[None, :, None], (n, count, 1))
    rivals, tip, vel = mind.relative(o)
    home = normalized(o[:, 33:35] - rivals)
    p = o[:, 15:17]
    ours = o[:, 24:26]
    context = np.column_stack(
        [
            state,
            action[:, 0],
            home * plane,
            (rivals * home).sum(1),
            (vel * home).sum(1),
            (p - ours) * plane,
            (tip - p) * plane,
            (o[:, 19:21] - o[:, 27:29]) * plane,
            behind(o),
            gap[:, 0],
            counter.reshape(n, -1),
        ]
    )
    keys = np.concatenate(
        [
            base,
            flat(wrist),
            flat(plan - plan[:, :1]),
            flat(miss),
            flat(miss - counter),
            gap,
            gap - gap[:, :1],
            relative,
            across,
            np.exp(-3 * gap),
        ],
        -1,
    )
    if not np.isfinite(context).all() or not np.isfinite(keys).all():
        raise ValueError("Invalid sensors")
    result = context.astype("f"), keys.astype("f"), aims
    return (*result, forecast) if poses else result


def fit(x, k, y, games, train, a):
    """Give each fit an independent draw of entire source games."""

    def t(z):
        return torch.as_tensor(z, device=a.device)

    x, k, y, games, train = map(t, (x, k, y, games, train))
    idx = torch.where(train)[0]
    if len(idx) < 50 or len(torch.unique(games[idx])) < 5:
        raise ValueError("Too few plays")
    xm, xs = rating.scale(x[idx])
    km, ks = rating.scale(k[idx].flatten(0, 1))
    x, k = rating.apply(x, xm, xs), rating.apply(k, km, ks)
    weights = dict(zip(("xm", "xs", "km", "ks"), (xm, xs, km, ks), strict=True))
    cfg = dict(inputs=x.shape[1], options=k.shape[-1], outputs=y.shape[-1], width=112)
    nets = []
    for j in range(a.count):
        torch.manual_seed(a.seed + 311 * j)
        net = rating.Rating(**cfg).to(a.device)
        opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.04)
        schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0028, total_steps=a.steps, pct_start=0.08)
        blocks, group = torch.unique(games[idx], return_inverse=True)
        w = 0.3 + 0.7 * torch.empty(len(blocks), device=a.device).exponential_()[group]
        drawn = idx[torch.multinomial(w, a.steps * 80, replacement=True)].reshape(a.steps, 80)
        for ix in drawn:
            pred = net(x[ix], k[ix])[:, 1:]
            target = y[ix, 1:]
            diff = (pred[..., :4] - target[..., :4]).reshape(len(ix), -1, 2, 2)
            # Smooth Euclidean length approximates the metric on the ice.
            path = torch.sqrt(0.0036 + diff.square().sum(-1))
            velocity = F.smooth_l1_loss(pred[..., 4:8], target[..., 4:8], beta=0.25)
            blade = F.smooth_l1_loss(pred[..., 8:12], target[..., 8:12], beta=0.18)
            err = pred[..., 12:] - target[..., 12:]
            event = err.square().mean()
            # Recover the effect of choosing one alternative over another.
            between = (err - err.roll(1, 1)).square().mean()
            loss = path.mean() + 0.22 * velocity + 0.16 * blade + 1.3 * event + 0.35 * between
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            schedule.step()
        print("fit", j, round(loss.item(), 5), flush=True)
        net.eval()
        nets.append(net)
        for key, v in net.state_dict().items():
            weights[str(j) + "." + key] = v
    with torch.inference_mode():
        predictions = torch.cat(
            [
                rating.estimate(nets, x[ix], k[ix]).cpu()
                for ix in torch.arange(len(x), device=x.device).split(256)
            ],
            1,
        ).numpy()
    return cfg, {"travel." + key: v.cpu().numpy() for key, v in weights.items()}, predictions


def assess(y, pred, *, count=K):
    if not (y.shape == pred.shape and y.ndim == 3 and y.shape[1] == count and np.isfinite(pred).all()):
        raise ValueError("Invalid predictions")

    def unscale(v):
        return v[:, 1:, :4].reshape(len(v), count - 1, 2, 2) * SCALE[:, None]

    true, forecast = unscale(y), unscale(pred)
    speed_error = (pred[:, 1:, 4:8] - y[:, 1:, 4:8]).reshape(len(y), count - 1, 2, 2) * 3
    result = []
    for j, t in enumerate(DELAY):
        a, b = true[:, :, j], forecast[:, :, j]
        size = g.length(a)
        error = g.length(a - b)
        large = size > 0.10
        dot = (a * b).sum(-1)
        speed = g.length(speed_error[:, :, j])
        keep = g.length(b) > 1e-6

        def summary(at):
            if not at.any():
                return None
            return dict(
                n=int(at.sum()),
                zero=float(size[at].mean()),
                model=float(error[at].mean()),
                speed_error=float(speed[at].mean()),
                toward=float(((dot[at] > 0) & keep[at]).mean()),
            )

        row = dict(tick=t, all=summary(np.ones_like(large)), large=summary(large), small=summary(~large))
        result.append(row)
    return result


def passed(check):
    return (
        len(check) == 2
        and [r["tick"] for r in check] == list(DELAY)
        and all(
            row[subset] and row[subset]["model"] < row[subset]["zero"]
            for row in check
            for subset in ("all", "large")
        )
    )


def space(o):
    """Directions in which to move the puck away from the goal or the checking blade."""
    _, tip, speed = mind.relative(o)
    puck = o[:, 15:17]
    side = student.flip(o[:, 10])[:, :2]
    away_net = normalized((puck - o[:, 33:35]) * side)
    away_tip = normalized((puck - tip + 0.10 * (o[:, 19:21] - speed)) * side)
    return np.stack([away_net, away_tip], axis=1)


def rank(pred, behind, min_gain, penalty, directions=None, valid=None):
    # No knowledge of which branch will touch the puck or who owns it.
    if pred.ndim != 4 or pred.shape[2:] != (K, 12 + len(EVENTS)) or len(behind) != pred.shape[1]:
        raise ValueError("Invalid placement model")
    z = {name: pred[..., 12 + i] for i, name in enumerate(EVENTS)}
    risk = behind[None, :, None].astype("f")
    score = (
        z["own"]
        - z["theirs"]
        + 0.29 * z["speedOwn"]
        + 0.27 * (z["lateOwn"] - z["lateTheirs"])
        + 0.16 * z["exact"]
        + (0.09 + 0.71 * risk) * z["clear"]
        + (0.06 + 0.23 * risk) * z["safe"]
        - 0.72 * z["bad"]
        + 0.10 * z["separation"]
        - 0.12 * z["battle"]
        + 0.04 * z["follow"]
    )
    if directions is not None:
        if directions.shape != (len(behind), 2, 2) or not np.isfinite(directions).all():
            raise ValueError("Invalid axes")
        # Changes at +0.20 s, in metres, versus doing nothing extra.
        # Prefer to move away from goal when caught behind. Else separate
        # the blades, but never substitute distance alone for possession.
        turn = pred[..., 2:4] * SCALE[1]
        net = (turn * directions[None, :, None, 0]).sum(-1)
        shield = (turn * directions[None, :, None, 1]).sum(-1)
        score += 0.18 * risk * np.clip(net, -0.5, 0.5) + 0.12 * (1 - risk) * np.clip(shield, -0.4, 0.4)
    merit = score.mean(0) - penalty * score.std(0)
    if valid is not None:
        if valid.shape != merit.shape or valid.dtype != np.bool_ or not valid[:, 0].all():
            raise ValueError("Expected a feasible default")
        merit = np.where(valid, merit, -np.inf)
    choice = np.argmax(merit, 1)
    values = merit[np.arange(len(choice)), choice]
    return np.where(values > min_gain, choice, 0), values


def results(scores, indices):
    def count(z):
        take = {k: z[:, i] for i, k in enumerate(deflect.FIELDS[:18])}
        ticks = take["last"]
        out = {
            name: float((ticks * take[name]).sum() * 0.01)
            for name in ("own", "theirs", "speedOwn", "battle")
        }
        # Native reports incoming danger over only the last ten physics samples.
        out["bad"] = float((np.minimum(ticks, 10) * take["bad"]).sum() * 0.01)
        for key in ("clear", "exact", "ownHit"):
            out[key] = int(take[key].sum())
        out.update(
            margin=out["own"] - out["theirs"],
            gf=int((take["ended"] > 0).sum()),
            ga=int((take["ended"] < 0).sum()),
        )
        return out

    chosen = scores[np.arange(len(indices)), indices]
    return dict(
        n=len(indices),
        changed=int((indices > 0).sum()),
        before=count(scores[:, 0]),
        after=count(chosen),
        repeat=count(scores[:, -1]),
    )


def supports(card):
    after = card["after"]
    return card["changed"] >= 10 and all(
        after["margin"] > base["margin"] and after["ga"] <= base["ga"] and after["bad"] <= base["bad"]
        for base in (card["before"], card["repeat"])
    )


def train(a):
    q, y, report = gather(a.source, a.folder, a.preview)
    print("repeat", report, flush=True)
    response = reach.load_motion(a.motion, "cpu")
    rows = np.arange(len(y))
    ask = q["keys"][rows, 0, q["seat"].astype(int)]
    crossed = getattr(a, "history", None) is not None
    valid = None
    metadata = {}
    if crossed:
        from . import crossing

        x, u, directions, valid, previous, uncertain, metadata = crossing.inputs(a, q, ask, response)
    else:
        packs = []
        for start in range(0, len(rows), 192):
            ix = rows[start : start + 192]
            packs.append(encode(q["raw"][ix], q["prior"][ix], ask[ix], response)[:2])
        x, u = [np.concatenate(s) for s in zip(*packs, strict=True)]
        directions = space(q["raw"])
    games = q["route"][:, 0]
    training = games % 7 != 0
    if not a.preview and set(games[~training]) != {7, 14, 21, 28, 35}:
        raise ValueError("Need all five reserved practice games")
    y0 = truth(q["raw"], q["seat"], y)
    r = truth(q["raw"], q["seat"], y, -1)
    config, params, ensemble = fit(x, u, (y0 + r) / 2, games, training, a)
    pred = ensemble.mean(0)
    behind_now = behind(q["raw"])
    choice, _ = rank(ensemble, behind_now, a.minimum, a.penalty, directions, valid)
    if crossed:
        from . import available

        snaps = available.snap(q, previous, choice, y)
    check = {}
    for label, mask in (("training", training), ("check", ~training)):
        if not mask.any():
            continue
        targets = assess(y0[mask], pred[mask])
        other = assess(r[mask], pred[mask])
        print(label, "positions", int(mask.sum()), "features", x.shape[1], u.shape[-1], flush=True)
        for m in targets:
            print(
                label,
                m["tick"],
                *(
                    round(m[k][v], 4) if m[k] else None
                    for k in ("all", "large", "small")
                    for v in ("zero", "model")
                ),
                flush=True,
            )
        cases = {}
        # Actual prior possession splits the evaluation after all decisions.
        for role, flag in (
            ("carrier", q["who"] == 1),
            ("defender", q["who"] == 2),
            ("trailing", (q["who"] == 2) & behind_now),
        ):
            keep = mask & flag
            row = results(y[keep], choice[keep])
            row["passed"] = supports(row)
            if crossed:
                row["passed"] = crossing.supports(row, snaps[keep])
            cases[role] = row
            print(
                role,
                row["n"],
                row["changed"],
                *(
                    round(row["after"][k] - row["before"][k], 4)
                    for k in ("margin", "speedOwn", "exact", "clear", "bad", "gf", "ga")
                ),
                row["passed"],
                flush=True,
            )
        if crossed:
            selected = mask & uncertain
            cases["uncertain"] = results(y[selected], choice[selected])
            print("uncertain", cases["uncertain"]["n"], cases["uncertain"]["changed"])
        group = {}
        for game in np.unique(games[mask]):
            keep = mask & (games == game)
            group[int(game)] = assess(y0[keep], pred[keep])
        check[label] = dict(
            primary=targets,
            repeat=other,
            results=cases,
            games=group,
            passed=passed(targets) and passed(other),
        )
    roles = (
        []
        if a.preview
        else [role for role in ("carrier", "defender") if check["check"]["results"][role]["passed"]]
    )
    if crossed and len(roles) != 2:
        roles = []
    accepted = not a.preview and check["check"]["passed"]
    cfg = dict(
        version=crossing.VERSION if crossed else VERSION,
        **metadata,
        actions=deflect.ACTIONS.tolist(),
        config=config,
        count=a.count,
        seed=a.seed,
        steps=a.steps,
        forecast=accepted,
        roles=roles if accepted else [],
        motion=run.digest(a.motion),
        minimum=a.minimum,
        penalty=a.penalty,
        practice=report,
    )
    with a.report.open("x") as f:
        json.dump(dict(settings=cfg, checks=check), f, allow_nan=False, indent=2)
    if accepted:
        with a.out.open("xb") as f:
            np.savez_compressed(
                f, **params, travelcfg=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1")
            )
    print("forecast", accepted, "roles", cfg["roles"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "folder", "motion", "report", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--steps", type=int, default=1300)
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--seed", type=int, default=711047)
    p.add_argument("--minimum", type=float, default=0.083)
    p.add_argument("--penalty", type=float, default=0.62)
    p.add_argument("--device", default="cpu")
    p.add_argument("--preview", action="store_true")
    p.add_argument("--history", type=Path)
    p.add_argument("--other", type=Path)
    args = p.parse_args()
    if bool(args.history) != bool(args.other):
        p.error("Supply both previous observations and opposing blade model")
    torch.set_num_threads(1)
    train(args)
