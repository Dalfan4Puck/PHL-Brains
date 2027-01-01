"""One carrier, two types of loss. Learn both on the same nine CTU continuations."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import rating, shoulderfit as base, recost

VERSION = "spill-or-strip-1"
DIMS = dict(inputs=base.shoulder.INPUTS, options=base.N + 7, outputs=12)
SEED = 342863
COUNT, STEPS = 8, 455
PENALTY, COST = 0.60, 0.04
STAKES = 0.78
DISPOSITIONS = ("wrong", "intact", "loose", "taken")


def targets(y, changes):
    """Model all four outcomes, including poor reads. Credit needs control or a good continuation."""
    if (
        y.ndim != 3
        or y.shape[1:] != (base.N + 1, len(base.ice.FIELDS))
        or changes.shape != (*y.shape[:2], 2)
    ):
        raise ValueError("Expected all responses")
    v = {name: y[..., i] for i, name in enumerate(base.ice.FIELDS)}
    was = v["owner"] == 1
    given = v["opponentTook"] > 0
    lost = v["firstLoss"] > 0
    if (
        not np.isfinite(y).all()
        or (given & ~lost).any()
        or (lost & ~was).any()
        or np.ptp(v["owner"], axis=1).any()
    ):
        raise ValueError("Invalid disposition")
    label = np.where(~was, 0, np.where(given, 3, np.where(lost, 2, 1)))
    prob = np.eye(4, dtype="f")[label]
    t = 0.01 * v["clock"]
    hold = 0.01 * v["current"]
    a, b = t * v["own"], t * v["them"]
    margin = a - b
    motion = 0.01 * v["movingFree"]
    end = v["lastOwn"] - v["lastThem"]
    cost = 0.37 * v["swings"] + 0.08 * v["rollFlips"] + 0.001 * v["wristChange"] + 0.003 * v["push"]
    trouble = t * (0.2 * v["shotDanger"] + 0.28 * v["breakaway"] + 0.09 * (v["wall"] + v["crowded"]))
    utility = (
        0.98 * hold
        + 0.70 * margin
        + 0.48 * motion
        + 0.18 * a
        + 0.11 * end
        + 0.10 * t * v["exit"]
        + 0.038 * v["progress"].clip(-3, 3)
        - 0.002 * v["looseEarly"]
        - cost
        - trouble
        + 3.5 * v["goal"]
    )
    effects = np.stack([utility, hold, margin, motion, a, b, cost, trouble], -1)
    delta = effects - 0.5 * (effects[:, :1] + effects[:, -1:])
    used = changes[:, : base.N].any(-1, keepdims=True)
    avg = 0.5 * (prob[:, :1] + prob[:, -1:])
    return np.concatenate(
        [np.where(used, prob[:, : base.N], avg), np.where(used, delta[:, : base.N], 0.0)], -1
    ).astype("f")


class Outcome(rating.Rating):
    def forward(self, x, k):
        h = self.state(x)[:, None, :].expand(-1, k.shape[1], -1)
        a = self.key(k)
        s = self.rate(torch.cat([h, a, h * a], dim=-1))
        return torch.cat([s[..., :4], s[..., 4:] - s[:, :1, 4:]], -1)


def cost(pred, target):
    # Learn the probability of a change as well as the original probability.
    prob = pred[..., :4].softmax(-1)
    truth = target[..., :4]
    nll = -(F.log_softmax(pred[..., :4], dim=-1) * truth).sum(-1).mean()
    change = (prob - prob[:, :1]) - (truth - truth[:, :1])
    effect = F.smooth_l1_loss(pred[..., 4:], target[..., 4:], beta=0.28, reduction="none")
    return (
        0.43 * nll
        + 0.78 * change.square().sum(-1).mean()
        + effect[..., 0].mean()
        + 0.43 * effect[..., 1:].mean()
    )


def select(pred, distinguish=True):
    """Always anchor the choice to the ordinary play against the same opponent."""
    p = pred[..., :4].softmax(-1)
    value = pred[..., 4] + 0.40 * p[..., 1]
    if distinguish:
        value = value - STAKES * p[..., 3]
    return rating.choices((value - value[:, :, :1])[..., None], COST, PENALTY)


def teach(data, device, count, steps):
    def t(value):
        return torch.as_tensor(value, device=device)

    def join(key):
        return np.concatenate([data[k][0][key] for k in base.NAMES])

    route = join("route")
    fit = route[:, 0] % 7 != 0
    x = join("x")
    y = targets(join("scores"), join("changes"))
    lesson = rating.Lesson(t(x), t(base.action_features(x)), t(y), t(route[:, 0]), t(fit), SEED)
    if lesson.config != DIMS:
        raise ValueError("Incorrect dimensions")
    ids = lesson.index
    # Same start gets one combined vote, even if two defences reached it.
    weight = t(recost.emphasis(route))[ids]
    labels, groups = torch.unique(lesson.games[ids], return_inverse=True)
    for run in range(count):
        torch.manual_seed(SEED + 3451 * run)
        model = Outcome(**DIMS).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0026, weight_decay=0.14)
        w = weight * (0.25 + 0.75 * torch.empty(len(labels), device=device).exponential_()[groups])
        batches = ids[torch.multinomial(w, steps * 144, replacement=True)].reshape(steps, -1)
        for k, batch in enumerate(batches):
            if k == int(steps * 0.65):
                opt.param_groups[0]["lr"] = 0.00067
            out = model(lesson.x[batch], lesson.k[batch])
            loss = cost(out, lesson.y[batch])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.3)
            opt.step()
        lesson.nets.append(model.eval())
    ref = np.average(y[fit, 0, :4], axis=0, weights=weight.cpu().numpy())
    return lesson, ref


def calibrate(truth, pred, prior):
    return dict(
        n=len(truth),
        label=truth.mean(0).tolist(),
        model=pred.mean(0).tolist(),
        prior=prior.tolist(),
        brier=float(np.mean(np.sum((pred - truth) ** 2, axis=1))),
        constant=float(np.mean(np.sum((prior - truth) ** 2, axis=1))),
    )


def report(data, mask, moves):
    r = base.assess(data, moves, mask)
    y = data["scores"][mask]
    for tag, index in (("first", 0), ("second", -1), ("player", moves[mask])):
        play = y[np.arange(len(y)), index]
        r[tag]["shotDangerTicks"] = int(
            np.rint(play[:, base.COL("shotDanger")] * play[:, base.COL("clock")]).sum()
        )
    return r


def qualifies(reports):
    gains = 0
    for name in base.NAMES:
        q = reports[name]
        r = q["separate"]
        now = r["player"]
        if not r["passed"] or r["changed"] < 10:
            return False
        for t in ("first", "second"):
            before = r[t]
            if not base.qualifies(now, before) or now["opponentTook"] > before["opponentTook"]:
                return False
        gains += q["equal"]["player"]["opponentTook"] - now["opponentTook"]
    return gains > 0


def spec(count=COUNT, steps=STEPS):
    return dict(
        version=VERSION,
        seed=SEED,
        count=count,
        steps=steps,
        config=DIMS,
        threshold=COST,
        penalty=PENALTY,
        premium=STAKES,
        dispositions=list(DISPOSITIONS),
    )


def validate(cfg):
    if not cfg["passed"] or any(cfg.get(k) != v for k, v in spec().items()):
        raise ValueError("Incomplete spill lesson")
    for name in base.NAMES:
        info = cfg["reports"][name]["source"]
        if (
            info["partial"]
            or info["models"] != base.stamp(name)
            or info["seed"] != 486013
            or info["attempts"] != base.TOTAL
            or not 0 < info["held"] < info["stable"] <= base.TOTAL
        ):
            raise ValueError("Incomplete pressure course")
    if not qualifies(cfg["reports"]):
        raise ValueError("Unqualified change")


def unpack(f, cfg):
    validate(cfg)
    nets = []
    for i in range(COUNT):
        net = Outcome(**DIMS)
        net.load_state_dict({k: torch.from_numpy(f[f"cover.{i}." + k]) for k in net.state_dict()})
        nets.append(net.eval())
    xm, xs, km, ks = [torch.from_numpy(f["cover." + k]) for k in ("xm", "xs", "km", "ks")]

    @torch.inference_mode()
    def choose(state, key):
        x = rating.apply(torch.from_numpy(state), xm, xs)
        k = rating.apply(torch.from_numpy(key), km, ks)
        return select(rating.estimate(nets, x, k))

    return choose


def brief(name, key, r):
    fields = "current margin movingFree opponentTook firstLoss swings gf ga".split()
    print(
        name,
        key,
        r["changed"],
        r["passed"],
        *[[r[tag][v] for v in fields] for tag in ("first", "player", "second")],
        flush=True,
    )


def train(a):
    torch.set_num_threads(1)
    data = {name: base.examples(getattr(a, name), name, a.preview) for name in base.NAMES}
    count, steps = (2, 8) if a.preview else (COUNT, STEPS)
    lesson, prior = teach(data, a.device, count, steps)
    estimates = lesson.rate()
    reports = {}
    checks = []
    start = 0
    for name, (d, meta, fitting) in data.items():
        mask = fitting if a.preview else ~fitting
        group = slice(start, start + len(fitting))
        pred = estimates[:, group]
        start = group.stop
        plain = pred[:, :, 0, :4].softmax(-1).mean(0).cpu().numpy()[mask]
        truth = lesson.y[group, 0, :4].cpu().numpy()[mask]
        info = dict(source=meta, forecast=calibrate(truth, plain, prior))
        for label in ("equal", "separate"):
            moves = select(pred, label == "separate")[0].cpu().numpy()
            r = report(d, mask, moves)
            brief(name, label, r)
            info[label] = r
            if label == "separate":
                checks.append((d["x"][mask], moves[mask]))
        reports[name] = info
    ok = qualifies(reports) and not a.preview
    cfg = dict(**spec(count, steps), passed=ok, reports=reports)
    if ok:
        arrays = lesson.pack("cover")
        choose = unpack(arrays, cfg)
        for x, ids in checks:
            picked = choose(x, base.action_features(x))[0].numpy()
            if not np.array_equal(picked, ids):
                raise ValueError("Inconsistent CPU decisions")
        arrays["meta"] = np.frombuffer(json.dumps(cfg).encode(), "u1")
        with a.dest.open("xb") as f:
            np.savez_compressed(f, **arrays)
    with a.report.open("x", encoding="utf8") as f:
        json.dump(cfg, f, indent=2, allow_nan=False)
    print("exported", ok, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (*base.NAMES, "report", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    train(p.parse_args())
