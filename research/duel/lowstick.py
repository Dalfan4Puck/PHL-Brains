"""Learn a pitch decision from native misses and contacts without prescribing a play."""

from pathlib import Path
import argparse
import io
import json

import numpy as np
import torch
from . import gesture, mind, motion, pitch, rating, run

NAMES = gesture.FIELDS


def axes(o):
    body, _, v = mind.relative(o)
    axis = o[:, 33:35] - body
    axis = axis / np.linalg.norm(axis, axis=1, keepdims=True).clip(0.2)
    forward = (body * axis).sum(1)
    speed = (v * axis).sum(1)
    return forward, speed


def features(o, old, request):
    # The player gets the previous wrist and the first normal request only.
    # All locations are in the skater frame. No stored puck trajectory.
    h = o[:, 10:11]
    mirror = np.hstack([h, np.ones_like(h)])
    pu = o[:, 15:17] * mirror
    rel = (o[:, 19:21] - o[:, 3:5]) * mirror
    tip = o[:, 24:26] * mirror
    rate = (o[:, 27:29] - o[:, 3:5]) * mirror
    lag = o[:, 26]
    roll = old[:, 0] * h[:, 0]
    rv = (o[:, 84:86] - o[:, 3:5]) * mirror
    attack, speed = axes(o)
    # No clock feature needed. Use the same reference intervals across phases.
    x = motion.sensors(o, old, 0)
    u = motion.command(o, old, request)
    extra = [attack, speed, o[:, 33:35] * mirror, o[:, 35], roll, lag, rel, rate]
    for t in (0.065, 0.12, 0.19):
        disk = pu + rel * t
        near = pu + rv * t
        diff = disk - tip - rate * min(0.06, t)
        extra.extend([disk, near, diff, np.linalg.norm(diff, axis=1)])
    state = np.column_stack([x, u, *extra]).astype("f")
    angles = pitch.ANGLE[None, :]
    pen = request[:, 6:7]
    yaw = request[:, 7:8] * h
    former = old[:, 1:2]
    desired = np.where(angles == 0, pen, np.maximum(angles, pen))
    initial = pitch.adjust(former, pen, angles)
    initial[:, 0] = pen[:, 0]
    trajectory = [
        angles > 0,
        desired - pen,
        initial - pen,
        desired,
        desired - former,
        np.abs(desired - pen),
        np.abs(initial - former),
    ]

    def radial(p):
        return 2.5 * np.cos(np.deg2rad(p))

    for time, send in ((0.06, initial), (0.12, desired)):
        # Angle-dependent contraction. This does not assume we have actually
        # touched anything. The labels come from the moving puck on the rink.
        extend = radial(send)
        change = extend - radial(pen)
        disk = pu + rel * time
        lateral = np.sin(np.deg2rad(yaw)) * extend - 0.5
        depth = np.cos(np.deg2rad(yaw)) * extend + 0.3
        dx = lateral - disk[:, :1]
        dz = depth - disk[:, 1:]
        dzr = np.linalg.norm(disk + np.array([0.5, -0.3], "f"), axis=1, keepdims=True) - extend
        trajectory.extend(
            [
                extend,
                change,
                dx,
                dz,
                dzr,
                np.hypot(dx, dz),
                abs(dzr),
                send - o[:, 26:27] * 20,
                np.maximum(0, 30 - send),
            ]
        )
    return state, np.stack(np.broadcast_arrays(*trajectory), axis=2).astype("f")


def targets(y, late):
    def col(name):
        return y[:, :, NAMES.index(name)]

    margin = col("ourTime") - col("opponentTime")
    end = col("gainOur") - col("gainRival")
    clean = col("exact")
    retained = col("ourCarry")
    relief = col("safeLoose")
    bad = col("threat")
    safe = col("safe") - bad
    other = col("separation")
    result = col("ended")
    value = (
        0.80 * margin
        + 0.48 * end
        + 0.36 * clean
        + 0.29 * retained
        + (0.13 + 0.52 * late[:, None]) * relief
        + 0.08 * other
        + 0.14 * col("movingTime")
        + 0.09 * safe
        - 0.28 * bad
        + 0.85 * result
    )
    rewards = np.stack(
        [
            value,
            margin,
            end,
            clean,
            retained,
            relief,
            safe,
            other,
            bad,
            result,
            *[
                col(key + "." + what)
                for key in ("7", "15", "30")
                for what in ("won", "our", "their", "danger", "held")
            ],
        ],
        2,
    )
    return (rewards - rewards[:, :1]).astype("f")


def totals(actions, mask, scores, rewards):
    ix = np.flatnonzero(mask)
    p = actions[ix]
    report = dict(
        n=len(ix),
        changed=int((p != 0).sum()),
        frequency=np.bincount(p, minlength=len(pitch.ANGLE)).tolist(),
    )
    if not len(ix):
        return report
    first = scores[ix, 0]
    last = scores[ix, p]
    diff = rewards[ix, p]
    for k in "exact ourCarry safeLoose bad ownHit movingTime threat ended".split():
        z = NAMES.index(k)
        report[k] = [round(float(np.sum(t[:, z], dtype=np.float64)), 4) for t in (first, last)]
    report.update(
        gain=float(diff[:, 0].mean()),
        net=float(diff[:, 1].mean()),
        end=float(diff[:, 2].mean()),
        wins=int((diff[:, 0] > 0.05).sum()),
        losses=int((diff[:, 0] < -0.05).sum()),
    )
    return report


def load_trials(a):
    with np.load(a.source, allow_pickle=False) as f:
        q = {k: f[k] for k in ("raw", "tick", "route", "keys", "prior", "seat", "who")}
    game = q["route"][:, 0]
    if not np.isin(game, [g for g in range(1, 41) if g % 8]).all() or not (q["who"] == 2).all():
        raise ValueError("Expected defensive training only")
    pieces = []
    seen = set()
    for file in sorted(a.trials.glob("part-*/b-*.npz")):
        with np.load(file, allow_pickle=False) as f:
            ids = f["ids"]
            if not np.array_equal(f["options"], pitch.ANGLE) or f["fields"].tolist() != NAMES:
                raise ValueError("Mismatched trajectory")
            batch = ids.tolist() + f["lost"].tolist()
            if len(set(batch)) != len(batch) or seen.intersection(batch):
                raise ValueError("Duplicate training play")
            seen.update(batch)
            if not np.array_equal(q["route"][ids], f["route"]) or not np.array_equal(
                q["tick"][ids], f["tick"]
            ):
                raise ValueError("Incorrect play")
            pieces.append((ids, f["scores"], f["drift"]))
    if not a.preview and seen != set(range(len(game))):
        raise ValueError("Missing play")
    if not pieces:
        raise ValueError("No training set")
    ix, y, drift = [np.concatenate(v) for v in zip(*pieces)]
    if y.shape != (len(ix), len(pitch.ANGLE) + 1, len(NAMES)) or not np.isfinite(y).all():
        raise ValueError("Incorrect label shape")
    delta = abs(y[:, 0] - y[:, -1])
    match = delta[:, [NAMES.index(k) for k in ("exact", "ourCarry", "safeLoose", "ended")]].max(1) == 0
    keep = (drift <= 1e-4) & (delta[:, :2].max(1) < 0.08) & match
    sub = np.flatnonzero(keep)
    sub = sub[np.argsort(ix[sub])]
    ids = ix[sub]
    y = y[sub]
    y[:, 0] = (y[:, 0] + y[:, -1]) * 0.5
    route = game[ids]
    meta = dict(
        attempted=len(seen),
        stable=len(ids),
        fit=int((route % 7 != 0).sum()),
        held=int((route % 7 == 0).sum()),
        duplicate=int((~match).sum()),
        reset=int((drift > 1e-4).sum()),
        partial=a.preview,
    )
    return q["raw"][ids], q["prior"][ids], q["keys"][ids, 0, q["seat"][ids]], y[:, :-1], route, meta


def learn(a):
    o, old, u, y, games, meta = load_trials(a)
    print(meta, flush=True)
    x, k = features(o, old, u)
    forward, speed = axes(o)
    late = forward > 0.65
    value = targets(y, late)

    def device(arr):
        return torch.as_tensor(arr, device=a.device)

    check = games % 7 == 0
    net = rating.Lesson(device(x), device(k), device(value), device(games), device(~check), a.seed)
    weight = 1 + 0.65 * late + 0.35 * (o[:, 29] < 1.25)
    net.fit(a.count, a.steps, device(weight.astype("f")))
    acts, _ = rating.choices(net.rate(), a.threshold, a.penalty)
    choice = acts.cpu().numpy()
    tests = {}
    for name, m in (
        ("all", check),
        ("behind", check & late),
        ("driving", check & late & (speed > 2.7) & (o[:, 35] < 25)),
        ("high", check & (o[:, 26] > 0.22)),
        ("low", check & (o[:, 26] <= 0.22)),
    ):
        tests[name] = t = totals(choice, m, y, value)
        if t["n"]:
            print(
                name,
                t["n"],
                t["changed"],
                t["exact"],
                t["safeLoose"],
                t["ourCarry"],
                round(t["net"], 4),
                round(t["gain"], 4),
                flush=True,
            )
    stats = tests["all"]
    passed = bool(
        stats["n"] >= 80
        and stats["changed"] >= 10
        and stats["gain"] > 0
        and stats["net"] > 0
        and stats["exact"][1] > stats["exact"][0]
        and tests["behind"].get("gain", -1) >= 0
    )
    cfg = dict(
        lesson=meta,
        seed=a.seed,
        config=net.config,
        count=a.count,
        steps=a.steps,
        threshold=a.threshold,
        penalty=a.penalty,
        passed=passed,
        source=run.digest(a.source),
    )
    with a.report.open("x", encoding="utf8") as f:
        json.dump(dict(config=cfg, checks=tests), f, indent=2, allow_nan=False)
    if passed and not a.preview:
        with a.dest.open("xb") as f:
            np.savez_compressed(
                f,
                pitchcfg=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1"),
                **net.pack("pitch"),
            )


def read(f, cfg):
    choose = rating.unpack(f, "pitch", cfg)

    def decision(o, prior, u):
        key, score = choose(*features(o, prior, u))
        return int(key.item()), float(score.item())

    return decision


class Check:
    def __init__(self, score):
        self.score = score
        self.reset()

    def reset(self):
        self.pending = self.age = self.cool = self.key = 0
        self.output = [0.0] * 4

    def act(self, o, belief, prior, u):
        self.output = [0.0] * 4
        self.age += 1
        if self.cool:
            self.cool -= 1
        if o[0, 9] > 0.5 or o[0, 18] > 0.36 or o[0, 17] > 5.2 or belief[0, 1] > 0.48:
            self.pending = 0
            return u
        if not self.pending:
            if (
                self.cool
                or self.age <= 2
                or belief[0, 2] < 0.45
                or u[0, 6] >= 40
                or not pitch.support(o)[0]
            ):
                return u
            self.key, self.gain = self.score(o, prior[:, 5:8], u)
            if not 0 <= self.key < len(pitch.ANGLE):
                raise ValueError("Illegal reach")
            if not self.key:
                self.output = [0.0, self.gain, 0.0, 0.0]
                return u
            self.pending = pitch.LENGTH
            self.cool = 12
        self.pending -= 1
        value = pitch.adjust(prior[0, 6], u[0, 6], pitch.ANGLE[self.key])
        change = bool(abs(value - u[0, 6]) > 1e-5)
        self.output = [self.key, self.gain, pitch.LENGTH - self.pending, float(change)]
        if not change:
            return u
        result = u.copy()
        result[0, 6] = value
        return result


def equip(a):
    from . import actor

    with np.load(a.parent, allow_pickle=False) as f:
        data = dict(f)
    cfg = json.loads(data["settings"].tobytes())
    if "pitch" in cfg:
        raise ValueError("Player already has a height reader")
    with np.load(a.model, allow_pickle=False) as f:
        meta = json.loads(f["pitchcfg"].tobytes())
        if meta["lesson"]["partial"] or not meta["passed"]:
            raise ValueError("Incomplete training")
        cfg["pitch"] = meta
        data.update({k: f[k] for k in f if k.startswith("pitch.")})
    data["settings"] = np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1")
    buf = io.BytesIO()
    np.savez_compressed(buf, **data)
    buf.seek(0)
    actor.load(buf)
    with a.dest.open("xb") as f:
        f.write(buf.getvalue())
    print(run.digest(a.dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    q = sub.add_parser("learn")
    for name in ("source", "trials", "dest", "report"):
        q.add_argument(name, type=Path)
    q.add_argument("--seed", type=int, default=280044)
    q.add_argument("--steps", type=int, default=510)
    q.add_argument("--count", type=int, default=9)
    q.add_argument("--threshold", type=float, default=0.035)
    q.add_argument("--penalty", type=float, default=0.55)
    q.add_argument("--preview", action="store_true")
    q.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    q.set_defaults(fn=learn)
    e = sub.add_parser("equip")
    for name in ("parent", "model", "dest"):
        e.add_argument(name, type=Path)
    e.set_defaults(fn=equip)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.fn(a)
