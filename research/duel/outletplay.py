"""Which input helps the skater defuse danger without putting the puck through the goalie?"""

import argparse
from pathlib import Path
import io
import json
import numpy as np
import torch
from . import clearance, rating, run, safety

N = len(clearance.ACTIONS)
FIELDS = safety.FIELDS


def features(x):
    if x.ndim != 2 or x.shape[1] != 205:
        raise ValueError("Expected a goal-relative observation")
    state = x[:, :120]
    mode, direction, yaw = clearance.ACTIONS.T[:, None, :]
    # Approximate directions in the (cross, away from net) frame. The
    # learned rating uses native outcomes, not this linear approximation.
    along = x[:, 26:27]
    across = x[:, 25:26]
    drive = np.where(mode == 4, 1.0, np.where(mode == 3, -1.0, 0.0))
    dx = direction * along - drive * across
    dz = direction * across + drive * along
    dist = x[:, 9:10] - x[:, 11:12]
    depth = x[:, 10:11] - x[:, 12:13]
    requested = np.where(yaw != 0, (x[:, 37:38] + yaw).clip(-92.5, 92.5), x[:, 45:46])
    angle = np.deg2rad(requested - x[:, 37:38])
    c, s = np.cos(angle), np.sin(angle)
    swept = dist * (c - 1) + depth * s
    lifted = depth * (c - 1) - dist * s
    ax = x[:, 15:16] + 0.10 * x[:, 17:18] + 0.75 * swept + 0.04 * dx
    az = x[:, 16:17] + 0.10 * x[:, 18:19] + 0.75 * lifted + 0.04 * dz
    grid = np.broadcast_arrays(
        *(mode == i for i in range(5)),
        direction,
        yaw,
        abs(yaw),
        dx,
        dz,
        requested,
        swept,
        lifted,
        ax,
        az,
        np.hypot(ax, az),
        dx * x[:, :1],
        dz * x[:, 1:2],
        swept * x[:, :1],
        lifted * x[:, 1:2],
        x[:, 9:10] + swept,
        x[:, 10:11] + lifted,
    )
    return state, np.stack(grid, axis=-1).astype("f")


def labels(y):
    a = y[:, :-1].copy()
    a[:, 0] = (y[:, 0] + y[:, -1]) / 2

    def q(k):
        return a[:, :, FIELDS.index(k)]

    # The decision can cost a goal even when both the first and last
    # touches belong to the defender. Only reward low-risk possession.
    ga = q("concede")
    safe = q("safeHold")
    danger = q("slotTime") + 0.5 * q("endDanger") + 0.4 * q("carryRisk")
    clears = q("lateClear") + q("emergency")
    relief = q("endExit") + 0.3 * q("released")
    score = (
        -5 * ga
        - 1.15 * danger
        - 0.62 * q("imminent")
        + 0.64 * safe
        + 0.25 * relief
        + 0.40 * clears
        + 0.21 * q("clean")
        - 0.2 * q("them")
        - 0.12 * q("crowded")
        - 0.12 * q("wall")
        - 0.14 * q("chips")
        + 0.07 * q("moving")
        + 0.08 * q("direct")
    )
    target = np.stack(
        [
            score,
            -ga,
            danger,
            safe,
            relief,
            q("held"),
            q("them"),
            q("clean"),
            q("endOwn"),
            q("direct"),
            q("carryRisk"),
            clears,
            q("imminent"),
        ],
        -1,
    )
    return target - target[:, :1]


def checks(y, actions, mask):
    b = y[mask]
    ix = actions[mask]
    ref = b[:, 0]
    v = b[np.arange(len(b)), ix]

    def col(k):
        return FIELDS.index(k)

    def diff(k):
        a = ref[:, col(k)]
        c = v[:, col(k)]
        return [round(float(a.sum()), 4), round(float(c.sum()), 4)]

    g = col("concede")
    reward = labels(b)[np.arange(len(b)), ix, 0]
    return dict(
        n=len(ix),
        changed=int((ix != 0).sum()),
        actions=np.bincount(ix, minlength=N).tolist(),
        prevented=int((ref[:, g] > v[:, g]).sum()),
        caused=int((ref[:, g] < v[:, g]).sum()),
        gain=round(float(reward.mean()), 5) if len(reward) else None,
        **{
            k: diff(k)
            for k in (
                "concede",
                "finishWithPuck",
                "goalLineCarry",
                "safeHold",
                "direct",
                "clean",
                "emergency",
                "lateClear",
                "carryRisk",
                "held",
                "slotTime",
                "own",
                "them",
                "endExit",
                "imminent",
                "crowded",
                "wall",
            )
        },
    )


def screen(d):
    v = d["scores"]
    success = [FIELDS.index(k) for k in ("concede", "goal", "lateClear", "emergency")]
    stable = (v[:, 0, success] == v[:, -1, success]).all(1)
    positions = [FIELDS.index(k) for k in ("own", "them", "slotTime")]
    stable &= abs(v[:, 0, positions] - v[:, -1, positions]).max(1) <= 0.10
    return stable


def learn(a):
    d, meta = rating.practice(
        a.source, FIELDS, clearance.ACTIONS, total=1231, expected=(N + 1, len(FIELDS)), preview=a.preview
    )
    keep = screen(d)
    game = d["route"][keep, 0]
    real = d["route"][keep, 3] == 0
    check = game % 7 == 0
    if not check.any():
        raise ValueError("Need diagnostic games")
    meta.update(discarded=int((~keep).sum()), fit=int((~check).sum()), check=int(check.sum()))
    y = d["scores"][keep]
    x, k = features(d["x"][keep])
    print(meta, flush=True)

    def cast(m):
        return torch.as_tensor(m, device=a.device)

    # Selection weights use source and observed geometry alone. Do not
    # condition the sampling probability on whether a goal was scored.
    sample = np.where(real, 1.75, 1.0).astype("f")
    net = rating.Lesson(cast(x), cast(k), cast(labels(y)), cast(game), cast(~check), a.seed)
    net.fit(a.count, a.steps, cast(sample))
    acts, _ = rating.choices(net.rate(), a.threshold, a.penalty)
    choice = acts.cpu().numpy()
    tests = {
        name: checks(y, choice, select)
        for name, select in (("all", check), ("natural", check & real), ("practice", check & ~real))
    }
    for name, v in tests.items():
        print(
            name, v["n"], v["changed"], v["concede"], v["slotTime"], v["safeHold"], v["gain"], flush=True
        )
    allrows = tests["all"]
    natural = tests["natural"]
    use = bool(
        natural["n"] >= 10
        and allrows["changed"] >= 5
        and allrows["gain"] > 0
        and allrows["prevented"] > allrows["caused"]
        and natural["prevented"] >= natural["caused"]
        and allrows["slotTime"][1] <= allrows["slotTime"][0]
    )
    cfg = dict(
        lesson=meta,
        count=a.count,
        config=net.config,
        steps=a.steps,
        seed=a.seed,
        threshold=a.threshold,
        penalty=a.penalty,
        passed=use,
    )
    with a.report.open("x", encoding="utf8") as f:
        json.dump(dict(config=cfg, checks=tests), f, indent=2, allow_nan=False)
    if use and not a.preview:
        with a.dest.open("xb") as f:
            np.savez_compressed(
                f,
                exitcfg=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1"),
                **net.pack("exit"),
            )


def read(f, cfg):
    evaluate = rating.unpack(f, "exit", cfg)

    def choose(x):
        a, b = evaluate(*features(x[None]))
        return int(a.item()), float(b.item())

    return choose


def equip(a):
    from . import actor

    with np.load(a.parent, allow_pickle=False) as f:
        data = dict(f)
    info = json.loads(data["settings"].tobytes())
    if "exit" in info:
        raise ValueError("Player already has a clearance model")
    with np.load(a.model, allow_pickle=False) as f:
        cfg = json.loads(f["exitcfg"].tobytes())
        if (
            not cfg["passed"]
            or cfg["lesson"]["partial"]
            or cfg["lesson"]["models"][2] != run.digest(a.parent)
        ):
            raise ValueError("Need the full run and its original parent")
        info["exit"] = cfg
        data.update({k: f[k] for k in f if k.startswith("exit.")})
    data["settings"] = np.frombuffer(json.dumps(info, sort_keys=True).encode(), "u1")
    buf = io.BytesIO()
    np.savez_compressed(buf, **data)
    buf.seek(0)
    actor.load(buf)
    with a.dest.open("xb") as f:
        f.write(buf.getvalue())
    print(run.digest(a.dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(required=True)
    q = modes.add_parser("learn")
    for name in ("source", "dest", "report"):
        q.add_argument(name, type=Path)
    q.add_argument("--seed", type=int, default=879197)
    q.add_argument("--steps", type=int, default=305)
    q.add_argument("--count", type=int, default=11)
    q.add_argument("--threshold", type=float, default=0.10)
    q.add_argument("--penalty", type=float, default=0.60)
    q.add_argument("--preview", action="store_true")
    q.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    q.set_defaults(fn=learn)
    q = modes.add_parser("equip")
    for name in ("parent", "model", "dest"):
        q.add_argument(name, type=Path)
    q.set_defaults(fn=equip)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.fn(a)
