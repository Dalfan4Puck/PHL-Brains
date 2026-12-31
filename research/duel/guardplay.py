"""Use a pressure forecast to compare skating options that actually ran in Puck."""

import argparse
import json
from pathlib import Path
import torch
import numpy as np
from . import angle, mind, outlet, pressure, rating, run, stride

LABELS = outlet.FIELDS


def geometry(x, proposals, cues):
    # In the body frame at the time of the observation, compare the
    # learned rival blade with the shift caused by each candidate move.
    # Puck response is uncertain. Use both partial and full carry as
    # feature values, never as rewards.
    shift = proposals[..., 11:13] - proposals[:, :1, 11:13]
    turn = proposals[..., 15:16] - proposals[:, :1, 15:16]
    hand = x[:, None, 69 + 34 : 69 + 36]
    gap = cues[:, -9:-3].reshape(len(x), 3, 2) * 3
    parts = []
    for j, t in enumerate(pressure.STEPS):
        weight = min(1, t / 8) ** 2 + max(0, t / 8 - 1) * 1.15
        pos = shift * weight
        yaw = turn * weight
        c, s = yaw.cos(), yaw.sin()
        right, front = hand.split(1, dim=2)
        delta = torch.cat([(c - 1) * right + s * front, (c - 1) * front - s * right], 2)
        original = gap[:, j : j + 1]
        for scale in (0.35, 0.85):
            diff = original - scale * (delta + pos)
            dist = diff.norm(dim=2, keepdim=True)
            gain = dist - original.norm(dim=2, keepdim=True)
            side = diff[..., 0:1] * front - diff[..., 1:2] * right
            parts.extend([diff, dist, gain, gain * cues[:, None, -3:][:, :, j : j + 1], side])
    return torch.cat(parts, -1)


def feature_set(x, skating, bundle, enabled):
    actions = angle.project(x, skating)
    inputs = outlet.geometry(x, actions)
    z = pressure.cues(bundle, x)
    aux = geometry(x, actions, z)
    if not enabled:
        z = torch.zeros_like(z)
        aux = torch.zeros_like(aux)
    return torch.cat([x, z], 1), torch.cat([inputs, aux], 2)


def values(y):
    def f(name):
        return y[:, :, LABELS.index(name)]

    duration = f("duration") / 100
    margin = (f("own") - f("them")) * duration
    carry = f("pressureMoves") * duration
    moving = f("skating") * duration
    productive = f("attack") * duration
    danger = f("lost") + 0.5 * f("taken")
    cost = f("wall") + 0.5 * f("stalled") + f("crowded")
    score = (
        0.82 * margin
        + 0.86 * carry
        + 0.36 * moving
        + 0.21 * productive
        + 0.32 * f("escape")
        - 0.24 * danger
        + 0.27 * f("kept")
        + 0.15 * f("stable")
        - 0.12 * f("pushed")
        - 0.31 * cost
        + 0.09 * np.clip(f("progress") / 3, -1, 1)
        + 0.22 * f("shot")
        + 3 * f("goal")
    )
    v = np.stack(
        [
            score,
            margin,
            carry,
            moving,
            productive,
            danger,
            cost,
            f("escape"),
            f("stable"),
            f("lastOwn"),
            f("lastThem"),
            f("taken"),
            f("kept"),
            f("pushed"),
            f("wall"),
        ],
        2,
    )
    return (v - v[:, :1]).astype("f")


def results(y, change, pick, mask):
    ids = np.flatnonzero(mask)
    res = dict(
        n=len(ids),
        changed=int(np.count_nonzero(pick[ids])),
        choices=np.bincount(pick[ids], minlength=y.shape[1]).tolist(),
    )
    if not len(ids):
        return res
    d = change[ids, pick[ids]]
    before = y[ids, 0]
    after = y[ids, pick[ids]]
    res.update(
        gain=float(d[:, 0].mean()), wins=int((d[:, 0] > 0.06).sum()), losses=int((d[:, 0] < -0.06).sum())
    )
    for name in (
        "own",
        "them",
        "skating",
        "pressureMoves",
        "pushed",
        "attack",
        "crowded",
        "wall",
        "taken",
        "lost",
        "escape",
        "kept",
        "goal",
        "shot",
        "held",
    ):
        idx = LABELS.index(name)

        def total(t):
            z = t[:, idx].astype("d")
            if name in (
                "own",
                "them",
                "skating",
                "pressureMoves",
                "pushed",
                "attack",
                "crowded",
                "wall",
            ):
                z = z * t[:, LABELS.index("duration")] / 100
            return round(float(z.sum()), 4)

        res[name] = [total(before), total(after)]
    res["margin"] = round(float(d[:, 1].sum()), 4)
    return res


def passed(d):
    return bool(
        d["n"] >= 50
        and d["changed"] >= 10
        and d["gain"] > 0
        and d["margin"] > 0
        and d["pressureMoves"][1] > d["pressureMoves"][0]
        and d["goal"][1] >= d["goal"][0]
        and d["taken"][1] <= d["taken"][0]
    )


def train(a):
    book, n, stamp = angle.rows(a.trials, carrying=True)
    ok = angle.reliable(book["scores"])
    y = book["scores"][ok]
    y[:, 0] = (y[:, 0] + y[:, -1]) * 0.5
    y = y[:, :-1]
    games = book["route"][ok, 0]
    test = games % 7 == 0
    if not test.any() or test.all():
        raise ValueError("Need held games")
    change = values(y)

    def device(x):
        return torch.as_tensor(x, device=a.device)

    skating = stride.read(a.stride, a.device)
    with np.load(a.model, allow_pickle=False) as f:
        info = json.loads(f["description"].tobytes())
        if info["fields"] != pressure.FIELDS or info["times"] != list(pressure.STEPS):
            raise ValueError("Different pressure model")
        pressure_net = pressure.load(f, "", info["cfg"])
        perception = {"entry.forecast." + k: f[k] for k in f if k != "description"}
    bundle = tuple(t.to(a.device) for t in pressure_net)
    output = {}
    print(n, "screens", len(games), "reliable", int(test.sum()), "held", flush=True)
    for enabled, mode in ((False, "without"), (True, "with")):
        with torch.no_grad():
            x, opts = feature_set(device(book["x"][ok]), skating, bundle, enabled)
        net = rating.Lesson(x, opts, device(change), device(games), device(~test), a.seed)
        net.fit(a.count, a.steps)
        action, _ = rating.choices(net.rate(), a.threshold, a.penalty)
        action = action.cpu().numpy()
        report = {}
        for key, mask in (
            ("all", test),
            ("human", test & (book["route"][ok, 3] == 0)),
            ("alreadyAhead", test & (y[:, 0, LABELS.index("front")] > 0.5)),
        ):
            report[key] = results(y, change, action, mask)
        d = report["all"]
        print(
            mode,
            d["changed"],
            "under pressure",
            d["pressureMoves"],
            "margin",
            d["margin"],
            "clean losses",
            d["taken"],
            "goals",
            d["goal"],
            flush=True,
        )
        output[mode] = report
    active = output["with"]["all"]
    prior = output["without"]["all"]
    use = (
        passed(active)
        and active["pressureMoves"][1] > prior["pressureMoves"][1]
        and active["gain"] > prior["gain"]
    )
    spec = dict(
        seed=a.seed,
        steps=a.steps,
        count=a.count,
        threshold=a.threshold,
        penalty=a.penalty,
        carrying=True,
        architecture="pressure",
        passed=use,
        attacker=str(stamp[0]),
        reference=str(stamp[1]),
        config=net.config,
        forecast=info["cfg"],
        skate=skating.cfg,
        model=run.digest(a.model),
        stride=run.digest(a.stride),
        fit=int((~test).sum()),
        held=int(test.sum()),
    )
    with a.report.open("x", encoding="utf8") as f:
        json.dump(dict(spec=spec, checks=output), f, indent=2, allow_nan=False)
    if not use or a.preview:
        return
    with a.dest.open("xb") as f:
        np.savez_compressed(
            f,
            entrycfg=np.frombuffer(json.dumps(spec, sort_keys=True).encode(), "u1"),
            **net.pack("entry.line"),
            **mind.arrays(skating, "entry.motion."),
            **perception,
        )


def read(f, cfg):
    if not cfg.get("carrying") or not cfg["passed"]:
        raise ValueError("Unqualified carrier")
    predictor = pressure.load(f, "entry.forecast.", cfg["forecast"])
    skating = stride.Stride(**cfg["skate"])
    skating.load_state_dict({k: torch.from_numpy(f["entry.motion." + k]) for k in skating.state_dict()})
    skating.eval()
    select = rating.unpack(f, "entry.line", cfg)

    @torch.inference_mode()
    def choose(key):
        x, k = feature_set(torch.from_numpy(key[None]), skating, predictor, True)
        idx, gain = select(x.numpy(), k.numpy())
        return int(idx.item()), float(gain.item())

    return choose


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "trials", "stride", "dest", "report"):
        p.add_argument(k, type=Path)
    p.add_argument("--seed", type=int, default=640426)
    p.add_argument("--steps", type=int, default=322)
    p.add_argument("--count", type=int, default=9)
    p.add_argument("--threshold", type=float, default=0.073)
    p.add_argument("--penalty", type=float, default=0.46)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--preview", action="store_true")
    torch.set_num_threads(1)
    train(p.parse_args())
