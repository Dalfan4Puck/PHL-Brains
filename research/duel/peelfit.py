"""Learn which controlled stride keeps the puck clear of a pursuing defender."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from . import avoid, continuation, peel, rating, run, stride, swing

FIELDS = peel.FIELDS
N = peel.N


def stable(y, drift):
    if y.ndim != 3 or y.shape[1:] != (N + 1, len(FIELDS)):
        raise ValueError("Missing choices or repeat")
    d = abs(y[:, 0] - y[:, -1])
    return (
        (drift <= 0.01)
        & (d[:, FIELDS.index("goal")] == 0)
        & (d[:, [FIELDS.index("own"), FIELDS.index("them")]].max(1) <= 0.08)
    )


def grade(y):
    q = {k: y[..., i] for i, k in enumerate(FIELDS)}
    seconds = q["clock"] * 0.01
    moving = q["moving"] * seconds
    enemy = q["them"] * seconds
    net = q["own"] * seconds - enemy
    made = q["createdRoom"] * q["kept50"] * q["firstMotion"]
    cost = (
        0.26 * q["rivalStrip"]
        + 0.13 * q["rivalHit"]
        + 0.15 * q["opponentReturn"]
        + 0.056 * q["reversals"]
        + 0.008 * q["jerk"]
        + 0.10 * q["wall"] * seconds
        + 0.20 * q["chips"]
        + 0.17 * q["crowded"] * seconds
        + 0.02 * q["turns"]
    )
    reward = (
        0.50 * net
        + 0.55 * moving
        + 0.14 * q["exit"] * seconds
        + 0.15 * made
        + 0.12 * q["kept25"]
        + 0.16 * q["kept50"]
        + 0.10 * q["handExit"]
        + 0.08 * q["freeBlade"]
        + 0.12 * q["progress"].clip(-5, 5) / 5
        - 0.45 * q["breakaway"] * seconds
        + 3.6 * q["goal"]
        - cost
    )
    return np.stack(
        [
            reward,
            net,
            moving,
            enemy,
            made,
            q["kept50"],
            q["freeBlade"],
            q["rivalStrip"],
            q["handExit"],
            q["opponentReturn"],
            q["chips"],
            cost,
            q["goal"],
        ],
        -1,
    )


def report(y, choice, changes, use):
    picked = choice[use]
    if not len(picked):
        return dict(n=0)
    if picked.ndim != 1 or picked.min() < 0 or picked.max() >= N:
        raise ValueError("Invalid turn")
    before = y[use, 0]
    after = y[use, picked]

    def summary(labels):
        q = {k: labels[:, i] for i, k in enumerate(FIELDS)}
        fields = "kept25 kept50 openGap handExit freeBlade rivalHit rivalStrip opponentReturn chips reversals turns clean".split()
        stats = {k: int(q[k].sum()) for k in fields}
        for key in "moving own them exit wall crowded breakaway".split():
            stats[key] = round(float((q[key] * q["clock"] * 0.01).sum(dtype="f8")), 5)
        stats.update(
            gf=int((q["goal"] > 0).sum()),
            ga=int((q["goal"] < 0).sum()),
            spills=int(((q["had"] > 0) & (q["kept50"] == 0) & (q["opponentReturn"] == 0)).sum()),
            room=round(float(q["createdRoom"].sum()), 4),
        )
        return stats

    delta = grade(after) - grade(before)
    frames = changes[use, picked]
    return dict(
        n=len(picked),
        moves=np.bincount(picked, minlength=N).tolist(),
        active=int((frames > 0).sum()),
        frames=int(frames.sum()),
        before=summary(before),
        after=summary(after),
        value=round(float(delta[:, 0].sum(dtype="f8")), 5),
        margin=round(float(delta[:, 1].sum(dtype="f8")), 5),
        up=int((delta[:, 2] > 0.005).sum()),
        down=int((delta[:, 2] < -0.005).sum()),
        moving=round(float(delta[:, 2].sum(dtype="f8")), 5),
    )


def passes(r):
    if r["n"] == 0 or r["active"] < 10:
        return False
    a, b = r["before"], r["after"]
    return (
        r["moving"] > 0
        and r["margin"] > 0
        and r["value"] > 0
        and b["them"] < a["them"]
        and b["ga"] <= a["ga"]
        and b["reversals"] <= a["reversals"] + 0.1 * r["active"]
    )


def skating(f):
    spec = json.loads(f["avoid.stride.spec"].tobytes())
    if spec["frames"] != stride.STRIDE:
        raise ValueError("Mismatched stride")
    net = stride.Stride(**spec["cfg"])
    net.load_state_dict({k: torch.from_numpy(f["avoid.stride." + k]) for k in net.state_dict()})
    return net.eval()


def read(f, cfg):
    info = cfg["practice"]
    if (
        not cfg["passed"]
        or info["partial"]
        or info["attempts"] != continuation.TOTAL
        or info["models"][-1] != "turn-1"
        or not np.array_equal(cfg["actions"], peel.ACTIONS)
        or cfg["horizon"] != peel.HORIZON
        or cfg["length"] != peel.escape.LENGTH
    ):
        raise ValueError("No qualifying turn lesson")
    decide = rating.unpack(f, "peel", cfg)
    net = skating(f)

    @torch.inference_mode()
    def turn(x):
        state, key = avoid.project(torch.from_numpy(x[None]), net)
        idx, _ = decide(state.numpy(), key.numpy())
        return int(idx.item())

    return turn


def train(a):
    rows, info = rating.practice(
        a.source,
        FIELDS,
        peel.ACTIONS,
        total=continuation.TOTAL,
        expected=(N + 1, len(FIELDS)),
        preview=a.preview,
        extra=("step", "side"),
        horizon=peel.HORIZON,
    )
    names = info["models"]
    if (
        len(names) != 9
        or names[-1] != "turn-1"
        or names[2] != names[3]
        or names[2] != run.digest(a.base)
        or rows["x"].shape[1:] != (peel.INPUT,)
        or (rows["x"][:, 131] <= 0.54).any()
        or not np.isin(rows["side"], (0, 1)).all()
    ):
        raise ValueError("Expected the same two-way player on each side and a local carry")
    with np.load(a.base, allow_pickle=False) as f:
        raw = dict(f)
    base = json.loads(raw.pop("settings").tobytes())
    if (
        "steering" not in base
        or "lane" not in base
        or any(k in base for k in ("spar", "peel", "reclaim", "intent", "release", "tempo"))
    ):
        raise ValueError("Unexpected parent")
    train = rows["route"][:, 0] % 7 != 0
    good = stable(rows["scores"], rows["drift"])
    use = good & train if a.preview else good
    game = rows["route"][use, 0]
    checked = ~train[use]
    if len(np.unique(game[~checked])) < 5 or (not a.preview and not checked.any()):
        raise ValueError("Need independent games")
    y = rows["scores"][use]
    seat = rows["side"][use]
    second = 5 * seat != rows["route"][use, 2]
    info.update(
        fit=int((~checked).sum()),
        check=int(checked.sum()),
        excluded=int((~good).sum()),
        missed=info["attempts"] - info["used"],
    )

    def t(z):
        return torch.as_tensor(z, device=a.device)

    with torch.no_grad():
        state, key = avoid.project(t(rows["x"][use]), skating(raw).to(a.device))
    lesson = rating.Lesson(state, key, t(swing.targets(y, grade)), t(game), t(~checked), a.seed)
    lesson.fit(a.count, a.steps)
    idx, _ = rating.choices(lesson.rate(), a.threshold, a.penalty)
    choice = idx.cpu().numpy()
    reports = {}
    for name, subset in [
        ("fit", ~checked),
        ("check", checked),
        ("initialCarrier", checked & ~second),
        ("initialDefender", checked & second),
        ("controlled", checked & (y[:, 0, FIELDS.index("had")] > 0)),
    ]:
        if a.preview and name != "fit":
            continue
        r = report(y, choice, rows["changes"][use], subset)
        reports[name] = r
        if r["n"]:
            print(
                name,
                r["n"],
                r["active"],
                r["moving"],
                r["margin"],
                [(r[k]["gf"], r[k]["ga"]) for k in ("before", "after")],
                flush=True,
            )
    ok = not a.preview and passes(reports["check"])
    cfg = dict(
        passed=ok,
        practice=info,
        actions=peel.ACTIONS.tolist(),
        config=lesson.config,
        count=a.count,
        steps=a.steps,
        seed=a.seed,
        threshold=a.threshold,
        penalty=a.penalty,
        length=peel.escape.LENGTH,
        horizon=peel.HORIZON,
    )
    with a.report.open("x") as f:
        json.dump(dict(cfg=cfg, report=reports), f, indent=2, allow_nan=False)
    if ok:
        data = lesson.pack("peel")
        if set(raw) & set(data):
            raise ValueError("Repeated state")
        raw.update(data)
        read(raw, cfg)
        base["peel"] = cfg
        with a.player.open("xb") as f:
            np.savez_compressed(
                f, settings=np.frombuffer(json.dumps(base, sort_keys=True).encode(), "u1"), **raw
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "base", "report", "player"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--preview", action="store_true")
    p.add_argument("--count", type=int, default=7)
    p.add_argument("--steps", type=int, default=490)
    p.add_argument("--seed", type=int, default=298347)
    p.add_argument("--threshold", type=float, default=0.045)
    p.add_argument("--penalty", type=float, default=0.38)
    train(p.parse_args())
