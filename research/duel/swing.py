"""Select the next PHL motion by comparing what it does against a responsive skater."""

from pathlib import Path
import argparse
import json
import numpy as np
import torch
from . import rating, intent, run, livehands, hands, flow, guard

NAMES = livehands.FIELDS
ZERO = 0
STUDIES = ("ordinary", "current", "visible")
# Shape of the reading held fixed. "Ordinary" takes out direct opposing geometry
# at the choice step. The original player and the motion proposals still see it.
GEOMETRY = np.r_[11:15, 21:23, 27:29, 33:37, 38, 40, 42:45, 59, 61, 63:66, 66:74, 113:115, 120]
SHORT_TERM = np.r_[66:86]
OPTIONS = np.r_[19:22, 29:32, 39:42]


def mask(x, keys, mode):
    if x.shape[-1] != 123 or keys.shape[1:] != (hands.N, 42):
        raise ValueError("Unexpected shape")
    if mode == "visible":
        return x, keys
    if mode not in STUDIES:
        raise ValueError("Unknown wrist condition")
    state = x.copy()
    choices = keys.copy()
    state[:, SHORT_TERM] = 0
    if mode == "ordinary":
        state[:, GEOMETRY] = 0
        choices[:, :, OPTIONS] = 0
    return state, choices


def clean(y, drift):
    """Discard a label when the ordinary player disagrees with its own continuation."""
    if y.shape[1:] != (hands.N + 1, len(NAMES)):
        raise ValueError("Missing paths")
    d = abs(y[:, 0] - y[:, -1])
    flags = d[:, [NAMES.index(k) for k in ("goal", "direct", "clean")]]
    control = d[:, [NAMES.index(k) for k in ("own", "them")]]
    return (drift <= 0.2) & (control.max(1) <= 0.08) & (flags.max(1) == 0)


def values(y):
    d = {k: y[..., j] for j, k in enumerate(NAMES)}
    time = d["clock"] * 0.01
    net = (d["own"] - d["them"]) * time
    push = d["progress"].clip(-5, 5) / 5
    # An immediate return earns little, even when the original check was real.
    # A clear without control is worth more from behind than in open ice.
    chance = 0.18 * d["direct"] + 0.39 * d["clean"] + 0.19 * d["sustained"] + 0.26 * d["convert"]
    beaten = (
        0.14 * d["lateHit"] + 0.33 * d["lateClear"] + 0.26 * d["emergency"] + 0.16 * d["knockedFree"]
    )
    effort = 0.067 * d["reversals"] + 0.017 * d["jerk"].clip(0, 9)
    shot = 0.56 * d["breakaway"] + 0.26 * d["turn"] + 0.23 * d["shotDanger"]
    last = d["lastOwn"] - d["lastThem"]
    # Being clear of the attacker is useful, but a puck left loose is not a recovery.
    # After a late clearance there is no penalty for failing to gather immediately.
    unclaimed = (1 - d["lastOwn"] - d["lastThem"]).clip(0, 1)
    follow = d["denied"] * (0.31 * d["lastOwn"] - 0.16 * unclaimed * (1 - d["lateClear"]))
    points = (
        net
        + follow
        + 0.24 * d["moving"] * time
        + 0.20 * last
        + chance
        + beaten
        + 0.15 * d["exit"]
        + 0.06 * d["denied"]
        + 0.14 * d["heldOff"] * d["lastOwn"]
        + 0.17 * push
        + 0.11 * d["crossed"]
        + 0.14 * d["stable"]
        - shot
        - 0.16 * d["crowded"]
        - 0.15 * d["wall"]
        - 0.13 * d["chips"]
        - effort
        + 3.0 * d["goal"]
    )
    return np.stack(
        [
            points / 1.8,
            net,
            d["own"],
            d["them"],
            d["direct"],
            d["clean"],
            d["denied"],
            d["sustained"],
            d["lateHit"],
            d["lateClear"],
            last,
            push,
            d["moving"],
            d["exit"],
            d["breakaway"],
            d["contact"],
            d["held"],
            d["goal"],
            effort,
        ],
        -1,
    )


def targets(y, score=values):
    grade = score(y)
    rows = grade[:, :-1].copy()
    rows[:, 0] = 0.5 * (grade[:, 0] + grade[:, -1])
    return rows - rows[:, :1]


def results(y, choices, check, names=NAMES, score=values):
    picked = np.asarray(choices)[check]
    if picked.ndim != 1 or not len(picked) or np.min(picked) < 0 or np.max(picked) >= hands.N:
        raise ValueError("Invalid choices")
    selected = y[check, picked]
    reference = y[check, 0]

    def sums(z):
        cols = {}
        seconds = set("own them moving exit breakaway turn shotDanger wall crowded reach".split())
        for i, name in enumerate(names):
            v = z[:, i]
            if name in seconds:
                v = v * z[:, NAMES.index("clock")] * 0.01
            cols[name] = round(float(v.sum(dtype="f8")), 5)
        return cols

    change = score(selected) - score(reference)
    delta = change[:, 1]
    return dict(
        n=len(picked),
        changed=int((picked != 0).sum()),
        counts=np.bincount(picked, minlength=hands.N).tolist(),
        better=int((delta > 0.045).sum()),
        worse=int((delta < -0.045).sum()),
        margin=float(delta.mean()),
        reward=float(change[:, 0].mean()),
        before=sums(reference),
        after=sums(selected),
    )


def passes(stats):
    a, b = stats["before"], stats["after"]
    return (
        stats["changed"] >= 10
        and stats["margin"] > 0.005
        and stats["reward"] > 0
        and b["goal"] >= a["goal"]
        and b["reversals"] <= a["reversals"] + max(1, stats["changed"] * 0.1)
        and (b["clean"] >= a["clean"] if a["clean"] >= 3 else b["own"] >= a["own"])
    )


def train(a):
    names = NAMES + (guard.EXTRA if a.protect else [])

    def score(z):
        return guard.hints(z, names) if a.protect else values(z)

    d, info = rating.practice(
        a.source,
        names,
        hands.ACTIONS,
        total=livehands.TOTAL,
        expected=(hands.N + 1, len(names)),
        preview=a.preview,
        extra=("choices", "step", "side"),
        horizon=hands.HORIZON,
    )
    y = d["scores"]
    ok = clean(y[:, :, : len(NAMES)], d["drift"])
    if a.protect:
        if list(info["models"][-2:]) != ["carrier", "protect"] or not np.all(d["x"][:, 1] > 0.53):
            raise ValueError("Invalid selection for a carry")
        ix = [names.index(k) for k in ("had", "kept25", "handExit", "rivalHit")]
        ok &= (y[:, 0, ix] == y[:, -1, ix]).all(1)
    y = y[ok]
    game = d["route"][ok, 0]
    check = game % 7 == 0
    if not check.any() or (~check).sum() < 35:
        raise ValueError("Insufficient trials")

    def t(v):
        return torch.as_tensor(v, device=a.device)

    info.update(
        noisy=int((~ok).sum()),
        fit=int((~check).sum()),
        held=int(check.sum()),
        different=int((np.ptp(y[:, :, 7] - y[:, :, 8], axis=1) > 0.18).sum()),
    )
    print(info, flush=True)
    labels = t(targets(y, score))
    output = {}
    win = False
    for name in STUDIES:
        state, keys = mask(d["x"][ok], d["choices"][ok], name)
        lesson = rating.Lesson(t(state), t(keys), labels, t(game), t(~check), a.seed)
        lesson.fit(a.count, a.steps)
        idx, _ = rating.choices(lesson.rate(), a.threshold, a.penalty)
        report = results(y, idx.cpu().numpy(), check, names, score)
        win = guard.passes(report) if a.protect else passes(report)
        output[name] = report
        print(
            name,
            win,
            report["changed"],
            round(report["margin"], 5),
            [
                (k, report["before"][k], report["after"][k])
                for k in (
                    ("kept25", "kept50", "handExit", "rivalStrip", "own", "them", "goal", "reversals")
                    if a.protect
                    else ("clean", "direct", "own", "them", "lateClear", "goal", "reversals")
                )
            ],
            flush=True,
        )
    cfg = dict(
        count=a.count,
        config=lesson.config,
        passed=bool(win),
        seed=a.seed,
        steps=a.steps,
        threshold=a.threshold,
        penalty=a.penalty,
        practice=info,
        actions=hands.ACTIONS.tolist(),
        duration=hands.LENGTH,
        horizon=hands.HORIZON,
    )
    if a.protect:
        cfg["protect"] = True
    with a.report.open("x") as f:
        json.dump(dict(cfg=cfg, report=output), f, allow_nan=False, indent=2)
    if win and not a.preview:
        with a.out.open("xb") as f:
            np.savez_compressed(
                f,
                **lesson.pack("swing"),
                swingcfg=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1"),
            )


def read(f, cfg):
    if (
        not cfg["passed"]
        or cfg["practice"]["partial"]
        or not np.array_equal(cfg["actions"], hands.ACTIONS)
        or cfg["duration"] != hands.LENGTH
        or cfg["horizon"] != hands.HORIZON
        or cfg["config"]["inputs"] != 123
        or cfg["config"]["options"] != 42
    ):
        raise ValueError("No qualifying motion test")
    pair, _ = flow.read(f, cfg["guide"])
    risk = intent.read(f, cfg["risk"])
    choice = rating.unpack(f, "swing", cfg)

    def move(x, keys):
        if cfg.get("protect", False) and not guard.active(x):
            return 0, 0.0
        idx, value = choice(x[None], keys[None])
        return int(idx.item()), float(value.item())

    return (*pair, risk), move


def equip(a):
    with np.load(a.base, allow_pickle=False) as f:
        data = dict(f)
    base = json.loads(data.pop("settings").tobytes())
    with np.load(a.skill, allow_pickle=False) as f:
        skill = dict(f)
    cfg = json.loads(skill.pop("swingcfg").tobytes())
    base_digest = run.digest(a.base)
    refs = cfg["practice"]["models"]
    if (
        refs[2] != base_digest
        or refs[4] != run.digest(a.guide)
        or refs[5] != run.digest(a.risk)
        or any(k in base for k in ("intent", "motionGuide", "swing"))
    ):
        raise ValueError("Use the prescribed parent")
    with np.load(a.guide, allow_pickle=False) as f:
        cfg["guide"] = json.loads(f["settings"].tobytes())["motionGuide"]
        attach = {k: f[k] for k in f if k.startswith(("arc.", "inv."))}
    with np.load(a.risk, allow_pickle=False) as f:
        cfg["risk"] = json.loads(f["meta"].tobytes())
        attach.update({k: f[k] for k in f if k.startswith(intent.PREFIX)})
    if (
        cfg["guide"]["base"] != base_digest
        or cfg["risk"]["reader"] != base_digest
        or set(data) & (set(skill) | set(attach))
    ):
        raise ValueError("Incompatible control")
    if not all(k.startswith("swing.") for k in skill):
        raise ValueError("Extra weights")
    data.update(attach)
    data.update(skill)
    cfg["file"] = run.digest(a.skill)
    base["swing"] = cfg
    read(data, cfg)
    with a.out.open("xb") as f:
        np.savez_compressed(
            f, settings=np.frombuffer(json.dumps(base, sort_keys=True).encode(), "u1"), **data
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    t = sub.add_parser("train")
    for k in ("source", "out", "report"):
        t.add_argument(k, type=Path)
    t.add_argument("--steps", type=int, default=530)
    t.add_argument("--count", type=int, default=9)
    t.add_argument("--seed", type=int, default=334109)
    t.add_argument("--threshold", type=float, default=0.044)
    t.add_argument("--penalty", type=float, default=0.48)
    t.add_argument("--preview", action="store_true")
    t.add_argument("--protect", action="store_true")
    t.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    t.set_defaults(fn=train)
    e = sub.add_parser("equip")
    for k in ("base", "guide", "risk", "skill", "out"):
        e.add_argument(k, type=Path)
    e.set_defaults(fn=equip)
    torch.set_num_threads(1)
    a = p.parse_args()
    a.fn(a)
