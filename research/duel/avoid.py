"""Learn a turn against an actual change of pursuit. No future feet or true labels at inference."""

from pathlib import Path
import argparse
import json
import numpy as np
import torch
from . import coast, escape, rating, run, stride, turns

STUDIES = ("old", "new", "both")


def project(x, skate, defense=False):
    """Compare a loaded stride against our current course. Projection is an input, never the grade."""
    if x.ndim != 2 or x.shape[1] != 141:
        raise ValueError("Unexpected approach features")
    # Separation.inputs: body velocity 13:15, stamina and boost 84:87,
    # short turn 101:103, arena 88:101, delayed rival 107:113.
    n = len(x)
    options = torch.as_tensor(escape.ACTIONS, device=x.device)[None].expand(n, -1, -1).clone()
    base = x[:, 125:130]
    options[:, 0] = base
    a = x[:, 13:15] * 8
    omega = x[:, 101:103].mean(-1)
    z = torch.zeros_like(omega)
    initial = torch.stack([z, z, z, a[:, 0], a[:, 1], omega, x[:, 84], x[:, 85], x[:, 86]], 1)
    state = initial[:, None].expand(-1, turns.N, -1)
    u = options[:, :, None, :].expand(-1, -1, 4, -1)
    state = coast.move(skate, state, u)
    other = x[:, None, 107:109] * 5
    tip = x[:, None, 109:111] * 4 + x[:, None, 0:2]
    away = x[:, None, 15:17] * 8
    wall = x[:, None, 96:98]
    goal = x[:, None, 92:94] if defense else x[:, None, 90:92]
    pu = x[:, None, 0:2]

    def length(v):
        return torch.linalg.vector_norm(v, dim=-1, keepdim=True)

    def dot(u, v):
        return (u * v).sum(-1, keepdim=True)

    def cross(u, v):
        return u[..., 0:1] * v[..., 1:2] - u[..., 1:2] * v[..., 0:1]

    def unit(v):
        return v / length(v).clamp_min(0.12)

    def relative(s, dt):
        pos = s[:, :, :2]
        sin = s[:, :, 2].sin()
        cos = s[:, :, 2].cos()
        look = torch.stack([sin, cos], -1)
        speed = coast.rot(sin, cos, s[:, :, 3:5])
        body = other + dt * away - pos
        if defense:
            # The next reach is uncertain. Compare a coasting puck and
            # carrier with our own moving blade, not a puck on our stick.
            blade = x[:, None, 2:4]
            carry = pos + coast.rot(sin, cos, blade.expand_as(pos))
            danger = pu + dt * (0.65 * away + 0.35 * x[:, None, 11:13] * 8) - carry
        else:
            carry = pos + coast.rot(sin, cos, pu.expand_as(pos))
            danger = tip + dt * away - carry
        dv = speed - away
        when = (dot(body, dv) / (dot(dv, dv) + 0.1)).clamp(0, 0.45)
        gap = body - when * dv
        return torch.cat(
            [
                pos / 4,
                s[:, :, 2:6],
                body / 4,
                danger / 4,
                length(body) / 5,
                length(danger) / 5,
                dot(unit(body), look),
                cross(unit(body), look),
                dot(unit(danger), look),
                cross(unit(danger), look),
                dot(unit(speed), goal),
                dot(unit(speed), wall),
                dot(pos, goal),
                x[:, None, 99:100] * 10 - dot(pos, wall),
                dot(carry - pos, unit(body)),
                gap / 3,
                length(gap) / 3,
                when,
            ],
            -1,
        )

    now = relative(state, coast.DT)
    # The second stride is only a look-ahead with the skater facing forward.
    follow = torch.zeros_like(u)
    follow[:, :, :, 1] = 1.0
    follow[:, :, :, 2] = u[:, :, :, 2]
    later = relative(coast.move(skate, state, follow), coast.DT * 2.0)
    dont = torch.zeros_like(options[:, :, :1])
    dont[:, 0] = 1
    key = torch.cat(
        [dont, options, options - base[:, None], now, now - now[:, :1], later, later - later[:, :1]], -1
    )
    state = torch.cat([x[:, :27], x[:, 55:59], x[:, 63:67], x[:, 83:]], -1)
    return state, key.clamp(-10, 10)


def targets(y):
    """Change versus the two no-intervention runs, per opponent policy."""
    z = y[:, :-1].copy()
    z[:, 0] = 0.5 * (z[:, 0] + y[:, -1])
    f = {name: z[..., i] for i, name in enumerate(turns.FIELDS)}
    # Control, progress and actual exits. Do not pay for holding a slow
    # puck against the boards or carrying the puck away from all threats.
    margin = (f["own"] - f["them"]) * f["duration"] / 100.0
    forward = np.clip(f["progress"] / 6.0, -1.0, 1.0)
    value = (
        0.96 * margin
        + 0.65 * f["escape"]
        - 0.64 * f["taken"]
        - 0.32 * f["lost"]
        + 0.40 * f["skating"]
        + 0.36 * f["attack"]
        + 0.29 * forward
        + 0.26 * f["lastOwn"]
        - 0.22 * f["lastThem"]
        - 0.27 * f["pushed"]
        - 0.24 * f["crowded"]
        - 0.30 * f["stalled"]
        - 0.24 * f["wall"]
        + 0.12 * f["shot"]
        + 4.0 * f["goal"]
    )
    t = np.stack(
        [
            value / 2,
            margin,
            f["escape"],
            f["taken"],
            f["skating"],
            f["attack"],
            f["lost"],
            f["pushed"],
            forward,
            f["pressureMoves"],
            f["goal"],
            f["lastOwn"],
        ],
        -1,
    )
    return t - t[:, :1]


def results(y, choice, check):
    """Report outcomes for all eligible starts, in both defensive continuations."""
    p = choice[check]
    # Keep the first control for counting events. Average only the training labels.
    base = y[check, 0]
    alt = y[check, p]
    field = turns.FIELDS.index

    def margin(z):
        return (z[..., field("own")] - z[..., field("them")]) * z[..., field("duration")] / 100

    change = margin(alt) - margin(base)
    report = dict(
        n=len(p), changed=int((p != 0).sum()), counts=np.bincount(p, minlength=turns.N).tolist()
    )
    for i, k in enumerate(("old", "new")):
        values = {}
        for name in turns.FIELDS:
            b, r = base[:, i, field(name)], alt[:, i, field(name)]
            if name in (
                "own",
                "them",
                "moving",
                "skating",
                "pressureMoves",
                "pushed",
                "wall",
                "stalled",
            ):
                b = b * base[:, i, field("duration")] / 100.0
                r = r * alt[:, i, field("duration")] / 100.0
            values[name] = [round(float(d.sum(dtype=np.float64)), 5) for d in (b, r)]
        report[k] = dict(
            margin=round(float(change[:, i].mean()), 6),
            better=int((change[:, i] > 0.045).sum()),
            worse=int((change[:, i] < -0.045).sum()),
            **values,
        )
    return report


def qualifies(r):
    z = r["new"]
    return (
        r["changed"] >= 6
        and z["margin"] > 0
        and z["taken"][1] <= z["taken"][0]
        and z["escape"][1] >= z["escape"][0]
        and z["goal"][1] >= z["goal"][0]
        and z["skating"][1] >= z["skating"][0]
    )


def train(a):
    defense = getattr(a, "rush", False)
    if defense:
        from . import stridechoice

        fields = stridechoice.FIELDS
        n = 1852
        shape = (turns.N + 1, len(fields))
    else:
        fields = turns.FIELDS
        n = 2100
        shape = (turns.N + 1, 2, len(fields))
    rows, info = rating.practice(
        a.source,
        fields,
        escape.ACTIONS,
        total=n,
        expected=shape,
        preview=a.preview,
        horizon=escape.HORIZON,
    )
    y = rows["scores"]
    good = rows["drift"] <= 0.20
    for name in ("own", "them", "goal"):
        v = y[..., fields.index(name)]
        error = abs(v[:, 0] - v[:, -1]).reshape(len(v), -1)
        good &= error.max(1) <= (0.0 if name == "goal" else 0.08)
    if defense:
        if info["models"][2] != info["models"][3]:
            raise ValueError("Different training players")
        for k in ("direct", "clean"):
            good &= y[:, 0, fields.index(k)] == y[:, -1, fields.index(k)]
    game = rows["route"][good, 0]
    check = game % 7 == 0
    y = y[good]
    if not check.any() or (~check).sum() < 20:
        raise ValueError("Need both splits")
    info.update(
        noisy=int((~good).sum()),
        fit=int((~check).sum()),
        held=int(check.sum()),
        different=(
            int((np.ptp(y[:, :, 7] - y[:, :, 8], axis=1) > 0.18).sum())
            if defense
            else int((y[:, :-1, 1, -2].max(1) > 0).sum())
        ),
    )
    print(info, flush=True)
    labels = stridechoice.targets(y) if defense else targets(y)
    skate = stride.read(a.stride, a.device)

    def cast(x):
        return torch.as_tensor(x, device=a.device)

    with torch.no_grad():
        x, key = project(cast(rows["x"][good]), skate, defense)
    outcomes = {}
    passed = []
    store = {}
    for j, name in enumerate(("rush",) if defense else STUDIES):
        # Same data, seeds, geometry and control options in every fit.
        q = labels if defense else (labels[:, :, j] if j < 2 else labels.mean(2))
        learn = rating.Lesson(x, key, cast(q), cast(game), cast(~check), a.seed)
        learn.fit(a.count, a.steps)
        action, _ = rating.choices(learn.rate(), a.threshold, a.penalty)
        report = stridechoice.results if defense else results
        r = report(y, action.cpu().numpy(), check)
        outcomes[name] = r
        print(
            name,
            r["n"],
            r["changed"],
            (
                r
                if defense
                else [(v["margin"], v["escape"], v["taken"], v["skating"]) for v in (r["old"], r["new"])]
            ),
            flush=True,
        )
        if name != "old" and (stridechoice.qualifies(r) if defense else qualifies(r)):
            passed.append(name)
            if not store:
                store = learn.pack("avoid")
    label = passed[0] if passed else None
    config = dict(
        config=learn.config,
        count=a.count,
        steps=a.steps,
        threshold=a.threshold,
        penalty=a.penalty,
        lesson=info,
        seed=a.seed,
        qualified=passed,
        selected=label,
        stride=run.digest(a.stride),
        horizon=escape.HORIZON,
        action=escape.ACTIONS.tolist(),
        frames=escape.LENGTH,
    )
    with a.report.open("x") as f:
        json.dump(dict(config=config, outcomes=outcomes), f, allow_nan=False, indent=2)
    if label and not a.preview:
        with np.load(a.stride, allow_pickle=False) as f:
            store.update({"avoid.stride." + k: f[k] for k in f})
        store["avoidcfg"] = np.frombuffer(json.dumps(config, sort_keys=True).encode(), "u1")
        with a.out.open("xb") as f:
            np.savez_compressed(f, **store)
    print("Suitable for development", label)


def read(f, cfg, defense=False):
    if (
        cfg["lesson"]["partial"]
        or cfg["selected"] not in (("rush",) if defense else ("new", "both"))
        or cfg["selected"] not in cfg["qualified"]
        or cfg["horizon"] != escape.HORIZON
        or cfg["frames"] != escape.LENGTH
        or not np.array_equal(cfg["action"], escape.ACTIONS)
    ):
        raise ValueError("No qualifying comparison")
    choose = rating.unpack(f, "avoid", cfg)
    spec = json.loads(f["avoid.stride.spec"].tobytes())
    if spec["frames"] != stride.STRIDE:
        raise ValueError("Wrong length of stride")
    skate = stride.Stride(**spec["cfg"])
    skate.load_state_dict({k: torch.from_numpy(f["avoid.stride." + k]) for k in skate.state_dict()})
    skate.eval()

    @torch.inference_mode()
    def decide(x):
        z, k = project(torch.from_numpy(x[None]), skate, defense)
        key, quality = choose(z.numpy(), k.numpy())
        return int(key.item()), float(quality.item())

    return decide


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "stride", "out", "report"):
        p.add_argument(field, type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--count", type=int, default=9)
    p.add_argument("--steps", type=int, default=545)
    p.add_argument("--threshold", type=float, default=0.055)
    p.add_argument("--penalty", type=float, default=0.52)
    p.add_argument("--seed", type=int, default=913656)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--rush", action="store_true")
    torch.set_num_threads(1)
    train(p.parse_args())
