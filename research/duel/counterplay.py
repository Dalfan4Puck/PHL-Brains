"""Learn which check works, then learn how to protect against the learned check.

For each training position the two local views are paired only to label
the response. A deployed policy consumes a single view. G%7 games are
reserved for diagnostics and do not enter any optimizer or normalization.
"""

from pathlib import Path
import argparse
import io
import json
import numpy as np
import torch

from . import duet, melee, rating, run, scrimmage

N = melee.N
OUT = scrimmage.FIELDS_OUT


def features(raw, role):
    """Handed inputs, augmented with geometrical consequences of each candidate."""
    if raw.ndim != 2 or raw.shape[1] != 184:
        raise ValueError("Expected an individual read")
    n = len(raw)
    # The first part of Contest.features describes the contested blades,
    # their approach and the normal requests. scene() supplies the pose.
    state = np.column_stack(
        [
            np.asarray(role) == 1,
            raw[:, :43],
            raw[:, 43:54],
            raw[:, 56:64],
            raw[:, 70:86],
            raw[:, 112:123],
        ]
    ).astype("f")
    side = duet.ACTIONS[None, :, 1]
    angle = duet.ACTIONS[None, :, 0]
    base = raw[:, 31:32]
    chosen = np.where(angle == 0, raw[:, 39:40], (angle + base).clip(-92.5, 92.5))
    delta = np.deg2rad(chosen - base)
    u = raw[:, 79:80] + 0.5
    v = raw[:, 80:81] - 0.30
    dx = (np.cos(delta) - 1) * u + np.sin(delta) * v
    dz = (np.cos(delta) - 1) * v - np.sin(delta) * u
    foot = np.where(side != 0, side, raw[:, 32:33])
    x = raw[:, 0:1]
    z = raw[:, 1:2]
    # A rough sweep relative to the puck. This cue cannot move a blade
    # in the simulator. The labels come from native interactions.
    fast = x + dx * 0.70 + 0.035 * foot - raw[:, 12:13] * 0.09
    high = z + dz * 0.70 - raw[:, 13:14] * 0.09
    goal = fast - raw[:, 4:5]
    cross = high - raw[:, 5:6]
    grid = np.broadcast_arrays(
        angle,
        abs(angle),
        side,
        abs(side),
        chosen,
        delta,
        dx,
        dz,
        foot,
        foot - raw[:, 32:33],
        chosen - raw[:, 39:40],
        abs(chosen - raw[:, 39:40]),
        fast,
        high,
        np.hypot(fast, high),
        goal,
        cross,
        np.hypot(goal, cross),
        side * raw[:, 6:7],
        side * raw[:, 4:5],
        dx * raw[:, 2:3],
        dx * x,
        np.eye(N, dtype="f")[0][None, :],
        np.zeros((n, 1), "f"),
    )
    return state, np.stack(grid[:-1], axis=-1).astype("f")


def targets(y):
    """Score each option conditional on a fixed response in the other seat."""
    a = y[:, :-1].copy().reshape(-1, N, N, 2, len(OUT))
    a[:, 0, 0] = (y[:, 0] + y[:, -1]) / 2
    # shape: play, observed role, own choice, rival choice, outcome
    z = np.stack([a[:, :, :, 0], a[:, :, :, 1].swapaxes(1, 2)], 1)
    other = z[:, ::-1].swapaxes(2, 3)

    def q(k):
        return z[..., OUT.index(k)]

    def opp(k):
        return other[..., OUT.index(k)]

    seconds = q("clock") / 100
    own = q("own") * seconds
    enemy = q("them") * seconds
    margin = own - enemy
    held = q("held") - opp("held")
    won = q("clean") - opp("clean")
    late = q("emergency") + q("lateClear") - opp("emergency") - opp("lateClear")
    risk = q("breakaway") + 0.4 * q("shotDanger")
    speed = q("moving") - opp("moving")
    # Credit a push only once. A goal against outweighs the entire
    # second of control. Escaping under pressure needs speed as well.
    score = (
        margin
        + 0.12 * held
        + 0.22 * won
        + 0.12 * late
        + 0.09 * speed
        - 0.12 * risk
        + 0.06 * (q("exit") - opp("exit"))
        - 0.055 * q("chips")
        - 0.07 * q("crowded")
        - 0.07 * q("wall")
        + 0.04 * q("direct")
        + 2.4 * q("goal")
    )
    ans = np.stack([score, margin, own, enemy, held, won, late, speed, q("exit"), q("direct"), risk], -1)
    return z, (ans - ans[:, :, :1]).astype("f")


def first_moves(x, k, games, train, rewards, options):
    """Predict first-pass actions out of fold by source game, including both seats."""

    def flat(t):
        return t.flatten(0, 1)

    reply = torch.zeros_like(games)
    config = None
    nets = None
    for fold in range(5):
        # Use a split independent of the eventual practice diagnostic.
        fitting = train if fold == 4 else (train & ((games // 2 + games) % 4 != fold))
        testing = ~train if fold == 4 else train & ~fitting
        if not testing.any():
            continue
        book = rating.Lesson(
            flat(x),
            flat(k),
            flat(rewards[:, :, :, 0]),
            flat(games),
            flat(fitting),
            options.seed + 19 * fold,
        )
        book.fit(options.count if fold == 4 else max(3, options.count // 2), options.steps)
        choice, _ = rating.choices(book.rate(), options.threshold, options.penalty)
        acts = choice.reshape_as(games)
        reply[testing] = acts[testing]
        if fold == 4:
            config = book.config
            nets = book
    if config is None:
        raise ValueError("No held diagnostic games")
    return reply, nets


def against(y, reply):
    """Distil best responses to a mix of the parent, a learning rival and alternatives."""
    rival = reply.flip(1)
    index = rival[:, :, None, None, None].expand(-1, -1, N, 1, y.shape[-1])
    response = y.gather(3, index).squeeze(3)
    return 0.30 * y[:, :, :, 0] + 0.56 * response + 0.14 * y.mean(3)


def score(y, action, rival, selection):
    """Evaluate the actual recorded cell. Keep the opposing choice fixed."""
    a = y[selection]
    p = action[selection]
    q = rival[selection]
    row = np.arange(len(p))
    ref = a[row, 0, q]
    alt = a[row, p, q]

    def field(k):
        return OUT.index(k)

    def time(m):
        return (m[:, field("own")] - m[:, field("them")]) * m[:, field("clock")] / 100

    delta = time(alt) - time(ref)

    def improvement(k):
        i = field(k)
        return round(float((alt[:, i] - ref[:, i]).sum()), 4)

    return dict(
        n=len(p),
        changed=int((p > 0).sum()),
        rivalChanged=int((q > 0).sum()),
        margin=round(float(delta.mean()), 5),
        before=round(float(time(ref).mean()), 5),
        after=round(float(time(alt).mean()), 5),
        wins=int((delta > 0.045).sum()),
        losses=int((delta < -0.045).sum()),
        counts=np.bincount(p, minlength=N).tolist(),
        **{
            v: improvement(v)
            for v in (
                "held",
                "clean",
                "direct",
                "lateClear",
                "emergency",
                "goal",
                "moving",
                "own",
                "them",
                "chips",
                "crowded",
                "wall",
            )
        },
    )


def diagnostic(y, action, other, check):
    p = {}
    for s, role in enumerate(("carrier", "defender")):
        result = {}
        for name, rival in (("original", np.zeros_like(other)), ("challenger", other)):
            result[name] = score(y[:, s], action[:, s], rival[:, 1 - s], check)
        p[role] = result
    return p


def eligible(role, result):
    return all(
        m["changed"] >= 3
        and m["margin"] > 0
        and m["goal"] >= 0
        and (role != "defender" or m["clean"] >= 0)
        for m in result.values()
    )


def learn(a):
    raw, meta = rating.practice(
        a.source, OUT, duet.ACTIONS, total=1336, expected=(N * N + 1, 2, len(OUT)), preview=a.preview
    )
    y = raw["scores"]
    good = np.max(abs(y[:, 0, :, 7] - y[:, -1, :, 7]), axis=1) <= 0.08
    good &= np.all(y[:, 0, :, 17] == y[:, -1, :, 17], axis=1)
    games = raw["route"][good, 0]
    check = games % 7 == 0
    if not check.any() or (~check).sum() < 20:
        raise ValueError("Need more practice games")
    meta.update(discarded=int((~good).sum()), fit=int((~check).sum()), check=int(check.sum()))
    print(meta, flush=True)
    y, labels = targets(y[good])
    local = raw["x"][good]
    state, keys = features(local.reshape(-1, local.shape[-1]), np.tile([1, 2], len(y)))

    def cast(value):
        return torch.as_tensor(value, device=a.device)

    x = cast(state).reshape(len(y), 2, -1)
    k = cast(keys).reshape(len(y), 2, N, -1)
    game = cast(np.repeat(games[:, None], 2, axis=1))
    train = game % 7 != 0
    replies, neutral = first_moves(x, k, game, train, cast(labels), a)
    response = against(cast(labels), replies)
    rival = replies.cpu().numpy()
    challenger = rating.Lesson(
        x.flatten(0, 1),
        k.flatten(0, 1),
        response.flatten(0, 1),
        game.flatten(),
        train.flatten(),
        a.seed + 19 * 4,
    ).fit(a.count, a.steps)
    selected, _ = rating.choices(challenger.rate(), a.threshold, a.penalty)
    selected = selected.reshape(-1, 2).cpu().numpy()
    result = dict(
        original=diagnostic(y, rival, rival, check), adaptive=diagnostic(y, selected, rival, check)
    )
    picked = {}
    for role in ("carrier", "defender"):
        for mode, rows in result.items():
            print(
                role,
                mode,
                [
                    (v["n"], v["changed"], v["margin"], v["clean"], v["wins"], v["losses"])
                    for v in rows[role].values()
                ],
                flush=True,
            )
        candidates = [m for m, r in result.items() if eligible(role, r[role])]
        picked[role] = max(
            candidates, key=lambda m: result[m][role]["challenger"]["margin"], default=None
        )
    cfg = dict(
        lesson=meta,
        count=a.count,
        seed=a.seed,
        steps=a.steps,
        threshold=a.threshold,
        penalty=a.penalty,
        config=challenger.config,
        picked=picked,
    )
    print("Passed short practice", picked, flush=True)
    with a.report.open("x", encoding="utf8") as f:
        json.dump(dict(config=cfg, checks=result), f, allow_nan=False, indent=2)
    if a.preview or not any(picked.values()):
        return
    data = {}
    for name, lesson in (("original", neutral), ("adaptive", challenger)):
        if name in picked.values():
            data.update(lesson.pack("reply." + name))
    with a.dest.open("xb") as f:
        np.savez_compressed(
            f, replycfg=np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1"), **data
        )


def read(f, cfg):
    named = cfg["picked"]
    nets = {key: rating.unpack(f, "reply." + key, cfg) for key in set(named.values()) if key}

    def choose(role, x):
        key = named["carrier" if role == 1 else "defender"]
        if not key:
            return 0, 0.0
        ix, v = nets[key](*features(x[None], np.array([role])))
        return int(ix.item()), float(v.item())

    return choose


def equip(a):
    from . import actor

    with np.load(a.parent, allow_pickle=False) as f:
        data = dict(f)
    cfg = json.loads(data["settings"].tobytes())
    if "duet" in cfg or not cfg.get("observer", {}).get("sticks"):
        raise ValueError("Need the original two-blade reader")
    with np.load(a.value, allow_pickle=False) as f:
        spec = json.loads(f["replycfg"].tobytes())
        if spec["lesson"]["partial"] or spec["lesson"]["models"][2] != run.digest(a.parent):
            raise ValueError("Wrong parent or unfinished lessons")
        if a.only != "both":
            if not spec["picked"][a.only]:
                raise ValueError("The chosen role did not pass")
            spec["picked"]["defender" if a.only == "carrier" else "carrier"] = None
        data.update({k: f[k] for k in f if k.startswith("reply.")})
    cfg["duet"] = spec
    data["settings"] = np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1")
    z = io.BytesIO()
    np.savez_compressed(z, **data)
    z.seek(0)
    actor.load(z)
    with a.dest.open("xb") as f:
        f.write(z.getvalue())
    print(run.digest(a.dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(required=True)
    q = sp.add_parser("learn")
    for name in ("source", "dest", "report"):
        q.add_argument(name, type=Path)
    q.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    q.add_argument("--count", type=int, default=9)
    q.add_argument("--steps", type=int, default=210)
    q.add_argument("--seed", type=int, default=552831)
    q.add_argument("--penalty", type=float, default=0.65)
    q.add_argument("--threshold", type=float, default=0.06)
    q.add_argument("--preview", action="store_true")
    q.set_defaults(fn=learn)
    b = sp.add_parser("equip")
    for name in ("parent", "value", "dest"):
        b.add_argument(name, type=Path)
    b.add_argument("--only", choices=["both", "carrier", "defender"], default="both")
    b.set_defaults(fn=equip)
    arg = p.parse_args()
    torch.set_num_threads(1)
    arg.fn(arg)
