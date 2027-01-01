"""Choose the defensive line using the net outcome of taking it, then repeat against the other carrier."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch
from . import anglepractice, angles, rating, recount, run

FIELDS = anglepractice.FIELDS
COUNT, STEPS, PENALTY, COST = 8, 500, 0.55, 0.018
SEED = 672934


def rows(path, ordinary, preview=False):
    data, meta = rating.practice(
        path,
        FIELDS,
        angles.OPTIONS,
        total=anglepractice.TOTAL,
        expected=(len(angles.OPTIONS) + 1, len(FIELDS)),
        preview=preview,
        horizon=angles.HORIZON,
    )
    y = data["scores"]
    stamp = meta["models"]
    if len(stamp) != 7 or stamp[:6] != [
        run.NIGHT3,
        run.SIX,
        recount.SWITCH,
        recount.SWITCH if ordinary else recount.EVADE,
        recount.ANTICIPATE,
        recount.ANGLECUT,
    ]:
        raise ValueError("Mismatched opponents")
    good = (
        (data["drift"] <= 0.20)
        & (np.max(abs(y[:, 0, 7:9] - y[:, -1, 7:9]), axis=1) <= 0.08)
        & (y[:, 0, 17] == y[:, -1, 17])
    )
    valid = good & (data["route"][:, 0] % 7 != 0)
    if preview:
        good = valid
    q = {k: v[good] for k, v in data.items()}
    train = q["route"][:, 0] % 7 != 0
    if len(q["x"]) < 8 or (
        not preview and (not (~train).any() or len(np.unique(q["route"][train, 0])) != 30)
    ):
        raise ValueError("Missing practice games")
    meta.update(accepted=int(good.sum()), fitting=int(train.sum()), held=int((~train).sum()))
    return q, meta, train


def features(state):
    if state.ndim != 2 or state.shape[1] != 197:
        raise ValueError("Unknown information")
    options = state[:, -16:].reshape(len(state), 2, 8)
    keys = torch.cat([torch.zeros_like(options[:, :1]), options], 1)
    identity = torch.eye(3, dtype=state.dtype, device=state.device)[None].expand(len(state), -1, -1)
    return torch.cat([identity, keys], -1)


def targets(y, changes):
    q = {f: y[..., i] for i, f in enumerate(FIELDS)}
    clock = q["clock"] * 0.01
    margin = (q["own"] - q["them"]) * clock
    moving = q["carving"] * 0.01
    danger = clock * q["breakaway"]
    imminent = clock * q["turn"]
    won = q["clean"]
    stop = q["emergency"] + q["lateClear"]
    end = q["lastOwn"] - q["lastThem"]
    net = q["goal"]
    # A mere delay, recovery or goal cannot be awarded twice as a separate clear.
    secure = q["wonAfterLate"] + q["clearAfterLate"]
    utility = (
        margin
        + 0.30 * moving
        + 0.27 * end
        - 0.58 * danger
        - 0.19 * imminent
        + 0.49 * won
        + 0.42 * np.minimum(stop, 1)
        + 0.23 * secure
        - 0.038 * q["jerks"]
        + 4.0 * net
    )
    absolute = np.stack(
        (
            utility,
            margin,
            moving,
            danger,
            imminent,
            won,
            np.minimum(stop, 1),
            secure,
            q["direct"],
            q["jerks"] * 0.12,
            end,
            net,
        ),
        -1,
    )
    value = absolute[:, :-1] - 0.5 * (absolute[:, :1] + absolute[:, -1:])
    # If the two policy heads never sent different inputs there was no treatment.
    # Only suppress these labels during fitting. Keep every outcome in evaluation.
    return np.where(changes[:, :-1, None] > 0, value, 0.0).astype("f")


def totals(values):
    q = {f: values[:, i] for i, f in enumerate(FIELDS)}
    clock = q["clock"] * 0.01
    out = {
        f: int(q[f].sum())
        for f in (
            "clean",
            "direct",
            "lateHit",
            "emergency",
            "lateClear",
            "wonAfterLate",
            "clearAfterLate",
            "carving",
            "jerks",
            "held",
        )
    }
    for name in ("own", "them", "breakaway", "turn", "wall", "crowded"):
        out[name] = int(np.rint((clock * q[name]).sum(dtype=np.float64) * 100.0))
    out.update(
        margin=out["own"] - out["them"],
        stops=int(np.maximum(q["emergency"], q["lateClear"]).sum()),
        gf=int((q["goal"] > 0).sum()),
        ga=int((q["goal"] < 0).sum()),
    )
    return out


def assess(data, choice, held):
    y = data["scores"][held]
    p = choice[held]
    before, repeat = [totals(y[:, i]) for i in [0, -1]]
    actual = totals(y[np.arange(len(y)), p])
    changes = data["changes"][held][np.arange(len(y)), p]
    own = int((changes > 0).sum())

    def passes(base):
        return (
            actual["margin"] > base["margin"]
            and actual["carving"] >= base["carving"]
            and actual["clean"] >= base["clean"]
            and actual["stops"] >= base["stops"]
            and actual["jerks"] <= base["jerks"]
            and actual["ga"] <= base["ga"]
        )

    return dict(
        n=len(y),
        choices=np.bincount(p, minlength=3).tolist(),
        changed=own,
        before=before,
        repeat=repeat,
        actual=actual,
        passed=own >= 10 and passes(before) and passes(repeat),
    )


def train(a):
    torch.set_num_threads(1)
    lessons = {}
    for name, ordinary in (("evade", False), ("regular", True)):
        data, meta, train = rows(getattr(a, name), ordinary, a.preview)
        x = torch.as_tensor(data["x"], device=a.device)
        inputs = features(x)
        lessons[name] = (data, meta, train, x, inputs)
        print(
            name,
            meta["attempts"],
            meta["used"],
            meta["accepted"],
            meta["fitting"],
            meta["held"],
            flush=True,
        )
    if (
        lessons["evade"][1]["models"][-1] != lessons["regular"][1]["models"][-1]
        or lessons["evade"][1]["seed"] != lessons["regular"][1]["seed"]
    ):
        raise ValueError("Different sources")
    pack = {}
    output = {}
    for name, (data, meta, fitting, x, k) in lessons.items():

        def dev(t):
            return torch.as_tensor(t, device=a.device)

        y = targets(data["scores"], data["changes"])
        lesson = rating.Lesson(x, k, dev(y), dev(data["route"][:, 0]), dev(fitting), SEED)
        count, steps = (2, 10) if a.preview else (COUNT, STEPS)
        lesson.fit(count, steps)
        reports = {}
        for other, (group, _, fit, states, keys) in lessons.items():
            xm, xs, km, ks = lesson.stats
            with torch.inference_mode():
                scores = rating.estimate(
                    lesson.nets, rating.apply(states, xm, xs), rating.apply(keys, km, ks)
                )
                choice, _ = rating.choices(scores, COST, PENALTY)
            result = assess(group, choice.cpu().numpy(), fit if a.preview else ~fit)
            reports[other] = result
            print(
                name,
                other,
                result["n"],
                result["changed"],
                result["passed"],
                [result[r]["margin"] for r in ("before", "actual", "repeat")],
                flush=True,
            )
        output[name] = dict(meta=meta, reports=reports)
        if name == "evade":
            pack = lesson.pack("angle")
            cfg = dict(
                config=lesson.config,
                count=count,
                steps=steps,
                penalty=PENALTY,
                threshold=COST,
                source=meta,
            )
    allowed = not a.preview and output["evade"]["reports"]["evade"]["passed"]
    output["saved"] = allowed
    if not a.preview:
        # Compare the two estimates on precisely the same held, evasive carries.
        output["extraTicks"] = (
            output["evade"]["reports"]["evade"]["actual"]["margin"]
            - output["regular"]["reports"]["evade"]["actual"]["margin"]
        )
    if allowed:
        cfg["passed"] = True
        pack["anglecfg"] = np.frombuffer(json.dumps(cfg, sort_keys=True).encode(), "u1")
        with a.dest.open("xb") as f:
            np.savez_compressed(f, **pack)
    with a.json.open("x", encoding="utf8") as f:
        json.dump(output, f, indent=2, allow_nan=False)
        f.write("\n")


def read(f, cfg):
    spec = cfg["model"]
    if (
        not spec["passed"]
        or spec["source"]["partial"]
        or spec["source"]["models"][2:6]
        != [recount.SWITCH, recount.EVADE, recount.ANTICIPATE, recount.ANGLECUT]
    ):
        raise ValueError("Need a completed paired study")
    from . import contain, steering

    carrier, mark = steering.read(f, cfg["human"])
    if carrier is not None or mark is None or mark.inside:
        raise ValueError("Wrong turn forecast")
    route = contain.read(f, cfg["lane"])
    choose = rating.unpack(f, "angle", spec)

    def pick(x):
        q = x[None]
        options = features(torch.from_numpy(q)).numpy()
        act, value = choose(q, options)
        return int(act[0]), float(value[0])

    return mark, route, pick


def equip(a):
    from . import actor

    if any(
        run.digest(path) != digest
        for path, digest in (
            (a.base, recount.SWITCH),
            (a.human, recount.ANTICIPATE),
            (a.lane, recount.ANGLECUT),
        )
    ):
        raise ValueError("Inconsistent parents")
    with np.load(a.base, allow_pickle=False) as f:
        data = dict(f)
    info = json.loads(data["settings"].tobytes())
    cfg = {}
    for path, key, field, prefix in (
        (a.human, "human", "steering", "mark"),
        (a.lane, "lane", "lane", "lane."),
    ):
        with np.load(path, allow_pickle=False) as f:
            cfg[key] = json.loads(f["settings"].tobytes())[field]
            for k in f:
                if k.startswith(prefix):
                    if k in data:
                        raise ValueError("Duplicate network")
                    data[k] = f[k]
    with np.load(a.model, allow_pickle=False) as f:
        cfg["model"] = json.loads(f["anglecfg"].tobytes())
        data.update({k: f[k] for k in f if k.startswith("angle.")})
    info["angles"] = cfg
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
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    for k in ("evade", "regular", "json", "dest"):
        t.add_argument(k, type=Path)
    t.add_argument("--preview", action="store_true")
    t.add_argument("--device", default="cpu")
    e = sub.add_parser("equip")
    for k in ("base", "human", "lane", "model", "dest"):
        e.add_argument(k, type=Path)
    a = p.parse_args()
    if a.command == "train":
        train(a)
    else:
        equip(a)
