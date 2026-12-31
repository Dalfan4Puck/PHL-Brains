"""Forecast who takes control next. The labels end at the edge of each actual practice."""

import argparse
import json
from pathlib import Path
import numpy as np
from . import lead, pool

HORIZON = 86
FIELDS = (
    "deny",
    "claim",
    "ours",
    "theirs",
    "win",
    "lose",
    "rush",
    "poke",
    "lost",
    "scramble",
    "take",
    "give",
)
PROBES = ("reader", "space", "lead")
READER = 9


def features(o, a, b, now, old, past):
    """Current local view, one decision earlier and three decisions earlier. No contact history."""

    def norm(v):
        return np.linalg.norm(v, axis=-1, keepdims=True)

    def unit(v):
        return v / norm(v).clip(0.1)

    def dot(x, y):
        return (x * y).sum(-1, keepdims=True)

    def local(x):
        p = x[..., 15:17]
        me = x[..., 24:26] - p
        enemy = x[..., 86:88] + 0.1 * x[..., 84:86] - p
        return me, enemy

    mine, other = local(o)
    prior, delayed = local(a)
    before, lag = local(b)
    direction = o[..., 30:32]
    body = o[..., 80:82] + 0.1 * o[..., 84:86]
    rival = o[..., 84:86]
    puck = o[..., 19:21]
    me = o[..., 3:5]
    blade = o[..., 27:29]
    side = o[..., 10:11]
    mirror = np.concatenate([side, np.ones_like(side)], -1)
    vectors = [
        mine,
        other,
        body,
        o[..., 15:17],
        me,
        puck,
        rival,
        blade,
        mine - before,
        other - lag,
        puck - me,
        blade - puck,
        rival - puck,
        rival - me,
    ]
    dynamics = [
        norm(mine),
        norm(other),
        norm(prior),
        norm(delayed),
        norm(before),
        norm(lag),
        norm(mine - other),
        norm(body),
        norm(direction),
        o[..., [2, 5, 6, 7, 9, 17, 18, 21, 26, 29, 36, 39]],
        dot(unit(direction), me),
        dot(unit(direction), body),
        dot(unit(direction), puck),
        dot(unit(body), me - rival),
        dot(unit(mine), blade - puck),
        dot(unit(other), rival - puck),
        dot(unit(mine), unit(other)),
        dot(unit(body), unit(o[..., 15:17])),
    ]
    y = lead.gap(o)[..., None]
    h = lead.gap(b)[..., None]
    # Keep pressure geometry identical in the second and third fits.
    hint = [y, h, y - h, y - lead.gap(a)[..., None]]
    source = [now[..., :3], old[..., :3], past[..., :3]]
    return np.concatenate([*source, *[mirror * v for v in vectors], *dynamics, *hint], -1).astype("f")


def closing(now, past):
    a, b = lead.distances(now)
    u, v = lead.distances(past)
    return np.stack([a, b, a - u, b - v], -1).astype("f")


def select(x, mode):
    if mode == "reader":
        return x[..., :READER]
    if mode == "space":
        return x[..., :-4]
    if mode == "lead":
        return x
    raise ValueError("Unexpected model")


def window(z, decision):
    """At a decision the game has already returned ticks [0, decision)."""
    total = z.shape[1]
    t = decision.astype(int)

    def flag(y, start, end):
        a = np.column_stack([np.zeros(len(z), int), y.astype(int).cumsum(1)])
        return a[:, np.clip(t + end, 0, total)] - a[:, np.clip(t + start, 0, total)]

    own = z[:, :, 0]
    enemy = own[np.arange(len(z)) ^ 1]
    contact = z[:, :, 1]
    theirs = contact[np.arange(len(z)) ^ 1]
    if (own & enemy).any():
        raise ValueError("Two owners")

    def challenge(has, tap):
        # Close proxy for the practice recordings. No barrier flag is available.
        c = np.column_stack([np.zeros(len(z), int), has.astype(int).cumsum(1)])
        index = np.arange(total)
        run = c[:, index] - c[:, (index - 8).clip(0)]
        lost = c[:, (index + 15).clip(max=total)] == c[:, index]
        return (run == 8) & lost & tap

    ours = flag(own, 0, HORIZON)
    opp = flag(enemy, 0, HORIZON)
    ok = flag(challenge(enemy, contact), -15, 0) > 0
    loose = flag(challenge(own, theirs), -15, 0) > 0
    # A decision can span three or four physics ticks. Mark a poke once,
    # exactly three decisions after the first observation that included it.
    clock = lead.timebase(total // 3 + 6)
    after = clock[np.searchsorted(clock, np.arange(total), side="right") + 3]
    samples = np.zeros((len(z), len(t)), bool)
    i, j = np.where(challenge(enemy, contact))
    place = np.searchsorted(t, after[j])
    good = place < len(t)
    i, j, place = i[good], j[good], place[good]
    samples[i, place] = t[place] == after[j]
    poked = samples
    labels = np.stack(
        [
            opp == 0,
            ours == 0,
            ours / HORIZON,
            opp / HORIZON,
            ours >= 50,
            opp >= 50,
            flag(own & z[:, :, 2], 0, HORIZON) / HORIZON,
            ok,
            loose,
            (flag(contact, -12, 0) > 0) & (flag(theirs, -21, 0) > 0),
            flag(own, 0, 18) > 0,
            flag(enemy, 0, 18) > 0,
        ],
        -1,
    ).astype("f")
    return labels, poked


def block(raw, reader):
    from . import data, mind
    import torch

    d = data.collate(raw)
    ids = np.isin(d["row"][:, 0], pool.GROUPS["learn"])
    if not ids.any():
        return None
    row = d["row"][ids]
    mask = d["valid"][ids]
    clocks = data.CLOCK[:-1]
    ends = np.diff(raw["tcuts"])[ids]
    ticks = np.arange(data.CLOCK[-1])[None, :]
    idx = raw["tcuts"][:-1][ids, None] + np.minimum(ticks, ends[:, None] - 1)
    z = raw["trace"][idx].astype(bool)
    z[ticks >= ends[:, None]] = False
    y, special = window(z, clocks)
    o = data.expand(d["view"][ids])
    prior = mind.past(o, 1)
    earlier = mind.past(o, 3)
    core, mu, sd, _ = reader
    x = mind.perception(o, prior, earlier)
    with torch.inference_mode():
        c = core(torch.from_numpy(((x - mu) / sd).clip(-6, 6)))[0]
        prob = c[..., :3].softmax(-1).numpy()
    r = features(o, prior, earlier, prob, mind.past(prob, 1), mind.past(prob, 3))
    use = mask & (clocks[None, :] >= 14) & (clocks[None, :] + HORIZON <= ends[:, None])
    use &= (o[:, :, 17] < 9.0) & (o[:, :, 82] < 12.0)
    ix, at = np.where(use)
    return dict(
        x=r[ix, at],
        approach=closing(o[ix, at], earlier[ix, at]),
        y=y[ix, at],
        poked=special[ix, at],
        clock=clocks[at],
        row=row[ix],
    )


def collect(a):
    from . import actor, run
    import torch

    torch.set_num_threads(1)
    reader = actor.load(a.player)[0]
    batches = []
    for j, dir in enumerate(a.practice):
        files = sorted(dir.glob("ice-*/link-*.npz"))
        if not files:
            raise ValueError("Need paired practice")
        for f in files:
            with np.load(f, allow_pickle=False) as z:
                part = block(dict(z), reader)
            if part is not None:
                part["source"] = np.full(len(part["x"]), j, "i2")
                batches.append(part)
        print(j + 1, len(files), sum(len(t["row"]) for t in batches), flush=True)
    data = {k: np.concatenate([v[k] for v in batches]) for k in batches[0]}
    meta = dict(
        reader=run.digest(a.player), sources=[d.name for d in a.practice], horizon=HORIZON, fields=FIELDS
    )
    for k in [True, False]:
        keep = (data["row"][:, 0] % 7 != 0) == k
        print("fit" if k else "check", keep.sum(), data["poked"][keep].sum(), data["x"].shape[1])
    if not np.isfinite(data["x"]).all():
        raise ValueError("Invalid observation")
    with a.out.open("xb") as f:
        np.savez(f, settings=np.frombuffer(json.dumps(meta).encode(), "u1"), **data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("player", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("practice", nargs="+", type=Path)
    collect(p.parse_args())
