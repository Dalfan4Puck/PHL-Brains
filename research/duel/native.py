"""Teach the value of a touch by changing one skater's aim on native practice ice.

We reset at the contested instant. The initial pose is measured and the spin
of the puck is omitted, as in the opening library. A matched holdout action
measures reset noise. Subsequent recorded requests are open loop for 0.4 s.
These short interventions supply targets only. They are never scored shifts.
"""

from pathlib import Path
import argparse
from collections import Counter
from contextlib import ExitStack
from time import monotonic
import numpy as np
import torch
from phl_brains.ctu import geometry as g, score
from phl_brains.ctu.protocol import timing
from research.mentor import student
from . import choices, mind

# A neutral request sampled twice, six wrist choices, both rolls, and two
# diagonal swipes with opposite lateral aims. Pitch/yaw are in degrees.
ACTIONS = np.array(
    [
        [0, 0, 0],
        [0, 0, -8],
        [0, 0, 8],
        [0, 4, 0],
        [0, -4, 0],
        [0, 0, -15],
        [0, 0, 15],
        [-1, 0, 0],
        [1, 0, 0],
        [0, -4, -9],
        [0, -4, 9],
    ],
    "f",
)
HORIZON = 12
CLONE = len(ACTIONS)
SPIN = np.array([0, 0, 0, 1, 0, 0, 0], "f")
MEASURES = "own theirs speedOwn lateOwn lateTheirs best ownHit exact clear safe bad battle frozen follow progress separation ended last".split()


def nearby(d, seed):
    # The attack and defence can each learn about a challenge. Subsample
    # in time per skater so a single extended tie cannot dominate.
    rng = np.random.default_rng(seed)
    o = d["raw"]
    slot = d["seat"] * 5
    b = d["rig"][np.arange(len(o)), 5 - slot]
    gap = g.length(g.blade(b)[0] - d["disk"][:, 4:7])
    who = d["who"]
    distance = np.where(who == 1, gap, o[:, 29])
    ok = (
        ((who == 1) | (who == 2))
        & (d["tick"] >= 1)
        & (distance < 2.1)
        & (o[:, 18] < 0.38)
        & (o[:, 9] < 0.5)
        & (o[:, 82] < 5.0)
    )
    ok &= (o[:, 17] < 3.40) & (d["disk"][:, 11] == 0)
    games = d["route"][:, 0]
    if not np.isin(games, [n for n in range(1, 41) if n % 8]).all():
        raise ValueError("Training games only")
    # Prefer the moments on the way into contact. Do retain longer reaches.
    candidates = np.flatnonzero(ok)
    rank = rng.random(len(o)) + 0.28 * abs(distance - 0.63)
    slots = {}
    picks = []
    for j in candidates[np.argsort(rank[candidates])]:
        k = tuple(d["route"][j]) + (int(who[j]),)
        q = slots.setdefault(k, [])
        t = int(d["tick"][j])
        if len(q) < 4 and all(abs(t - h) >= 4 for h in q):
            q.append(t)
            picks.append(j)
    return picks


@torch.inference_mode()
def select(a):
    reader = mind.load(a.reader)
    reader[0].to(a.device)
    files = sorted(f for s in a.sources for f in s.glob("ice-*/link-*.npz"))
    if not files:
        raise ValueError("No paired practice")
    batch = []
    for n, f in enumerate(files):
        d = choices.load_batch(f, reader, a.device, HORIZON, previous=True)
        rows = nearby(d, a.seed + n)
        if rows:
            batch.append({k: v[rows] for k, v in d.items()})
    allrows = {k: np.concatenate([u[k] for u in batch]) for k in batch[0]}
    order = np.random.default_rng(a.seed).permutation(len(allrows["who"]))
    p = {k: v[order] for k, v in allrows.items()}
    print("Contests", len(order), "attacking, defending", np.bincount(p["who"])[1:], flush=True)
    with a.dest.open("xb") as f:
        np.savez(f, **p)


def commands(q, j):
    # Common hand. Slew-bound the intervention AND the handoff to the
    # original requests. The unchanged option is exactly the original.
    seat = int(q["seat"][j])
    hand = q["raw"][j, 10]
    original = q["keys"][j, :, seat, 5:8]
    if np.max(abs(np.diff(original, axis=0)) - student.LIMIT) > 1e-4:
        raise ValueError("Unbounded teacher")
    actions = np.repeat(original[None], len(ACTIONS), axis=0)
    extra = ACTIONS * np.array([hand, 1, hand], "f")
    actions[:, :4] += extra[:, None] * np.array([1, 1, 0.62, 0.25], "f")[None, :, None]
    actions[:, :, 0] = np.rint(actions[:, :, 0])
    # At training time the last transmitted pitch/yaw and roll are recovered
    # from the sensor snapshot. They are only used to apply the limits.
    previous = q["prior"][j]
    for k in range(HORIZON):
        value = actions[:, k]
        value[:] = np.minimum(np.maximum(value, previous - student.LIMIT), previous + student.LIMIT)
        value[:] = np.clip(value, student.LO, student.HI)
        previous = value
    actions[0] = original
    return actions


def simulate(ice, q, j, orders, *, offset=0):
    team = int(q["seat"][j])
    focus = 5 * team
    pose = ice.begin(q["disk"][j], q["rig"][j], SPIN, aim=q["aim"][j], focus=focus)
    frames = [pose]
    obs = []
    for k in range(HORIZON):
        u = pose.hold()
        u[[0, 5], :8] = q["keys"][j, k]
        u[[0, 5], 8:] = 0
        u[focus, 5:8] = orders[k]
        pose, r = ice.interval(timing(k + offset), u, {})
        obs.append(r)
        frames.append(pose)
        if pose.f[11]:
            break
    return frames, np.concatenate(obs)


def outcomes(frames, t, slot, who, detail=None):
    # Use only native events and compare with the unchanged action.
    b, h = score.samples(frames, t)
    return measured(t, b, h, score.custody(t[:, 4:10], b, h), slot, who, detail)


def measured(t, b, h, owner, slot, who, detail=None, *, restored=False):
    """Summarize the interval. Restored labels already include the preceding touch."""
    rival = 5 - slot
    disk = t[:, 4:10]
    if abs(disk).max() > 150 or abs(b[:, :, :17]).max() > 250:
        raise FloatingPointError("Unstable trial")
    me = owner == slot
    them = owner == rival
    pulse = (h[..., 0] > 0.5) & (h[..., 1] > 0.003)
    hit = pulse[:, slot]
    touch = pulse[:, rival]
    barrier = (h[..., 6:8] > 0).any((1, 2))
    # The parent supplies ownership only for this training label at reset.
    # Once any contact occurs, the scored measurements replace that prior.
    first = np.cumsum(pulse.any(1) | barrier)
    theirs = them if restored else them | ((first == 0) & (who == 2))
    last = np.r_[who == 2, theirs[:-1]]
    fail = (~theirs) & last & hit & ~barrier
    speed = g.length(g.flat(b[:, slot, 11:14]))
    target = np.array([0, (1 if slot == 5 else -1) * g.NET], "f")
    line = target - g.flat(disk[:, :3])
    depth = g.length(line)
    velocity = (line * g.flat(disk[:, 3:])).sum(-1) / depth.clip(0.1)
    blade = g.blade(b)[0]
    gap = g.length(blade[:, rival] - disk[:, :3])
    closer = g.length(blade[:, slot] - disk[:, :3])
    after = np.maximum.accumulate(hit)
    separated = (gap > 1.4) & (velocity <= 0) & (depth >= depth[0]) & after & ~them
    cleared = any(
        i + 30 <= len(me) and separated[i + 29] and not them[i : i + 30].any()
        for i in np.flatnonzero(fail)
    )
    good = np.flatnonzero(fail)
    clean = any(i + 15 <= len(me) and not them[i : i + 15].any() for i in good)
    tied = hit & touch
    bad = after & (velocity > 4) & (depth < depth[0] - 0.5) & ~me
    repeated = np.flatnonzero(hit & me)
    tap = len(repeated) > 1 and np.diff(repeated).max() > 3

    def span(mask):
        y = np.flatnonzero(np.diff(np.r_[0, mask, 0])).reshape(-1, 2)
        return int((y[:, 1] - y[:, 0]).max(initial=0))

    prog = depth[-1] - depth[0]
    result = [
        me.mean(),
        them.mean(),
        (me & (speed >= 4)).mean(),
        me[-10:].mean(),
        them[-10:].mean(),
        span(me) / 40,
        hit.any(),
        clean,
        cleared,
        separated[-10:].mean(),
        bad[-10:].mean(),
        tied.mean(),
        span(hit & me) / 40,
        tap,
        prog,
        (gap[-10:] - closer[-10:]).clip(-1, 1).mean(),
        t[-1, 11] * (1 if slot == 0 else -1),
        len(me),
    ]
    if detail is not None:
        result.extend(
            detail(me, them, hit, touch, fail, barrier, speed, velocity, depth, gap, closer, disk)
        )
    return np.array(result, "f")


def trials(a, options=ACTIONS, propose=commands, metrics=MEASURES, assess=outcomes, *, resumed=None):
    from research.flight.local import open_ice

    duplicate = len(options)
    if not 0 <= a.shard < a.parts:
        raise ValueError("Bad shard")
    with np.load(a.source, allow_pickle=False) as z:
        q = dict(z)
    if not np.isin(q["route"][:, 0], [g for g in range(1, 41) if g % 8]).all():
        raise ValueError("Training only")
    dest = a.dest / f"part-{a.shard:02d}"
    dest.mkdir(parents=True, exist_ok=a.resume)
    indices = np.arange(len(q["x"]))[a.start : a.start + a.count][a.shard :: a.parts]
    began = monotonic()
    tally = Counter()
    with ExitStack() as stack:

        def fresh():
            return stack.enter_context(open_ice(dest / ("ice-" + str(len(list(dest.glob("ice-*")))))))

        ice = fresh()
        print(len(indices), "examples", flush=True)
        for pos in range(0, len(indices), 16):
            if (a.dest / "stop").is_file():
                break
            path = dest / f"b-{pos:05d}.npz"
            if a.resume and path.exists():
                continue
            rows = []
            lost = []
            for j in indices[pos : pos + 16]:
                moves = propose(q, j)
                values = np.zeros((duplicate + 1, len(metrics)), "f")
                drift = 0.0
                start = None
                miss = np.zeros((2, 4), "f")
                try:
                    # Use both null trials and shuffle all choices to avoid
                    # learning any effect of order on reused training ice.
                    for index in np.random.default_rng(a.seed + int(j)).permutation(duplicate + 1):
                        orders = moves[index % duplicate]
                        if resumed is not None:
                            frames, raw, result = resumed(ice, q, j, orders)
                        else:
                            frames, raw = simulate(ice, q, j, orders)
                            result = assess(frames, raw, int(q["seat"][j]) * 5, q["who"][j])
                        f = frames[0]
                        init = np.concatenate([f.f[4:10], f.b[:, :46].ravel(), f.aim.ravel(), f.spin])
                        if start is None:
                            start = init
                        drift = max(drift, abs(init - start).max())
                        values[index] = result
                        if index in (0, duplicate):
                            p = np.stack([f.f[4:7] for f in frames[1:]])
                            err = g.length(p - q["truthX"][j, : len(p)])
                            miss[index // duplicate] = err[np.minimum(np.arange(2, 12, 3), len(err) - 1)]
                    rows.append((j, values, drift, miss))
                except FloatingPointError:
                    lost.append(j)
                    stack.close()
                    ice = fresh()
            tally["skipped"] += len(lost)
            if rows:
                ids, scores, drift, miss = map(np.asarray, zip(*rows))
                tally["kept"] += len(rows)
                tally["offset"] += int((drift > 1e-5).sum())
                tally["spread"] += int((np.ptp(scores[:, :, 0], axis=1) > 0.1).sum())
                tally["control"] += int((abs(scores[:, 0, 0] - scores[:, duplicate, 0]) > 0.1).sum())
            else:
                raise ValueError("Unstable batch")
            with path.with_suffix(".part").open("xb") as f:
                np.savez_compressed(
                    f,
                    ids=ids,
                    drift=drift,
                    scores=scores,
                    miss=miss,
                    lost=np.asarray(lost, dtype="i4"),
                    options=options,
                    fields=np.asarray(metrics),
                    route=q["route"][ids],
                    tick=q["tick"][ids],
                )
            path.with_suffix(".part").rename(path)
            print(
                pos,
                dict(tally),
                round(monotonic() - began, 1),
                "median drift",
                np.median(drift),
                "error",
                np.round(np.median(miss, axis=(0, 1)), 3),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g0 = p.add_subparsers(dest="mode", required=True)
    a = g0.add_parser("select")
    for key in ("reader", "dest"):
        a.add_argument(key, type=Path)
    a.add_argument("sources", nargs="+", type=Path)
    a.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a.add_argument("--seed", type=int, default=15360)
    b = g0.add_parser("play")
    b.add_argument("source", type=Path)
    b.add_argument("dest", type=Path)
    for key, default in (("seed", 29281), ("start", 0), ("count", 100000), ("shard", 0), ("parts", 1)):
        b.add_argument("--" + key, type=int, default=default)
    b.add_argument("--resume", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    (select if args.mode == "select" else trials)(args)
