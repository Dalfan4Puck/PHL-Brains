"""A counterfactual on original Drive choices. No changes to his pickup or shooting gate."""

import numpy as np
from phl_brains import FIELDS
from phl_brains.ctu import skater, geometry, score
from phl_brains.ctu.protocol import timing
from examples.drive import check, choose
from pathlib import Path
from argparse import ArgumentParser
from . import run, bank
from .score import flags, readings
from .local import open_ice
from examples.pulse import release
from examples.release import moving
from examples.release.skater import SHOT, CARRY, AXES
from examples.pulse.approach import profile


def options(x, old, base, models):
    """Rebuild Drive's 16 suggestions before any of them is played."""
    obs = np.array([x[k] for k in FIELDS], float)
    obs[157:] = [old[7], old[3], old[4]]
    spin = 30 * (old[0] * x["attack_ahead"] - old[1] * x["attack_right"])
    paths = choose.offer(obs)[None]
    o = obs[None].astype("f")
    w = np.array([spin], "f")
    pred = moving.predict(release.inputs(o, paths, w), base.nets)
    order, m = choose.top(pred, obs[None], paths)
    arms = paths[:, order[0]]
    prior = choose.refine(pred[:, :, order[0]], o, arms)
    outcomes = choose.predict(models, choose.features(o, arms, w))
    rank = choose.value(outcomes) + 0.81 * prior
    return dict(obs=obs, spin=w[0], order=order[0], arms=arms[0], pick=int(np.argmax(rank[0])))


def play(ice, actor, d, j, mode, t, idx, prior, tape):
    b = np.zeros((10, 48), "f")
    b[0] = d["body"][j]
    f = np.zeros(12, "f")
    f[4:10] = d["puck"][j]
    pose = ice.begin(f, b, np.array([0, 0, 0, 1, 0, 0, 0], "f"))
    prev = pose.hold()[0, 5:8].copy()
    roles = np.array([1] + [0] * 9)
    base = tape["pos"][j]
    raw = []
    frames = [pose]
    control = []
    seen = []
    events = []
    for k in range(33):
        cmd = np.zeros((10, 12), "f")
        cmd[0, :5] = d["moves"][j, min(k, 25)]
        cmd[0, 5:8] = prev
        x = skater.view(pose.b, pose.b, pose.f[4:10], roles, 0, cmd[0], k + 30, 900)
        # The optical state and prefix are fixed at the original decision.
        # Only the CTU response to this choice is allowed to change.
        if k == t:
            first = tape["obs"][base + t]
            if t:
                past = tape["obs"][base + t - 1, 13:15]
            else:
                past = d["previous"][j]
            old = (*map(float, past), 9.0, float(prev[1]), float(prev[2]), 0.0, 0.0, float(prev[0]))
            if prior is None:
                true_x = dict(x)
                true_x.update(zip(FIELDS[:41], map(float, first)))
                prior = options(true_x, old, actor.base, actor.strike)
            state = actor.reset(old)
            # Enter Drive's original actuator at age one, with this plan.
            state = state[:31] + (1.0,) + state[32:34] + tuple(map(float, prior["arms"][idx].ravel()))
        if k < t:
            prev = cmd[0, 5:8] = tape["ctrl"][base + k, 5:]
            events.append((False, False))
        else:
            result = actor.step(x, state)
            state = result.memory
            prev = cmd[0, 5:8] = [result.controls[z] for z in AXES]
            events.append((SHOT in result.fired, CARRY in result.fired))
        n = timing(k)
        control.append(cmd[0, :8].copy())
        seen.append([x[c] for c in FIELDS[:41]])
        pose, block = ice.interval(n, cmd, {0: np.tile(prev, (n, 1))} if mode == "hold" else {})
        raw.append(block)
        frames.append(pose)
        if pose.f[11] or (k >= 25 and t + 10 <= k):
            break
    data = np.vstack(raw)
    old = profile(data, frames)
    extension = []
    for end in range(k + 1, k + 48):
        if pose.f[11] or pose.f[6] > 41.5 or pose.f[9] < -2.0 or end > k + 7 and pose.f[9] < 4.0:
            break
        pose, block = ice.interval(timing(end), cmd, {})
        frames.append(pose)
        extension.append(block)
    full = np.vstack([data, *extension])
    b, h = score.samples(frames, full)
    tip, vel = geometry.blade(b[:, 0])
    info = np.column_stack((full[:, 4:10], h[:, 0, [0, 1, 6, 7]], tip, vel, full[:, 11], np.ones(len(full))))
    return prior, np.array(control, "f"), np.array(seen, "f"), np.array(events, "i1"), info.astype("f"), old


def run_one(ice, actor, d, tape, j, mode="hold"):
    t = int(tape["stats"][j, 0])
    prior = None
    values = []
    base = tape["pos"][j]
    expect = tape["obs"][base : base + t + 1]
    for k in range(16):
        trial = play(ice, actor, d, j, mode, t, k, prior, tape)
        prior = trial[0]
        values.append(trial)
    chosen = values[prior["pick"]]
    ref = tape["ctrl"][base : tape["pos"][j + 1]]
    end = min(len(chosen[1]), len(ref), t + 8)
    issue = np.max(abs(chosen[1][t:end, 5:] - ref[t:end, 5:]))
    diff = abs(np.array([v[2][t] for v in values]) - expect[-1])
    gap = diff[:, [11, 12, 15, 16, 18, 24, 25, 26, 29, 30, 31]].max(1)
    speed = diff[:, [3, 4, 19, 20, 21, 27, 28]].max(1)
    angle = diff[:, [13, 14]].max(1)
    metric = np.stack([gap, speed, angle], 1)
    return dict(
        **prior,
        idx=j,
        t=t,
        metric=metric,
        issue=issue,
        early=[v[5] for v in values],
        len=[len(v[4]) for v in values],
        data=np.vstack([v[4] for v in values]),
    )


def summarize(rows, original):
    """Measure the chosen plan and alternatives against the same scoring rule."""
    d = {k: np.concatenate([q[k] for q in rows]) for k in rows[0]}
    ix = d["idx"]
    n = len(ix)
    if not np.array_equal(d["t"], original["stats"][ix, 0]) or not np.array_equal(
        d["obs"][:, :41], original["obs"][original["pos"][ix] + d["t"]]
    ):
        raise ValueError("The menu does not match the recording")
    m = n * 16
    pos = np.r_[0, d["len"].cumsum()]
    # The scorer uses a single entry observation per shot, at the first request.
    # The repeated entries before it are placeholders, never used for inference.
    repeat = np.repeat(d["t"] + 1, 16)
    entry = np.repeat(d["obs"][:, :41], 16, axis=0).astype("f")
    trace = dict(
        y=d["early"].reshape(m, 10),
        stats=np.repeat(d["t"], 16)[:, None],
        obs=np.repeat(entry, repeat, axis=0),
        pos=np.r_[0, repeat.cumsum()],
        ticks=pos,
        data=d["data"],
    )
    _, release, act, offset = readings(trace)
    out = flags(trace)
    end = d["data"][pos[1:] - 1]
    censored = (act[:, 0] == 0) & (end[:, 5] >= 4) & (end[:, 2] < 41) & (release[:, 1] > 0)
    stable = (d["metric"] < [0.02, 0.55, 0.005]).all(-1)
    valid = (d["issue"][:, None] <= 0.001) & stable & ~censored.reshape(n, 16)
    out = out.reshape(n, 16, 10)
    pick = d["pick"]
    p = pos[:-1, None] + offset[:, None]
    time = np.arange(43)[None]
    keep = p + time < pos[1:, None]
    impulse = np.where(keep, d["data"][np.minimum(p + time, pos[1:, None] - 1), 7], 0)
    peak = np.argmax(impulse, axis=1) + 1
    peak[impulse.max(1) <= 0.003] = -1
    extra = np.where((peak > 0) & (release[:, 1] > 0.5), release[:, 7] - peak, -1)
    a = dict(
        row=ix.astype("<i4"),
        game=original["game"][ix],
        decision=d["t"].astype("<i4"),
        obs=d["obs"].astype("<f8"),
        spin=d["spin"],
        order=d["order"].astype("<i4"),
        arms=d["arms"],
        pick=pick.astype("<i4"),
        drift=d["metric"],
        request_error=d["issue"],
        stable=stable.astype("i1"),
        censored=censored.astype("i1").reshape(n, 16),
        complete=valid.astype("i1"),
        release=release.reshape(n, 16, 11).astype("f"),
        goal=act[:, 0].astype("i1").reshape(n, 16),
        line=act[:, 1:].reshape(n, 16, 4).astype("f"),
        flags=out.astype("i1"),
        peak=peak.reshape(n, 16).astype("<i4"),
        extra=extra.reshape(n, 16).astype("<i4"),
        early=d["early"].astype("f"),
    )
    return a


N = 468
STARTS = dict(
    game=("<i4", (N,)),
    body=("<f4", (N, 48)),
    puck=("<f4", (N, 6)),
    previous=("<f4", (N, 2)),
    moves=("<f4", (N, 26, 5)),
)


def starting(folder=bank.DEFAULT, fetch=False):
    return bank.read(folder, "starts-drive.npz", STARTS, fetch)


def recording(folder=bank.DEFAULT, fetch=False, mode="hold"):
    if mode not in ("hold", "linear"):
        raise ValueError("Choose hold or linear")
    spec = run.schema(N, 11849, 45495) if mode == "hold" else run.schema(N, 11852, 45068)
    d = bank.read(folder, f"drive-second-{mode}.npz", spec, fetch)
    return run.check(d, starting(folder, fetch))


def signature(n):
    def row(*trailing, dtype="<i4"):
        return dtype, (n, *trailing)

    def shape(*trailing, dtype="<f4"):
        return row(16, *trailing, dtype=dtype)

    return dict(
        row=row(),
        game=row(),
        decision=row(),
        obs=row(160, dtype="<f8"),
        spin=row(dtype="<f4"),
        order=shape(dtype="<i4"),
        arms=shape(13, 3),
        pick=row(),
        drift=shape(3),
        request_error=row(dtype="<f4"),
        stable=shape(dtype="i1"),
        censored=shape(dtype="i1"),
        complete=shape(dtype="i1"),
        release=shape(11),
        goal=shape(dtype="i1"),
        line=shape(4),
        flags=shape(10, dtype="i1"),
        peak=shape(dtype="<i4"),
        extra=shape(dtype="<i4"),
        early=shape(10),
    )


def validate(a):
    spec = signature(len(a["row"]))
    if list(a) != list(spec):
        raise ValueError("Missing finalist fields")
    for name, (dtype, shape) in spec.items():
        v = a[name]
        if v.shape != shape or v.dtype != np.dtype(dtype) or not np.isfinite(v).all():
            raise ValueError("Invalid " + name)
        if dtype == "i1" and not np.isin(v, [0, 1]).all():
            raise ValueError("Expected flags")
    if np.any(np.diff(a["row"]) <= 0) or not np.all((a["row"] >= 0) & (a["row"] < N)):
        raise ValueError("Rows out of order")
    if not np.isin(a["pick"], np.arange(16)).all() or np.any((a["order"] < 0) | (a["order"] >= 1280)):
        raise ValueError("Unknown option")
    if not np.all(a["goal"] == a["flags"][:, :, 0]):
        raise ValueError("Inconsistent goal")
    ok = (a["drift"] < [0.02, 0.55, 0.005]).all(-1)
    done = ok & (a["request_error"][:, None] <= 0.001) & (a["censored"] == 0)
    if not np.array_equal(a["stable"], ok) or not np.array_equal(a["complete"], done):
        raise ValueError("Invalid reset mask")
    return a


def data(folder=bank.DEFAULT, *, fetch=False):
    return validate(bank.read(folder, "drive-finalists.npz", signature(287), fetch))


def report(a, tape):
    ix = a["row"]
    j = np.arange(len(ix))
    if not np.array_equal(a["game"], tape["game"][ix]) or not np.array_equal(
        a["decision"], tape["stats"][ix, 0]
    ):
        raise ValueError("Wrong source")
    if not np.array_equal(a["obs"][:, :41], tape["obs"][tape["pos"][ix] + a["decision"]]):
        raise ValueError("Wrong decision")
    old = flags(tape)[ix]
    new = a["flags"][j, a["pick"]]
    print("Approaches, swings, complete menus", len(tape["game"]), len(ix), int(a["complete"].all(1).sum()))
    print("Original at these starts", *old.sum(0))
    print("Repeat of Drive's picks", *new.sum(0))
    print("Different goal results", int(np.sum(old[:, 0] != new[:, 0])))
    print(
        "Wrist mismatch / unstable reset / censored",
        int((a["request_error"] > 0.001).sum()),
        int((a["stable"] == 0).sum()),
        int(a["censored"].sum()),
    )


def replay(d, tape, dest, offset, limit):
    ix = np.flatnonzero(tape["stats"][:, 0] >= 0)
    if not 0 <= offset < len(ix) or (limit is not None and limit < 1):
        raise ValueError("No rows selected")
    selected = ix[offset:][:limit]
    actor = check.practice()
    runs = []
    with open_ice(dest) as ice:
        for k, j in enumerate(selected):
            row = run_one(ice, actor, d, tape, j)
            runs.append({k: v if k == "data" else np.asarray([v]) for k, v in row.items()})
            if k % 20 == 19:
                print("Completed", k + 1, flush=True)
    a = validate(summarize(runs, tape))
    with (dest / "result.npz").open("xb") as out:
        np.savez_compressed(out, **a)
    return a


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--folder", type=Path, default=bank.DEFAULT)
    p.add_argument("--play", type=Path)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    tape = recording(args.folder, args.fetch)
    if args.play is None:
        if args.offset or args.limit is not None:
            p.error("--offset and --limit need --play")
        a = data(args.folder, fetch=args.fetch)
    else:
        a = replay(starting(args.folder), tape, args.play, args.offset, args.limit)
    report(a, tape)


if __name__ == "__main__":
    main()
