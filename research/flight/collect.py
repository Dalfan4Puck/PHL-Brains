"""Repeat anonymous fixed wrist alternatives in a staged CTU installation."""

from pathlib import Path
import numpy as np
from phl_brains import FIELDS
from phl_brains.ctu import geometry, score, skater, tracking
from phl_brains.ctu.protocol import timing
from examples.release.practice import summarize
from .score import separate
from .local import open_ice
from . import bank


def initial(d, j, count):
    z = d["pose"][j]
    body = np.zeros((10, 48), "f")
    body[0] = z[12:60]
    aim = np.zeros((10, 2), "f")
    state = (z[:12], body, z[60:67])
    if count == 24:
        aim[0] = z[67:69]
        state = (*state, aim)
    return state


def detail(history, pack, warm=0):
    b, h = score.samples(history, pack)
    start = int(np.rint(warm * 10 / 3))
    p = pack[start:, 4:10]
    b = b[start:, 0]
    h = h[start:, 0]
    impulse = h[:, 1]
    hit = impulse.max() > 0.003
    best = np.argmax(impulse)
    tip, velocity = geometry.blade(b)
    trace = np.column_stack((p, h[:, [0, 1, 6, 7]], tip, velocity, pack[start:, 11], np.ones(len(p)))).astype(
        "f"
    )
    shot = separate(trace[None], history[warm].f[None, 7:10])[0]
    index = int(shot[7]) - 1
    clean = bool(shot[1])
    goal = (trace[:, 16] > 0).any()
    ix = np.flatnonzero(p[:, 2] >= geometry.NET)
    k = ix[0] if len(ix) else np.argmin(abs(p[:, 2] - geometry.NET))
    u = p[max(0, k - 1), :3]
    v = p[k, :3]
    f = np.clip((geometry.NET - u[2]) / max(v[2] - u[2], 0.00001), 0, 1)
    x, y, z = u + f * (v - u)
    scored = tracking.region(float(x), float(y))
    first = int(np.argmax(np.where(np.arange(len(p)) <= index, impulse, 0))) if clean else int(best)
    at = min(index + 3, len(p) - 1)
    if len(ix) and ix[0] <= at:
        at = max(0, ix[0] - 1)
    last = p[at] if clean else np.zeros(6)
    end = pack[-1]
    truncated = clean and not bool(goal) and not len(ix) and end[9] >= 4.0 and end[6] < 41.0
    blocked = bool((h[:, 2:] > 0).any())
    return np.array(
        [
            *shot,
            goal,
            goal and scored[1],
            goal and scored[2],
            x,
            y,
            z,
            k + 1,
            len(p),
            first + 1 if hit else -1,
            (index - first) if clean else -1,
            truncated,
            *last,
            blocked,
            impulse[first],
        ],
        "f",
    )


def errors(diff):
    return [
        diff[[11, 12, 15, 16, 18, 24, 25, 26, 29, 30, 31]].max(),
        diff[[3, 4, 19, 20, 21, 27, 28]].max(),
        diff[[13, 14]].max(),
        diff[157:160].max(),
    ]


def record(ice, reset, feet, acts, observed):
    p = ice.begin(*reset)
    hist = [p]
    raw = []
    cmd = np.zeros((10, 12), "f")
    cmd[0, :5] = feet[0]
    cmd[0, 5:8] = p.hold()[0, 5:8]
    s = skater.view(p.b, p.b, p.f[4:10], [1] + [0] * 9, 0, cmd[0], 30, 900)
    diff = abs(np.array([s[key] for key in FIELDS]) - observed)
    dev = errors(diff)
    for k, row in enumerate(acts):
        n = timing(k)
        cmd[0, :5] = feet[k]
        cmd[0, 5:8] = row
        p, t = ice.interval(n, cmd, {0: np.tile(row, (n, 1))})
        hist.append(p)
        raw.append(t)
        if p.f[11]:
            break
    old = summarize(np.vstack(raw), hist)
    for j in range(k + 1, 73):
        if p.f[11] or p.f[6] > 41.5 or p.f[9] < -2.0 or (j > k + 5 and p.f[9] < 4.0):
            break
        p, t = ice.interval(timing(j), cmd, {})
        hist.append(p)
        raw.append(t)
    out = detail(hist, np.vstack(raw))
    return np.r_[out, dev, old].astype("f")


def single(ice, d, r, index, option):
    """On the 16-choice table, vary just the selected 30 Hz decision after the original approach."""
    lo, hi = r["pos"][index : index + 2]
    warm = int(d["groups"][index, 3])
    observed = d["obs"][index]
    p = ice.begin(*initial(r, index, 16))
    hist = [p]
    raw = []
    for k in range(hi - lo):
        n = timing(k)
        cmd = np.zeros((10, 12), "f")
        cmd[0, :8] = r["control"][lo + k]
        w = r["override"][lo + k]
        explicit = w[:n, 1:].copy() if w[0, 0] else None
        if k == warm:
            x = skater.view(p.b, p.b, p.f[4:10], [1] + [0] * 9, 0, cmd[0], k + 30, 900)
            diff = abs(np.array([x[c] for c in FIELDS]) - observed[:160])
            dev = errors(diff)
            if option != 0:
                step = d["actions"][option]
                before = observed[160:162]
                sign = np.sign(cmd[0, 7] - before[1])
                angle = np.array([cmd[0, 6] + float(step[1]), cmd[0, 7] + float(step[0]) * sign])
                target = before + np.clip(angle - before, [-14, -28], [14, 28])
                cmd[0, 6:8] = np.clip(target, [-25, -92.5], [80, 92.5])
                if explicit is not None:
                    explicit[:, 1:3] = cmd[0, 6:8]
        p, t = ice.interval(n, cmd, {} if explicit is None else {0: explicit})
        hist.append(p)
        raw.append(t)
        if p.f[11]:
            break
    if k < warm:
        raise ValueError("Goal before selected decision")
    old = summarize(np.vstack(raw), hist)
    old[7] -= d["groups"][index, 4]
    if not old[0]:
        old[7] = -100.0
    if not old[1]:
        old[8:10] = 0.0
    if old[7] <= 0:
        old[1:5] = 0.0
    for j in range(k + 1, warm + 73):
        if p.f[11] or p.f[6] > 41.5 or p.f[9] < -2 or (j > k + 5 and p.f[9] < 4.0):
            break
        p, t = ice.interval(timing(j), cmd, {})
        hist.append(p)
        raw.append(t)
    return np.r_[detail(hist, np.vstack(raw), warm), dev, old].astype("f")


def roll(ice, d, r, index, count):
    if count == 16:
        return [single(ice, d, r, index, j) for j in range(count)]
    return [
        record(ice, initial(r, index, count), r["feet"][index], a, d["obs"][index]) for a in d["arms"][index]
    ]


def pack(ix, y, count):
    drift = y[:, :, 30:34]
    stable = (drift < np.array([0.02, 0.55, 0.005, 0.11])).all(-1)
    done = y[:, :, 21] < 0.5
    a = dict(
        row=ix.astype("<i4"),
        release=y[:, :, :11],
        goal=y[:, :, 11:14].astype("i1"),
        line=y[:, :, 14:18],
        ticks=y[:, :, 18].astype("<i4"),
        peak=y[:, :, 19].astype("<i4"),
        extra=y[:, :, 20].astype("<i4"),
        censored=(~done).astype("i1"),
        launch=y[:, :, 22:28],
        obstructed=y[:, :, 28].astype("i1"),
        impulse=y[:, :, 29],
        drift=drift,
        stable=stable.astype("i1"),
        early=y[:, :, 34:47],
    )
    return bank.validate(a, ix, count)


def replay(n, part, dest, folder=bank.DEFAULT, *, fetch=False, offset=0, limit=None):
    """Run all options for each selected row. A local Puck and CTU are required."""
    d = bank.source(n)
    indices = bank.rows(d, n, part)
    if not 0 <= offset < len(indices) or (limit is not None and limit < 1):
        raise ValueError("No starts selected")
    ix = indices[offset:][:limit]
    reset = bank.resets(d, n, folder, fetch)
    with open_ice(dest) as ice:
        records = []
        for k, j in enumerate(ix):
            records.append(roll(ice, d, reset, j, n))
            if k % 50 == 49:
                print(k + 1, "starts complete", flush=True)
    a = pack(ix, np.asarray(records), n)
    with (Path(dest) / "result.npz").open("xb") as out:
        np.savez_compressed(out, **a)
    return d, a
