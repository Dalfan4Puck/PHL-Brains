"""Recount 288 matched starts and play new versions with the same recorded human skating."""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from phl_brains import FIELDS
from phl_brains.ctu import cli, geometry, score, skater
from phl_brains.ctu.protocol import timing
from research.flight.local import open_ice
from . import records
from .wrist import Wrist

COLUMNS = ("control", "last150", "both", "contactChanges", "side25", "reversals", "speed90", "travel")
END = np.cumsum([timing(k) for k in range(45)]) - 1


def stats(t):
    """Last dimensions are physics tick and the 14 recorded measurements."""
    a = t[..., END, :]
    v = np.diff(a[..., [0, 1, 4]], axis=-2)
    speed = np.linalg.norm(v, axis=-1)
    dx = v[..., 0]
    reverse = (dx[..., 1:] * dx[..., :-1] < 0) & (np.minimum(abs(dx[..., 1:]), abs(dx[..., :-1])) > 0.05)
    own = t[..., 8] > 0.5
    contact = (t[..., 9] > 0) & (t[..., 10:12] > 0).any(-1)
    face = t[..., 10] > t[..., 11]
    both = (face & contact).any(-1) & (~face & contact).any(-1)
    delta = a[..., 0] - a[..., 2]
    ok = (a[..., 8] > 0) & (a[..., 6] < 0.90) & (abs(delta) > 0.25)

    def switches(pos, valid):
        def one(p, m):
            return np.count_nonzero(np.diff(p[m].astype(np.int8)))

        size = pos.shape[-1]
        return np.array(
            [one(p, m) for p, m in zip(pos.reshape(-1, size), valid.reshape(-1, size), strict=True)]
        ).reshape(pos.shape[:-1])

    return np.stack(
        [
            100 * own.mean(-1),
            100 * own[..., -15:].mean(-1),
            both,
            switches(face, contact),
            switches(delta > 0, ok),
            reverse.sum(-1),
            30 * np.quantile(speed, 0.9, axis=-1),
            speed.sum(-1),
        ],
        -1,
    )


def compare(d, names):
    o = d["obs"][:, :, 0]
    same = np.max(abs(o - o[:, :1]), axis=(1, 2)) < 0.0001
    full = (d["length"] == 150).all(1)
    keep = same & full
    print(
        int(keep.sum()),
        "of",
        len(keep),
        "starts eligible.",
        int((~same).sum()),
        "different resets,",
        int((same & ~full).sum()),
        "short",
    )
    if not keep.any():
        return
    m = stats(d["data"][keep])
    print("Player", *COLUMNS)
    for name, r in zip(names, m.mean(0), strict=True):
        print(name, *np.round(r, 3))


def physical(frames, raw):
    b, h = score.samples(frames, raw)
    puck = raw[:, 4:10]
    control = score.custody(puck, b, h) == 0
    b = b[:, 0]
    h = h[:, 0]
    tip = geometry.blade(b)[0]
    axes = geometry.body_axes(b)

    def rel(v):
        return geometry.vector(geometry.flat(v - b[:, 4:7]), *axes)

    gap = geometry.length(tip - puck[:, :3])
    slip = geometry.length(geometry.flat(puck[:, 3:] - b[:, 11:14]))
    blade, disk = rel(tip), rel(puck[:, :3])
    contact = (h[:, 0] > 0) & (h[:, 1] > 0.003)
    target = geometry.vector(np.column_stack([-b[:, 4], 40.259 - b[:, 6]]), *axes) - disk
    phi = np.arctan2(disk[:, 0] + 0.5, disk[:, 1] - 0.3) - np.arctan2(target[:, 0], target[:, 1])
    ready = (
        control
        & (gap < 0.49)
        & (slip < 2.5)
        & (puck[:, 1] < 0.5)
        & (abs(abs(phi) - 1.5) < 0.35)
        & (tip[:, 1] < 0.25)
    )
    return np.column_stack(
        [blade, disk, tip[:, 1], puck[:, 1], gap, slip, control, contact, h[:, 4:6], puck[:, 2], ready]
    )


def play(ice, src, i, wrist):
    f = np.zeros(12, "f")
    f[4:10] = src["puck"][i]
    b = np.zeros((10, 48), "f")
    b[0] = src["body"][i]
    roles = np.array([1] + [0] * 9)
    pose = ice.begin(f, b, np.array([0, 0, 0, 1, 0, 0, 0], "f"))
    frames = [pose]
    obs = np.zeros((45, 41), "f")
    ctrl = np.zeros((45, 8), "f")
    data = np.zeros((150, 14), "f")
    old = pose.hold()[0, 5:8]
    heading = src["previous"][i]
    live = wrist.initial
    traces = []
    for k, keys in enumerate(src["keys"][i]):
        cmd = np.zeros((10, 12), "f")
        cmd[0, 5:8] = old
        x = skater.view(pose.b, pose.b, pose.f[4:10], roles, 0, cmd[0], k + 30, 900)
        obs[k] = [x[q] for q in FIELDS[:41]]
        h = (*heading, 8.0, float(old[1]), float(old[2]), 0.0, 0.0, float(old[0]))
        heading = x["attack_right"], x["attack_ahead"]
        old, live = wrist.step(x, h, keys, live)
        cmd[0, :5] = keys
        cmd[0, 5:8] = old
        ctrl[k] = cmd[0, :8]
        pose, tape = ice.interval(timing(k), cmd, {})
        frames.append(pose)
        traces.append(tape)
        if pose.f[11]:
            break
    raw = np.vstack(traces)
    data[: len(raw)] = physical(frames, raw)
    return dict(obs=obs, commands=ctrl, length=len(raw), data=data)


def fresh(src, indices, players, dest):
    # Local Python controllers only. No remote code or uploads.
    cli.numerics()
    rows = []
    with open_ice(dest) as ice:
        for i in indices:
            rows.append([play(ice, src, i, entry) for entry in players])
            if len(rows) % 16 == 0:
                print("Finished", len(rows), flush=True)
    d = {k: np.array([[run[k] for run in row] for row in rows]) for k in rows[0][0]}
    with (Path(dest) / "result.npz").open("xb") as f:
        np.savez_compressed(f, **d)
    return d


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=records.DEFAULT)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--play", type=Path, help="A fresh directory to run new CTU turns")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--styles", nargs="+", choices=("smooth", "active", "wide"), default=["smooth", "active"])
    a = p.parse_args()
    if a.play is None:
        compare(records.trials(a.folder, a.fetch), records.NAMES)
    else:
        if a.offset < 0 or a.count < 1 or a.offset + a.count > 288:
            p.error("Choose rows in 0 to 287")
        src = records.starts(a.folder, a.fetch)
        d = fresh(src, range(a.offset, a.offset + a.count), [Wrist(s) for s in a.styles], a.play)
        compare(d, a.styles)


if __name__ == "__main__":
    main()
