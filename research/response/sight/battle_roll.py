"""Two skaters using learned wrists. Record what was available at each decision, then score separately."""

import sys
from pathlib import Path
import numpy as np
from research.response.sight.wrist import Nerve
from research.response.sight.roll import local, D
from research.response.sight.steer import steer
from research.response.sight.value import Value
from research.flight.local import open_ice
from phl_brains.ctu import protocol, geometry, score


def read_other(me, old, puck):
    b = geometry.blade(old)[0]
    return np.array(
        [
            np.linalg.norm(b - puck[:3]),
            np.linalg.norm(old[[4, 6]] - puck[[0, 2]]),
            np.linalg.norm(old[[4, 6]] - me[[4, 6]]),
            np.hypot(old[11], old[13]),
        ],
        "f",
    )


def trial(ice, b, p, net, judge, j, rng):
    f = np.zeros(12, "f")
    f[4:10] = p
    if j > 0:
        v = geometry.body_axes(b[0])[0]
        f[[7, 9]] += rng.uniform(-2.4, 2.4) * v
    start = ice.begin(f, b, np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], "f"), protocol.angles(b))
    if (
        max(
            np.max(abs(start.f[4:10] - f[4:10])) / 0.029,
            np.max(abs(start.b[[0, 5], 4:7] - b[[0, 5], 4:7])) / 0.004,
        )
        > 1.0
    ):
        raise ValueError("Bad reset")
    bodies = [start]
    raw = []
    features = []
    cmd = start.hold().copy()
    hd = geometry.body_axes(b)[1]
    foot = b[:, [36, 37, 19, 20, 21]].copy()
    if j > 0:
        for i in (0, 5):
            if rng.random() < 0.75:
                foot[i, :2] = rng.choice([-1, 0, 1]), rng.choice([0, 1, 1])
                foot[i, 2:] = [rng.integers(2), rng.integers(2), 0.0]
    for k in range(D):
        pose = bodies[-1]
        current = pose.b if k else b
        disk = pose.f if k else f
        old = bodies[max(0, k - 3)].b
        row = []
        for i in (0, 5):
            q, hd[i] = local(current[i], disk, hd[i], foot[i])
            rival = read_other(current[i], old[5 - i], disk[4:10])
            row.append(np.r_[q[:15], rival])
            h = b[i, 1]
            flip = np.array([h, 1.0, h])
            goal = net.all(q)[:, 0].mean(0)
            prev = cmd[i, 5:8] * flip
            cmd[i, :5] = foot[i]
            cmd[i, 5:8] = steer(judge, q, prev, goal)[0] * flip
        features.append(np.stack(row))
        nxt, ticks = ice.interval(protocol.timing(k), cmd)
        raw.append(ticks)
        bodies.append(nxt)
    z = np.concatenate(raw)
    state, t = score.samples(bodies, z)
    own = score.custody(z[:, 4:10], state, t)
    hit = (t[..., 0] > 0.5) & (t[..., 1] > 0.003)
    history = np.stack(
        [np.column_stack([own == i, hit[:, i], own == 5 - i, hit[:, 5 - i]]) for i in (0, 5)]
    )
    return np.stack(features).transpose(1, 0, 2), history


def main(folder, source, out, repeats):
    if int(repeats) < 1:
        raise ValueError("Need one or more attempts")
    dest = Path(out)
    dest.mkdir(parents=True, exist_ok=False)
    net = Nerve(Path(folder) / "nerve1.npz")
    judge = Value(Path(folder) / "value1.npz")
    with np.load(source, allow_pickle=False) as f:
        b, p, c = (f[k] for k in ["b", "p", "c"])
    if not len(c) or not np.all((c[:, 0] >= 1) & (c[:, 0] <= 40)):
        raise ValueError("Use practice games 1 through 40")
    record = []
    with open_ice(dest / "rink") as ice:
        for i, (skaters, puck, k) in enumerate(zip(b, p, c, strict=True)):
            if (dest / "stop").exists():
                raise InterruptedError("Stopped before the last trial")
            rng = np.random.default_rng(k[0] * 17197 + k[1] + 871)
            for j in range(int(repeats)):
                x, h = trial(ice, skaters, puck, net, judge, j, rng)
                record.append((x, h, k[:2]))
            if i % 20 == 0:
                print("starts", i + 1, "clips", len(record), "contacts", int(h[:, :, 1].sum()), flush=True)
    ticks = ice.certify()
    assert ticks == len(record) * 135
    x, h, c = map(np.stack, zip(*record))
    with (dest / "practice.npz").open("xb") as f:
        np.savez_compressed(f, x=x, h=h, c=c)
    print(
        "verified",
        ticks,
        "trials",
        len(record),
        "both skaters touched",
        int(h[:, :, :, 1].any(2).all(1).sum()),
        flush=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
