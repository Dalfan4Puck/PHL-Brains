"""Record uninterrupted Link demonstrations on local CTU. The player never sees the outcome labels."""

from pathlib import Path
import argparse
from time import perf_counter
import numpy as np

from phl_brains import CONTROLS, FIELDS
from phl_brains.ctu import skater, protocol, score, geometry
from research.brain.level import Guest
from research.flight.local import open_ice

ROLES = np.array([1] + [0] * 9)
N = 60


def rollout(ice, teacher, body, puck, student=None):
    b = np.zeros((10, 48), "f")
    b[0] = body
    f = np.zeros(12, "f")
    f[4:10] = puck
    pose = ice.begin(f, b, np.array([0, 0, 0, 1, 0, 0, 0], "f"), protocol.angles(b))
    frames = [pose]
    raw = []
    inputs = []
    orders = []
    if student:
        student.reset()
    for k in range(N):
        hold = pose.hold()
        old = hold[0, :8].copy()
        view = skater.view(pose.b, pose.b, pose.f[4:10], ROLES, 0, old, k, N)
        o = np.array([view[z] for z in FIELDS[:152]], "f")
        if not np.isfinite(o).all() or max(abs(float(v)) for v in view.values()) > 10000:
            print(
                "Invalid reset trajectory",
                k,
                [(k, float(v)) for k, v in view.items() if not -10000 <= float(v) <= 10000],
                flush=True,
            )
            return None
        if k == 0:
            teacher.sit(view, (*pose.extra[0, :2], pose.b[0, 35]))
        if student is not None and k > 0:
            teacher.hold((*pose.extra[0, :2], pose.b[0, 35]))
        wanted = teacher.step(view)
        if not set(CONTROLS[5:]) <= set(wanted):
            raise ValueError("Missing wrist")
        cmd = np.array([wanted.get(z, old[j]) for j, z in enumerate(CONTROLS)], "f")
        actual = cmd.copy()
        if student is not None:
            actual[5:8] = student.step(o[None], cmd[None, :5])[0]
        hold[0, :8] = actual
        hold[0, 8:] = 0.0
        inputs.append(o)
        orders.append([old, cmd, actual])
        pose, samples = ice.interval(protocol.timing(k), hold, {})
        frames.append(pose)
        raw.append(samples)
        if pose.f[11]:
            break
    tape = np.concatenate(raw)
    bodies, hit = score.samples(frames, tape)
    held = score.custody(tape[:, 4:10], bodies, hit) == 0
    touch = (hit[:, 0, 0] > 0.5) & (hit[:, 0, 1] > 0.003)
    moving = np.linalg.norm(bodies[:, 0][:, [11, 13]], axis=1) >= 4.0
    labels = np.column_stack([held, touch, moving, hit[:, 0, 4] > 0, hit[:, 0, 5] > 0])
    return np.array(inputs), np.array(orders), labels


def cases(root, version):
    with np.load(root, allow_pickle=False) as f:
        ids, bodies, pucks = f["coords"], f["body"][:, -1], f["puck"]
    idx = np.random.default_rng(9238).permutation(np.flatnonzero((ids[:, 0] >= 1) & (ids[:, 0] <= 40)))
    for j in idx:
        b = bodies[j]
        p = pucks[j].copy()
        if version:
            rng = np.random.default_rng(78313 + int(j) + version * 19937)
            side, ahead = geometry.body_axes(b)
            p[[3, 5]] += rng.uniform(-3.5, 3.5) * side + rng.uniform(-1.5, 1.5) * ahead
        yield ids[j], b, p


def pack(data):
    obs, ctrl, trace, coord = zip(*data, strict=True)
    return dict(
        obs=np.concatenate(obs),
        ctrl=np.concatenate(ctrl),
        trace=np.concatenate(trace),
        cuts=np.cumsum([0] + list(map(len, obs))),
        tcuts=np.cumsum([0] + list(map(len, trace))),
        coord=np.stack(coord),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("poses", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--version", type=int, default=0)
    p.add_argument("--count", type=int, default=2400)
    p.add_argument(
        "--shadow",
        type=Path,
        help="Play this student wrist on Link's feet. Keep Link's advice for the states it visits.",
    )
    a = p.parse_args()
    student = None
    if a.shadow:
        from .student import Motor
        import torch

        torch.set_num_threads(1)
        student = Motor(a.shadow)
    if not 0 <= a.shard < a.parts:
        raise ValueError("shard")
    teacher = Guest("link")
    todo = [
        it for j, it in enumerate(cases(a.poses, a.version)) if j < a.count and j % a.parts == a.shard
    ]
    start = perf_counter()
    path = a.output / f"ice-{a.version}-{a.shard}"
    path.mkdir(parents=True, exist_ok=True)
    session = path / ("session-" + str(len(list(path.glob("session-*")))))
    with open_ice(session) as ice:
        for j in range(0, len(todo), 32):
            if (a.output / "stop").exists():
                break
            if (path / f"link-{j:04d}.npz").exists():
                continue
            group = []
            for coord, b, puck in todo[j : j + 32]:
                data = rollout(ice, teacher, b, puck, student)
                if data is None:
                    print("Skipped invalid practice", coord, flush=True)
                    continue
                group.append((*data, coord))
            batch = pack(group)
            with (path / "next.tmp").open("xb") as f:
                np.savez_compressed(f, **batch)
            (path / "next.tmp").rename(path / f"link-{j:04d}.npz")
            print(
                j + len(group),
                len(todo),
                round(perf_counter() - start, 1),
                batch["obs"].shape,
                batch["trace"].sum(0),
                flush=True,
            )
    print("clean exit", flush=True)


if __name__ == "__main__":
    main()
