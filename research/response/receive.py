"""Test one brain on changed passes against its own recorded actions. No opponent, no shooter."""

import io
import json
import zipfile
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from phl_brains.ctu import geometry, score
from phl_brains.ctu.protocol import timing
from research.flight.local import open_ice
from research.teamplay import observe

from . import skater

ROSTER = np.array([1] + [0] * 9)


def start(ice, q, across, origin=0.0, pace=3.45, height=0.04, front=3.16):
    b = np.zeros((10, 48), "f")
    b[0] = q["b"][159, 0]
    a = np.zeros((10, 2), "f")
    a[0] = q["extra"][159, 0, :2]
    f = np.zeros(12, "f")
    right, nose = geometry.body_axes(b)
    right = right[0] * b[0, 1]
    f[[4, 6]] = b[0, [4, 6]] + nose[0] * front + right * origin
    f[5] = height
    f[[7, 9]] = nose[0] * pace + right * across
    return ice.begin(f, b, np.array([0, 0, 0, 1, 0, 0, 0], "f"), a)


def load_pose(path):
    # Reuse a single pose of our simulated skater in the public Pupil B play.
    if (
        path.stat().st_size != 11600961
        or sha256(path.read_bytes()).hexdigest()
        != "a9b7756966e9c6b47192fcfb53fc699aeee31d6510ce44b0664f6fdd3a6bd3f7"
    ):
        raise ValueError("Use pupil-b-greedy.zip from the public pupil-b release.")
    with zipfile.ZipFile(path) as z:
        info = z.getinfo("1v1-G097-4749/tape.npz")
        if info.file_size > 32 * 1024 * 1024:
            raise ValueError("Unexpected practice tape")
        with np.load(io.BytesIO(z.read(info)), allow_pickle=False) as d:
            q = {k: d[k] for k in ("b", "extra")}
    if q["b"].shape != (481, 10, 48) or q["extra"].shape[:2] != (481, 10) or q["extra"].shape[-1] < 2:
        raise ValueError("Use the public Pupil B greedy tape")
    if not all(np.isfinite(a).all() for a in q.values()):
        raise ValueError("Non-finite pose")
    return q


def first_other(orders, reference, part):
    changed = np.any(abs(orders[:, 0, part] - reference[:, 0, part]) > 0.02, 1)
    return int(np.argmax(changed)) if changed.any() else None


def roll(ice, z, body, folder, name, across, reach=0.0, speed=3.45, steps=90, reference=None):
    if body is not None:
        body.reset()
    speed0 = speed
    pose = start(ice, z, across, reach, speed)
    cmd = pose.hold()
    poses = [pose]
    samples = []
    orders = []
    for j in range(steps):
        o, r = observe(pose.b, poses[max(j - 3, 0)].b, pose.f[4:10], ROSTER, 0, j, steps)
        a = body.step(o, r)[0] if body is not None else reference[j, 0, :8]
        cmd[0, :8] = a
        orders.append(cmd.copy())
        pose, raw = ice.interval(timing(j), cmd)
        poses.append(pose)
        samples.append(raw.copy())
    tape = dict(
        b=np.stack([p.b for p in poses]),
        f=np.stack([p.f for p in poses]),
        commands=np.array(orders),
        ticks=np.concatenate(samples),
    )
    t = tape["ticks"]
    full, events = score.samples(poses, t)
    own = score.custody(t[:, 4:10], full, events) == 0
    hit = (events[:, 0, 0] > 0.5) & (events[:, 0, 1] > 0.001)
    a = folder / name
    a.mkdir()
    np.savez_compressed(a / "tape.npz", **tape)
    meta = dict(
        start="Open ice drill",
        roles=ROSTER.tolist(),
        goal=0,
        summary=dict(held=int(own.sum()), hit=int(hit.sum())),
    )
    (a / "score.json").write_text(json.dumps(meta))
    right, forward = geometry.body_axes(full)
    lateral = ((t[:, [4, 6]] - full[:, 0][:, [4, 6]]) * right[:, 0]).sum(1)
    fore = hit & (events[:, 0, 5] > 0)
    back = hit & (events[:, 0, 4] > 0)
    at = np.where(own & hit)[0]
    span = np.ptp(lateral[at]) if len(at) else 0.0
    cuts = np.flatnonzero(np.diff(np.r_[0, own, 0])).reshape(-1, 2)
    longest = max((b - a for a, b in cuts if hit[a:b].any()), default=0)
    speed = np.hypot(full[:, 0, 11], full[:, 0, 13])
    actions = tape["commands"]
    report = dict(
        name=name,
        across=across,
        initialOffset=reach,
        passSpeed=speed0,
        hits=int(hit.sum()),
        controlled=int(own.sum()),
        movingOver3=int((own & (speed > 3.0)).sum()),
        uninterrupted=int(longest),
        fore=int((fore & own).sum()),
        back=int((back & own).sum()),
        span=round(float(span), 3),
        first=int(at[0]) if len(at) else None,
    )
    if reference is not None:
        report.update(
            firstSkateChange=first_other(actions, reference, slice(0, 5)),
            firstStickChange=first_other(actions, reference, slice(5, 8)),
        )
    return report, actions


BASIC = [(-2.2, 0.0, 3.45), (-1.0, 0.0, 3.45), (0.0, 0.0, 3.45), (1.0, 0.0, 3.45), (2.2, 0.0, 3.45)]
CHANGED = [
    (v * side, x * side, pace)
    for v, x, pace in ((1.6, 0.35, 2.95), (2.9, -0.34, 3.85), (0.65, 0.7, 4.1), (3.8, -0.60, 2.28))
    for side in (-1.0, 1.0)
]


def main(argv=None):
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=Path("local/response"))
    p.add_argument("--archive", type=Path, default=Path("local/pupil-b-greedy.zip"))
    p.add_argument("--variant", choices=["recovery", "joint", "wrist"], default="joint")
    p.add_argument("--basic", action="store_true")
    a = p.parse_args(argv)
    torch.set_num_threads(1)
    z = load_pose(a.archive)

    def agent():
        # Player.reset advances the random seed on each shift. Start a fresh one per feed.
        return skater(a.weights, seed=37, variant=a.variant).pupil

    folder = a.out
    folder.mkdir(parents=True, exist_ok=False)
    results = []
    with open_ice(folder / "ctu") as ice:
        control, fixed = roll(ice, z, agent(), folder, "straight", 0.0)
        for i, (v, x, pace) in enumerate(BASIC if a.basic else CHANGED):
            for tag, body in [("frozen", None), ("seeing", agent())]:
                row, orders = roll(ice, z, body, folder, tag + "-" + str(i), v, x, pace, reference=fixed)
                if tag == "frozen" and not np.array_equal(orders[:, 0, :8], fixed[:, 0, :8]):
                    raise ValueError("Open loop did not follow the reference")
                results.append(row)
            print(i, v, x, pace, *(r["movingOver3"] for r in results[-2:]), flush=True)
    for tag in ["frozen", "seeing"]:
        selected = [r for r in results if r["name"].startswith(tag)]
        print(
            tag,
            len(selected),
            "feeds, seconds held",
            sum(r["controlled"] for r in selected) / 100,
            "moving above 3 m/s",
            sum(r["movingOver3"] for r in selected) / 100,
        )
    (folder / "report.json").write_text(
        json.dumps(dict(variant=a.variant, reference=control, feeds=results), indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
