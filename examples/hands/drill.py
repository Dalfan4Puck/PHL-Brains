"""Isolate grip and face exchange with a fixed skate and identical starts in local CTU."""

import math
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from examples.retrieval.calibrate import TrainingIce, seed
from phl_brains import CONTROLS, compile_brain
from phl_brains.ctu import geometry, install, score, series, skater
from phl_brains.ctu.geometry import blade, body_axes, flat, length, vector
from phl_brains.ctu.protocol import timing

ROLES = np.array([1] + [0] * 9)
LABELS = (
    "controlled",
    "near",
    "both_faces",
    "changes",
    "face_changes",
    "yaw_flips",
    "max_roll_step",
    "peak_height",
    "blade_span",
    "puck_span",
    "peak_tip_speed",
)


def start(ice, j, key):
    """Balance both hands and both sides of the body at 5.7 to 7.8 m/s."""
    rng = np.random.default_rng([key, j])
    side = -1 if j % 4 < 2 else 1
    hand = 1 - 2 * (j % 2)
    p = seed(ice, hand)
    v = float(rng.uniform(5.7, 7.8))
    pitch = float(rng.uniform(37, 50))
    yaw = -float(rng.uniform(5, 21)) if side < 0 else float(rng.uniform(31, 52))
    notch = int(rng.choice([-2, -1, 0, 1, 2]))
    u = p.hold()
    u[0, 5:8] = [hand * notch, pitch, yaw * hand]
    for _ in range(6):
        p, _ = ice.interval(10, u)
    b = p.b.copy()
    f = p.f.copy()
    b[0, 13] = b[0, 31] = v
    b[0, 15] = 0
    b[0, 17] = rng.uniform(0.4, 1.0)
    center = blade(b[:1])[0][0]
    a = math.radians(12.5 * hand * notch)
    toward = geometry.rot(b[0, 25:29], [math.cos(a), math.sin(a), 0]) * hand * (-side)
    toward[1] = 0
    toward /= max(1e-6, length(toward))
    f[4:7] = center + toward * rng.uniform(0.17, 0.25)
    f[5] = 0.076
    f[7:10] = [0, 0, v] - toward * rng.uniform(0.0, 0.9)
    f[9] += rng.uniform(-0.65, 0.85)
    p = ice.begin(f, b, p.spin, p.aim)
    return p.f.copy(), p.b.copy(), p.spin.copy(), p.aim.copy()


def trial(ice, brain, pose):
    p = ice.begin(*pose)
    frames = [p]
    blocks = []
    wrist = []
    # Established control and a straight heading. The fixed drill ignores skating overrides.
    memory = (0.0, 1.0, 9.0, float(p.aim[0, 0]), float(p.aim[0, 1]), 0.0, 0.0, 0.0)
    for k in range(45):
        u = p.hold()
        u[0, :5] = [0, 1, 0, 0, 0]
        obs = skater.view(p.b, p.b, p.f[4:10], ROLES, 0, u[0], k + 100, 900)
        decision = brain.step(obs, memory)
        for i in [5, 6, 7]:
            if CONTROLS[i] in decision.assigned:
                u[0, i] = decision.controls[CONTROLS[i]]
        memory = decision.memory
        n = timing(k)
        p, raw = ice.interval(n, u, {0: np.repeat(u[0:1, 5:8], n, axis=0)})
        blocks.append(raw)
        frames.append(p)
        wrist.append(u[0, 5:8])
    raw = np.vstack(blocks)
    bodies, hits = score.samples(frames, raw)
    b = bodies[:, 0]
    disk = raw[:, 4:10]
    own = score.custody(disk, bodies, hits) == 0
    tip = blade(b)[0]
    axes = body_axes(b)
    stick = vector(flat(tip - b[:, 4:7]), *axes)
    puck = vector(flat(disk[:, :3] - b[:, 4:7]), *axes)
    near = (
        (length(tip - disk[:, :3]) < 0.88)
        & (length(flat(disk[:, 3:6] - b[:, 11:14])) < 8)
        & (disk[:, 1] < 0.5)
    )
    together = (abs(stick[:, 0]) > 0.25) & (abs(puck[:, 0]) > 0.25) & (stick[:, 0] * puck[:, 0] > 0)
    changes = np.sum(np.diff(np.sign(puck[own & together, 0])) != 0)
    back = hits[:, 0, 4] > 0
    fore = hits[:, 0, 5] > 0
    face = back[own & (back != fore)]
    swaps = np.sum(np.diff(face) != 0)
    w = np.asarray(wrist)
    yaw = np.diff(w[:, 2])
    flips = np.sum((yaw[:-1] * yaw[1:] < 0) & (abs(yaw[:-1]) > 2) & (abs(yaw[1:]) > 2))
    at = np.cumsum([timing(k) for k in range(45)]) - 1
    position = np.column_stack([stick[:, 0], stick[:, 1], tip[:, 1]])[at]
    stats = np.array(
        [
            own.sum(),
            near.sum(),
            np.any(own & back) and np.any(own & fore),
            changes,
            swaps,
            flips,
            np.max(abs(np.diff(w[:, 0]))),
            np.max(position[:, 2]),
            np.ptp(position[:, 0]),
            np.ptp(puck[at, 0]),
            30 * np.max(length(np.diff(position, axis=0))),
        ]
    )
    # Local 100 Hz trace, without any game metadata.
    front = body_axes(b)[1]
    trace = np.column_stack(
        [
            stick,
            puck,
            tip[:, 1],
            disk[:, 1],
            own,
            near,
            back,
            fore,
            b[:, [4, 6, 11, 13]],
            front,
            tip,
            b[:, 3],
            disk,
        ]
    )
    return stats, trace, w


def summarize(title, z):
    print(f"{title} · {len(z)} starts · mean {np.mean(z[:, 0]):.2f}/150 controlled ticks")
    print(
        f"  both contact faces {np.sum(z[:, 2] > 0)} · across {np.sum(z[:, 3] >= 1)} · across and back {np.sum(z[:, 3] >= 2)}"
    )
    print(
        f"  median lift {np.median(z[:, 7]):.2f} m · median peak relative tip speed {np.median(z[:, 10]):.2f} m/s"
    )
    print(
        f"  consecutive large yaw reversals {int(z[:, 5].sum())} · largest roll change {int(z[:, 6].max())}"
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("brains", type=Path, nargs="+", help="One or more .brain.json files")
    parser.add_argument("--seed", type=int, default=9507)
    parser.add_argument("--starts", type=int, default=128)
    parser.add_argument("--out", type=Path, help="Optional new folder for 100 Hz motion and 30 Hz requests")
    a = parser.parse_args()
    if a.seed < 0 or not 4 <= a.starts <= 2000 or a.starts % 4:
        parser.error("Use a nonnegative seed and 4 to 2000 starts in multiples of four")
    players = [compile_brain(p.read_bytes()) for p in a.brains]
    version = series.cached_version("B1692")
    runtime, _ = install.installed(version)
    if a.out:
        if a.out.resolve().is_relative_to(install.CACHE) or a.out.resolve().is_relative_to(series.ROOT):
            parser.error("Write traces outside the package and the game cache")
        a.out.mkdir(parents=True, exist_ok=False)
    with (
        TemporaryDirectory() as directory,
        TrainingIce(runtime, version.ctu, Path(directory) / "train") as ice,
    ):
        poses = [start(ice, j, a.seed) for j in range(a.starts)]
        for number, player in enumerate(players):
            stats, trace, wrist = map(np.stack, zip(*(trial(ice, player, p) for p in poses)))
            summarize(player.name + " " + player.digest[:12], stats)
            if a.out:
                with (a.out / f"{number:02d}.npz").open("xb") as f:
                    np.savez_compressed(f, stats=stats, trace=trace, wrist=wrist)


if __name__ == "__main__":
    main()
