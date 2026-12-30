"""Does this skater use an incoming puck's motion? Change the puck, keep the skater fixed.

Current feedback vs observing the original puck route for five decisions,
with identical pose, own sensors, weights, random seed and active physics.
"""

import json
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np

from phl_brains.ctu import geometry, protocol, score
from research.teamplay import checked, observe

from . import skater

FILE = "deflections1.npz"
DIGEST = "7c21d8b0b6fa6861fa757a0318b3ef7b408537db66b92feb9c67b9f4725669c5"
ROLES = [1] + [0] * 9
LAG = 5
STEPS = 36


def samples(folder):
    path = Path(folder) / FILE
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Wrong deflection starts. See research/response/INCOMING.md")
    with np.load(path, allow_pickle=False) as f:
        b, p, m = f["body"], f["puck"], f["sample"]
    if b.shape != (30, 4, 48) or p.shape != (30, 6) or m.shape != (30, 3):
        raise ValueError("Expected four past and current poses and one current puck per trial")
    if not np.isfinite(b).all() or not np.isfinite(p).all():
        raise ValueError("Non-finite snapshot")
    return b, p, m


def restore(body, puck, dv):
    # Four measured poses including the opening, one skater, no opponent.
    b = np.zeros((4, 10, 48), "f")
    b[:, 0] = body
    protocol.validate(b[-1])
    f = np.zeros(12, "f")
    f[4:10] = puck
    right = geometry.body_axes(b[-1])[0][0]
    f[[7, 9]] += dv * right
    spin = np.zeros(7, "f")
    spin[3] = 1
    return b, f, spin, protocol.angles(b[-1]), right


def summary(control, contact, speed):
    """Durations are 100 Hz physics ticks. Control must start at a real impulse."""
    good = np.flatnonzero(control & contact)
    first = int(good[0]) if len(good) else len(control)
    held = int(np.argmax(np.r_[~control[first:], True]))
    return {
        "hit": int(first < 55),
        "touch": first,
        "held": held,
        "clean": int(first < 55 and held >= 50),
        "own": int(control.sum()),
        "moving": int((control & (speed >= 4.0)).sum()),
    }


def reset(actor, seed):
    # Reuse weights only. Reset all recurrent state and the random stream.
    network = actor.pupil.base.who if hasattr(actor, "pupil") else actor
    network.seed = seed
    network.shifts = 0
    actor.reset()


def first_decision(actor, seed, body, puck, dv):
    reset(actor, seed)
    b, f, _, _, _ = restore(body, puck, dv)
    obs, roles = observe(b[-1], b[0], f[4:10], ROLES, 0, 0, 210)
    return checked(actor.step(obs, roles), roles)[0].copy()


def controller(folder, variant, brain):
    if brain is None:
        return skater(folder, "teacher", 0, variant)
    from research.brain import apprentice, player

    print("Night settings, stored style, SHA-256", sha256(Path(brain).read_bytes()).hexdigest())
    return player.Player(brain, seed=0, **apprentice.NIGHT)


def inspect(folder, variant, count, brain=None):
    """CPU only. Compare immediate commands without generating the result of a touch."""
    import torch

    torch.set_num_threads(1)
    b, p, ids = samples(folder)
    actor = controller(folder, variant, brain)
    hands = feet = 0
    for ix in range(count):
        n, k, i = map(int, ids[ix])
        seed = n * 283 + ix % 3
        left, right = [first_decision(actor, seed, b[ix], p[ix], dv) for dv in (-2.0, 2.0)]
        hands += int(np.max(abs(left[5:] - right[5:])) > 0.001)
        feet += int(np.any(left[:5] != right[:5]))
        print(f"G{n:03d}-{k}-{i} | yaw {left[7]:+6.2f} to {right[7]:+6.2f} | roll {left[5]:+.0f} to {right[5]:+.0f}")
    print(f"First decision changed hands in {hands}/{count}, feet in {feet}/{count}. This checks command sensitivity only.")


def sample(ice, history, puck, actor, seed, delta, dest, key, unseen=None):
    reset(actor, seed)
    b, f, spin, extra, right = restore(history, puck, delta)
    pose = ice.begin(f, b[-1], spin, extra)
    if np.linalg.norm(pose.f[4:10] - f[4:10]) > 0.022 or np.max(abs(pose.b[0, 4:7] - history[-1, 4:7])) > 0.001:
        raise ValueError("Failed to restore the opening")
    cmd = pose.hold()
    orders = []
    frames = [pose]
    raw = []
    for j in range(STEPS):
        prev = frames[j - 3].b if j >= 3 else b[j]
        # Use identical source poses at time zero. Later, use the simulation.
        # In the delay condition the skater still feels its own real stick.
        disk = f[4:10] if j == 0 else pose.f[4:10]
        if unseen is not None and j < LAG:
            disk = puck if j == 0 else unseen[j, 4:10]
        obs, roles = observe(b[-1] if j == 0 else pose.b, prev, disk, ROLES, 0, j, 210)
        order = checked(actor.step(obs, roles), roles)
        cmd[0, :8] = order[0]
        orders.append(cmd.copy())
        pose, rows = ice.interval(protocol.timing(j), cmd)
        raw.append(rows.copy())
        frames.append(pose)
    x = np.stack([q.b for q in frames])
    p = np.stack([q.f for q in frames])
    z = np.concatenate(raw)
    state, h = score.samples(frames, z)
    own = score.custody(z[:, 4:10], state, h) == 0
    tap = (h[:, 0, 0] > 0.5) & (h[:, 0, 1] > 0.003)
    speed = np.linalg.norm(state[:, 0][:, [11, 13]], axis=1)
    blade = geometry.blade(x)[0][:, 0]
    lateral = (blade[LAG, [0, 2]] - x[0, 0, [4, 6]]) @ right
    m = summary(own, tap, speed)
    m.update(tip=float(lateral), dv=delta)
    if dest is not None:
        d = dest / key
        d.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(d / "tape.npz", b=x, f=p, ticks=z, commands=np.stack(orders))
        (d / "score.json").write_text(
            json.dumps(
                {
                    "start": key,
                    "goal": 0,
                    "controlled": [0],
                    "roles": ROLES,
                    "case": m,
                    "teams": [{"shots": 0, "targets": 0, "gf": 0}] * 2,
                    "events": [],
                },
                allow_nan=False,
            ),
            encoding="utf8",
        )
    return p, m, np.stack(orders)[:, 0, :8]


def run(out, folder, variant, count, brain=None):
    import torch

    from research.flight.local import open_ice

    torch.set_num_threads(1)
    bodies, pucks, ids = samples(folder)
    actor = controller(folder, variant, brain)
    out.mkdir(parents=True, exist_ok=False)
    cases = []
    with open_ice(out / "ice") as ice:
        for ix in range(count):
            n, k, i = map(int, ids[ix])
            key = f"G{n:03d}-{k}-{i}"
            seed = n * 283 + ix % 3
            args = ice, bodies[ix], pucks[ix], actor, seed
            center, _, normal = sample(*args, 0.0, None, key)
            row = {"key": key, "seed": seed}
            for where, change in [("left", -2.0), ("right", 2.0)]:
                _, row[where], _ = sample(*args, change, out / where, key)
                _, row[where + "-late"], actions = sample(*args, change, out / (where + "-late"), key, center)
                if not np.array_equal(actions[0], normal[0]):
                    raise ValueError("The delayed player began with different commands")
            cases.append(row)
            print(key, "complete", flush=True)
    report = {"variant": variant, "pairs": len(cases), "cases": cases}
    if brain is not None:
        report.update(variant="night", brain=sha256(Path(brain).read_bytes()).hexdigest())
    for suffix, label in [("", "current"), ("-late", "delayed")]:
        all_runs = [q[side + suffix] for q in cases for side in ("left", "right")]
        change = [q["right" + suffix]["tip"] - q["left" + suffix]["tip"] for q in cases]
        stats = {k: sum(m[k] for m in all_runs) for k in ("hit", "clean", "moving", "held", "own")}
        stats.update(correct=sum(v > 0.003 for v in change), meanDifferenceMetres=float(np.mean(change)))
        report[label] = stats
        print(label, stats)
    (out / "deflections.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


def main():
    p = ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--inspect", action="store_true", help="First command only. No game or CTU needed.")
    p.add_argument("--weights", type=Path, default=Path("local/response"))
    who = p.add_mutually_exclusive_group()
    who.add_argument("--variant", choices=("read", "incoming"), default="incoming")
    who.add_argument("--brain", type=Path, help="Standalone brain NPZ using the Night settings and its stored style")
    p.add_argument("--count", type=int, default=30)
    a = p.parse_args()
    if not 1 <= a.count <= 30 or (a.out is not None and a.out.exists()):
        p.error("Use --count 1 to 30 and an unused directory")
    if a.inspect:
        return inspect(a.weights, a.variant, a.count, a.brain)
    run(a.out, a.weights, a.variant, a.count, a.brain)


if __name__ == "__main__":
    main()
