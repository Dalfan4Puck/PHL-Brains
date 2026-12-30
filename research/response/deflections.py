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


class Goalies:
    """Diagnostic home poses. View changes only sensors. One and two change the physics too."""

    def __init__(self, mode):
        from .__main__ import situations

        if mode not in ("view", "one", "two"):
            raise ValueError("Choose view, one or two")
        self.mode = mode
        self.seats = [9] if mode == "one" else [4, 9]
        lineup = {q.id: q for q in situations("1v1")}
        home = []
        for seat in self.seats:
            if mode == "view":
                home.append(lineup["1v1-G079-9583"].b[-1, seat].copy())
                continue
            source = "1v1-G064-7571" if seat == 4 else "1v1-G101-25499"
            row = lineup[source].b[-1, seat].copy()
            # Move body and stick together to one metre in front of the goal line.
            move = np.array([0, (1 if seat == 9 else -1)*(geometry.NET-1)]) - row[[4, 6]]
            row[[4, 6]] += move
            row[[22, 24]] += move
            row[11:17] = row[29:35] = 0
            row[18] = 0
            home.append(row)
        self.home = np.stack(home)
        self.roles = list(ROLES)
        for seat in self.seats:
            self.roles[seat] = 3

    def place(self, body):
        current = body.copy()
        current[..., self.seats, :] = self.home
        return current


def sight(actor, body, previous, disk, j):
    lineup = getattr(actor, "goalies", None)
    if lineup is None:
        return observe(body, previous, disk, ROLES, 0, j, 210)
    if lineup.mode == "view":
        body, previous = lineup.place(body), lineup.place(previous)
    return observe(body, previous, disk, lineup.roles, 0, j, 210)


def restore(body, puck, dv, lineup=None):
    # Four measured poses including the opening, one skater, no opponent.
    b = np.zeros((4, 10, 48), "f")
    b[:, 0] = body
    if lineup is not None and lineup.mode != "view":
        b = lineup.place(b)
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


class Reference:
    """Use the native house wrists. Link changes exactly the controls assigned by Pair."""

    def __init__(self, variant, folder):
        from phl_brains.ctu import assets, house

        self.name = variant
        weights = Path(folder) / assets.NAME
        self.team = house.load(weights if weights.is_file() else None)
        self.link = None
        if variant == "link":
            from research.teamplay.link.skater import Link

            self.link = Link("finish")

    def begin(self, b, puck, spin):
        import torch

        from phl_brains.ctu import openings, skater
        from research.brain.house import PAST

        # No puck history in the fixture. Pad with the opening puck visible to the player.
        history = np.concatenate([np.repeat(b[:1], PAST - len(b), axis=0), b])
        f = np.zeros((PAST, 12), "f")
        f[:, 0] = f[:, 2] = np.arange(1 - PAST, 1)
        f[:, 4:10] = puck
        play = openings.Opening("reception", "practice", 0, f, history, np.asarray(ROLES, "i4"), spin.copy(), "1v0")
        with torch.inference_mode():
            self.team.skating.assign(1)
            self.team.begin(play)
        self.entry = skater.Pair(play, [self.link], 210) if self.link is not None else None

    def decision(self, pose, puck, b, j):
        import torch

        f = pose.f.copy()
        f[0] = f[2] = j
        f[4:10] = puck
        shown = protocol.Frame(f, pose.spin.copy(), b.copy(), pose.extra.copy())
        with torch.inference_mode():
            u = self.team.step(shown)
            path = self.team.skating.wrists(shown, j, u)
        if self.entry is not None:
            u, path = self.entry.apply(shown, u, path, j)
        return u, path


def reset(actor, seed):
    if isinstance(actor, Reference):
        return
    # Reuse weights only. Reset all recurrent state and the random stream.
    network = actor.pupil.base.who if hasattr(actor, "pupil") else actor
    network.seed = seed
    network.shifts = 0
    actor.reset()


def first_decision(actor, seed, body, puck, dv):
    reset(actor, seed)
    b, f, spin, extra, _ = restore(body, puck, dv, getattr(actor, "goalies", None))
    if isinstance(actor, Reference):
        actor.begin(b, f[4:10], spin)
        pose = protocol.Frame(f, spin, b[-1], np.pad(extra, ((0, 0), (0, 10))))
        return actor.decision(pose, f[4:10], b[-1], 0)[0][0, :8].copy()
    obs, roles = sight(actor, b[-1], b[0], f[4:10], 0)
    return checked(actor.step(obs, roles), roles)[0].copy()


def controller(folder, variant, brain, correction=None):
    if variant in ("house", "link"):
        return Reference(variant, folder)
    if brain is None:
        return skater(folder, "teacher", 0, variant)
    from research.brain import apprentice, player

    print("Stored style,", variant if variant in ("feel", "assisted") else "night", "SHA-256", sha256(Path(brain).read_bytes()).hexdigest())
    settings = dict(apprentice.NIGHT)
    if variant == "feel":
        settings["numb"] = False
    base = player.Player(brain, seed=0, **settings)
    if correction is not None:
        from .missing import attach

        base.correction = attach(base.brain, brain, correction)
    if variant == "assisted":
        from . import verify
        from .course import Cover
        from .incoming import InPlay, Receive

        root = verify(folder, incoming=True)
        return InPlay(Receive(Cover(base), root), root)
    if variant.startswith("lesson-"):
        from .teacher import Incoming

        base.teacher = Incoming(seat=0, weights=folder, settle=int(variant[7:]))
    if variant.startswith("goalies-"):
        base.goalies = Goalies(variant[8:])
    return base


def inspect(folder, variant, count, brain=None, correction=None):
    """CPU only. Compare immediate commands without generating the result of a touch."""
    import torch

    torch.set_num_threads(1)
    b, p, ids = samples(folder)
    actor = controller(folder, variant, brain, correction)
    hands = feet = 0
    for ix in range(count):
        n, k, i = map(int, ids[ix])
        seed = n * 283 + ix % 3
        left, right = [first_decision(actor, seed, b[ix], p[ix], dv) for dv in (-2.0, 2.0)]
        hands += int(np.max(abs(left[5:] - right[5:])) > 0.001)
        feet += int(np.any(left[:5] != right[:5]))
        print(f"G{n:03d}-{k}-{i} | yaw {left[7]:+6.2f} to {right[7]:+6.2f} | roll {left[5]:+.0f} to {right[5]:+.0f}")
    print(f"First decision changed hands in {hands}/{count}, feet in {feet}/{count}. This checks command sensitivity only.")


def lesson(teacher, history, current, disk, aim, j):
    from research.brain.see import compact

    if j == 0:
        body, flag, hand = compact(history)
        return teacher.begin(0, np.repeat(disk[None], len(history), axis=0), body, flag, hand[-1], ROLES, aim)
    body, flag, _ = compact(current[None])
    return teacher.step(0, disk, body[0], flag[0], aim)


def sample(ice, history, puck, actor, seed, delta, dest, key, unseen=None):
    reset(actor, seed)
    lineup = getattr(actor, "goalies", None)
    b, f, spin, extra, right = restore(history, puck, delta, lineup)
    pose = ice.begin(f, b[-1], spin, extra)
    if np.linalg.norm(pose.f[4:10] - f[4:10]) > 0.022 or np.max(abs(pose.b[0, 4:7] - history[-1, 4:7])) > 0.001:
        raise ValueError("Failed to restore the opening")
    cmd = pose.hold()
    orders = []
    advised = []
    frames = [pose]
    raw = []
    for j in range(STEPS):
        prev = frames[j - 3].b if j >= 3 else b[j]
        # Use identical source poses at time zero. Later, use the simulation.
        # In the delay condition the skater still feels its own real stick.
        disk = f[4:10] if j == 0 else pose.f[4:10]
        if unseen is not None and j < LAG:
            disk = puck if j == 0 else unseen[j, 4:10]
        current = b[-1] if j == 0 else pose.b
        wrist = None
        if isinstance(actor, Reference):
            if j == 0:
                actor.begin(b, disk, spin)
            cmd, wrist = actor.decision(pose, disk, current, j)
        else:
            obs, roles = sight(actor, current, prev, disk, j)
            order = checked(actor.step(obs, roles), roles)
            cmd[0, :8] = order[0]
            if hasattr(actor, "teacher"):
                offer, on = lesson(actor.teacher, b, current, disk, pose.aim, j)
                advised.append(int(on))
                if on:
                    cmd[0, :8] = offer
        orders.append(cmd.copy())
        pose, rows = ice.interval(protocol.timing(j), cmd, wrist)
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
    if advised:
        m["used"] = advised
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
                    "roles": ROLES if lineup is None or lineup.mode == "view" else lineup.roles,
                    "goalies": lineup.mode if lineup else "none",
                    "case": m,
                    "teams": [{"shots": 0, "targets": 0, "gf": 0}] * 2,
                    "events": [],
                },
                allow_nan=False,
            ),
            encoding="utf8",
        )
    return p, m, np.stack(orders)[:, 0, :8]


def run(out, folder, variant, count, brain=None, correction=None, *, actor=None):
    import torch

    from research.flight.local import open_ice

    torch.set_num_threads(1)
    bodies, pucks, ids = samples(folder)
    if actor is None:
        actor = controller(folder, variant, brain, correction)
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
        name = "night-incoming" if variant == "assisted" else "night"
        if variant == "feel":
            name = "night-feel"
        if variant.startswith(("lesson-", "goalies-")):
            name = "night-" + variant
        if correction is not None:
            name += "-corrected"
            report["correction"] = sha256(Path(correction).read_bytes()).hexdigest()
        report.update(variant=name, brain=sha256(Path(brain).read_bytes()).hexdigest())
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
    who.add_argument("--variant", choices=("read", "incoming", "house", "link"), default="incoming")
    who.add_argument("--brain", type=Path, help="Standalone brain NPZ using the Night settings and its stored style")
    option = p.add_mutually_exclusive_group()
    option.add_argument("--lesson", type=int, help="Use the teacher on arrivals plus up to N close decisions, 0..30")
    option.add_argument("--goalies", choices=["view", "one", "two"],
                        help="view changes observations only, one or two adds actual stationary goalies")
    option.add_argument("--correction", type=Path, help="Optional neural correction for missing players, see MISSING.md")
    option.add_argument("--feel", action="store_true", help="Let a Night brain feel its own stick on approach")
    option.add_argument("--with-incoming", action="store_true", help="Add Incoming to the specified --brain")
    p.add_argument("--count", type=int, default=30)
    a = p.parse_args()
    if not 1 <= a.count <= 30 or (a.out is not None and a.out.exists()):
        p.error("Use --count 1 to 30 and an unused directory")
    if a.lesson is not None:
        if not a.brain or a.inspect or not 0 <= a.lesson <= 30:
            p.error("--lesson 0..30 requires --brain and --out")
        a.variant = f"lesson-{a.lesson}"
    if a.goalies:
        if not a.brain:
            p.error("--goalies requires --brain")
        a.variant = "goalies-" + a.goalies
    if a.correction and not a.brain:
        p.error("--correction requires --brain")
    if a.feel:
        if a.brain is None:
            p.error("--feel requires --brain")
        a.variant = "feel"
    if a.with_incoming:
        if a.brain is None:
            p.error("--with-incoming requires --brain")
        a.variant = "assisted"
    if a.inspect:
        return inspect(a.weights, a.variant, a.count, a.brain, a.correction)
    run(a.out, a.weights, a.variant, a.count, a.brain, a.correction)


if __name__ == "__main__":
    main()
