"""Train one of two reacting opponents on native practice ice.

Play to the first close reading of an opposing carry. Repeat the opening and
every earlier input, including those of both skaters. On each alternative
give both players their own recurrent memories back. The only intervention
is up to eight skating commands or a single wrist request from the chosen skater. Re-evaluate both skaters
on every new frame, including through any change of possession. Keep two
independent passes without an intervention to measure variation.
"""

from pathlib import Path
from collections import deque, Counter
from contextlib import ExitStack
from time import monotonic
import argparse
import numpy as np
import torch
from phl_brains import FIELDS
from phl_brains.ctu import geometry as g, protocol, score, skater
from research.brain import openings
from . import entry, pool, run, review, outlet, rescue, settle

FIELDS_OUT = (
    "held clean direct emergency separate simultaneous got own them lastOwn lastThem "
    "moving breakaway turn shotDanger progress clearance goal contact tied stable chips "
    "clock wasBehind lateHit lateClear pace posture minimum reach wall crowded exit openingSpeed"
).split()
HORIZON = 36
ROLES = np.array([1, 0, 0, 0])


def outcome(frames, raw, start, side):
    """Credit a direct takeaway only after actual control by the initial carrier."""
    b, h = score.samples(frames, raw)
    i, j = side, 5 - side
    sign = 1 if i == 0 else -1
    puck = raw[:, 4:10]
    owner = score.custody(puck, b, h)
    mine = owner == i
    enemy = owner == j
    touch = (h[:, :, 0] > 0.5) & (h[:, :, 1] > 0.003)
    block = (h[:, :, 6:8] > 0).any((1, 2))
    goal = np.array([0, -sign * g.NET])
    line = goal - g.flat(puck[:, :3])
    depth = g.length(line)
    speed = (g.flat(puck[:, 3:]) * line).sum(1) / depth.clip(0.1)
    rival = g.flat(b[:, j, 4:7])
    me = g.flat(b[:, i, 4:7])
    axis = g.unit(goal - rival)
    behind = ((rival - me) * axis).sum(1) > 0.65
    fast = (g.flat(b[:, j, 11:14]) * axis).sum(1) > 2.7
    pace = g.length(g.flat(b[:, i, 11:14]))
    other = g.length(g.blade(b[:, j])[0] - puck[:, :3])
    ours = g.length(g.blade(b[:, i])[0] - puck[:, :3])
    hits = [
        r
        for r in review.disruptions(enemy, mine, touch[:, i], block, depth, speed, behind)
        if r["tick"] >= start
    ]
    clear = []
    for r in hits:
        t = r["tick"]
        u = t + 29
        relief = (
            u < len(mine)
            and not enemy[t : u + 1].any()
            and other[u] > 1.4
            and depth[u] >= depth[t - 1]
            and speed[u] <= 0
        )
        if relief and not r["held"]:
            clear.append(r)

    def span(mask):
        spans = review.bursts(mask[start:])
        return int((spans[:, 1] - spans[:, 0]).max(initial=0))

    def fraction(mask):
        return mask[start:].mean()

    per = span(mine)
    left = touch[:, i] & mine
    last = slice(max(start, len(puck) - 30), None)
    return np.array(
        [
            per >= 50,
            any(r["held"] for r in hits),
            bool(hits),
            any(r["beaten"] and r["held"] for r in hits),
            bool(clear),
            any(touch[r["tick"], j] for r in hits),
            mine[start:].any(),
            fraction(mine),
            fraction(enemy),
            mine[last].mean(),
            enemy[last].mean(),
            fraction(mine & (pace >= 4)),
            fraction(behind & fast & enemy & (depth < 25)),
            fraction(behind & enemy & fast),
            fraction((speed > 5) & (depth < 20) & ~mine),
            depth[-1] - depth[start],
            (other[last] - ours[last]).clip(-2, 2).mean(),
            raw[-1, 11] * sign,
            touch[start:, i].any(),
            fraction(touch[:, i] & touch[:, j]),
            min(per, 80) / 80,
            span(left) >= 50,
            len(puck) - start,
            behind[max(0, start - 1)],
            any(r["beaten"] for r in hits),
            any(r["beaten"] for r in clear),
            (pace[last].clip(0, 12)).mean(),
            fraction(g.length(me - rival) < 1.25),
            np.where(enemy[start:], ours[start:], 9.0).min(),
            fraction(enemy & (ours < 0.7)),
            fraction(g.board(me)[0] < 0.62),
            fraction((pace < 1.0) & (g.length(me - rival) < 1.5)),
            fraction(mine & (pace > 4) & (other > 1.6) & (g.length(me - rival) > 2.4)),
            np.linalg.norm(g.flat(b[start, i, 11:14] - puck[start, 3:6])),
        ],
        dtype="f",
    )


class Ice:
    """Replay the prefix exactly. The goalie inputs are held in these lessons only."""

    def __init__(self, ice, op, duration=90):
        self.ice, self.op = ice, op
        self.duration = duration
        self.lag = deque(op.b[-skater.LAG - 1 : -1], maxlen=skater.LAG)
        self.frames = [op.reset(ice)]
        self.raw = []
        self.commands = []

    def step(self, pair, prior=None):
        pose = self.frames[-1]
        n = len(self.commands)
        if prior is None:
            u = pose.hold().copy()
            for slot in (0, 5):
                view = skater.view(
                    pose.b, self.lag[0], pose.f[4:10], self.op.roles, slot, u[slot, :8], n, self.duration
                )
                obs = np.zeros((4, 152), "f")
                obs[0] = [view[k] for k in FIELDS[:152]]
                if not np.isfinite(obs).all() or np.abs(obs).max() > 10000:
                    raise FloatingPointError("Bad practice state")
                u[slot, :8] = pair[slot // 5].step(obs, ROLES)[0]
                u[slot, 8:] = 0
        else:
            u = prior
        self.lag.append(pose.b.copy())
        new, r = self.ice.interval(protocol.timing(n), u, {})
        self.raw.append(r)
        self.commands.append(u)
        self.frames.append(new)
        return bool(new.f[11])


def prefix(ice, op, pair, decision, duration, length):
    scout = Ice(ice, op, duration)
    for _ in range(length):
        ended = scout.step(pair)
        if decision.first is not None:
            return scout
        if ended:
            break
    return None


def snapshots(players):
    # Only recurrent state needs to be copied. Weights are fixed in eval mode.
    import copy

    def hold(obj):
        if isinstance(obj, torch.nn.Module):
            memo[id(obj)] = obj
        elif isinstance(obj, (tuple, list)):
            for item in obj:
                hold(item)

    memo = {}
    for actor in players:
        for obj in (
            actor,
            actor.motor,
            actor.base,
            actor.belief,
            actor.tracker,
            getattr(actor, "hands", None),
        ):
            if obj is None:
                continue
            for value in vars(obj).values():
                hold(value)

    def clone():
        return copy.deepcopy(players, memo.copy())

    return clone


def teach(ice, op, team, models, seed, carrying=False, last=False, transfer=False):
    again = len(settle.STEPS if transfer else rescue.ACTIONS if last else entry.STEPS)
    side = op.focus if carrying else 5 - op.focus
    duration = 180 if carrying or last or transfer else 90
    attribute = "rescue" if last else "outlet" if carrying else "approach"
    label = outlet.outcome if carrying else outcome
    if transfer:
        attribute, label = "transfer", settle.outcome

    def pair():
        members = [team.new(models[t ^ (op.focus // 5)], seed + t) for t in (0, 1)]
        decision = (
            rescue.Reach(lambda x: (0, 0.0))
            if last
            else entry.Attempt(lambda x: (0, 0.0), carrying=carrying)
        )
        if transfer:
            decision = settle.Settle(lambda x: (0, 0.0))
        setattr(members[side // 5], attribute, decision)
        for member in members:
            member.reset()
        return members, decision

    players, decision = pair()
    path = prefix(ice, op, players, decision, duration, 76 if transfer else 32 if last else 49)
    if path is None:
        return None
    start = len(path.commands) - 1
    # Rebuild memory once, up to but not including the choice itself. Use the
    # recorded poses here. No action chosen afterwards is reused on a branch.
    players, _ = pair()
    lag = deque(op.b[-skater.LAG - 1 : -1], maxlen=skater.LAG)
    for n in range(start):
        pose = path.frames[n]
        for slot in (0, 5):
            view = skater.view(
                pose.b, lag[0], pose.f[4:10], op.roles, slot, pose.hold()[slot, :8], n, duration
            )
            obs = np.zeros((4, 152), "f")
            obs[0] = [view[k] for k in FIELDS[:152]]
            u = players[slot // 5].step(obs, ROLES)[0]
            if not np.allclose(u, path.commands[n][slot, :8], atol=1e-5, rtol=0):
                return None
        lag.append(pose.b.copy())
    clone = snapshots(players)
    first = decision.first
    original = path.frames[start]
    point = sum(map(len, path.raw[:start]))
    truth = np.concatenate(path.raw[:start]) if start else None
    samples = np.zeros(
        (again + 1, len(settle.FIELDS if transfer else outlet.FIELDS if carrying else FIELDS_OUT)), "f"
    )
    changes = np.zeros(again + 1, "i1")
    mismatches = np.zeros((again + 1, 4), "f")
    for a in np.random.default_rng(seed + 8291).permutation(again + 1):
        stage = Ice(ice, op, duration)
        for u in path.commands[:start]:
            if stage.step(None, u):
                return None
        if start:
            actual = np.concatenate(stage.raw)
            # Tolerances are for lessons only. Native angular velocities
            # are noisy even under repeated unchanged practice controls.
            delta = abs(actual - truth)
            if not np.isfinite(delta).all():
                return None
            bodies = delta[:, 19:619].reshape(-1, 10, 60)
            pos = max(delta[:, 4:7].max(), bodies[:, :, [4, 5, 6, 22, 23, 24]].max())
            speed = max(delta[:, 7:10].max(), bodies[:, :, [11, 12, 13, 29, 30, 31]].max())
            flags = bodies[:, :, [50, 56, 57]]
            if flags.max() > 0.001 or pos > 0.003 or speed > 0.060:
                return None
            mismatches[a, :3] = pos, speed, delta.max()
        elif np.max(abs(stage.frames[-1].b - original.b)) > 0.003:
            return None
        members = clone()
        move = getattr(members[side // 5], attribute)
        move.select = lambda x, decision=int(a) % again: (decision, 0.0)
        for _ in range(settle.HORIZON if transfer else rescue.HORIZON if last else HORIZON):
            if stage.step(members):
                break
        if move.first is None or np.max(abs(first - move.first)) > 0.20:
            return None
        mismatches[a, 3] = np.max(abs(first - move.first))
        samples[a] = label(stage.frames, np.concatenate(stage.raw), point, side)
        changes[a] = move.changes
    return dict(x=first, scores=samples, changes=changes, drift=mismatches, tick=np.int32(start))


def collect(a):
    from research.flight.local import open_ice

    if not 0 <= a.shard < a.parts:
        raise ValueError("Worker index")
    torch.set_num_threads(1)
    team = run.Team(a.brain, a.wrist)
    models = [str(a.attacker), str(a.challenger)]
    ids = [run.digest(Path(p)) for p in models]
    pools = [pool.load(p, "learn") for p in a.sources]
    source = [(s, i) for s, q in enumerate(pools) for i in range(len(q["game"]))]
    shuffle = np.random.default_rng(a.seed).permutation(len(source))
    folder = a.dest / f"practice-{a.shard:02d}"
    folder.mkdir(parents=True, exist_ok=a.resume)
    counter = Counter()
    began = monotonic()
    with ExitStack() as stack, torch.inference_mode():

        def fresh():
            return stack.enter_context(
                open_ice(folder / ("ice-" + str(len(list(folder.glob("ice-*"))))))
            )

        ice = fresh()
        todo = shuffle[a.start : a.start + a.count][a.shard :: a.parts]
        for z in range(0, len(todo), a.batch):
            target = folder / f"b-{z:05d}.npz"
            if a.resume and target.exists():
                continue
            if (a.dest / "stop").is_file():
                break
            trials = []
            for j in todo[z : z + a.batch]:
                i, k = source[j]
                op = openings.built(pools[i], k)
                try:
                    row = teach(
                        ice, op, team, models, a.seed + 2 * int(j), a.carrying, a.last, a.transfer
                    )
                except FloatingPointError:
                    stack.close()
                    ice = fresh()
                    counter["invalid"] += 1
                    continue
                counter["attempted"] += 1
                if row is not None:
                    counter["used"] += 1
                    row["route"] = np.array(
                        [pools[i]["game"][k], pools[i]["tick"][k], op.focus, i, j], dtype="i8"
                    )
                    scores = row["scores"]
                    counter["distinct"] += int(np.ptp(scores[:, 7]) > 0.08)
                    counter["same"] += int(abs(scores[0, 7] - scores[-1, 7]) > 0.08)
                    counter["escape" if a.carrying else "clean"] += int(scores[:, 1].max() > 0)
                    if a.last:
                        counter["behind"] += int(scores[:, 24].max() > 0)
                        counter["clear"] += int(scores[:, 25].max() > 0)
                    trials.append(row)
            data = {k: np.stack([v[k] for v in trials]) for k in trials[0]} if trials else {}
            with target.with_suffix(".part").open("xb") as f:
                np.savez_compressed(
                    f,
                    **data,
                    attempts=todo[z : z + a.batch],
                    models=ids,
                    seed=a.seed,
                    actions=settle.STEPS if a.transfer else rescue.ACTIONS if a.last else entry.STEPS,
                    fields=settle.FIELDS if a.transfer else outlet.FIELDS if a.carrying else FIELDS_OUT,
                )
            target.with_suffix(".part").rename(target)
            print(z, dict(counter), round(monotonic() - began, 2), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for name in ("brain", "wrist", "attacker", "challenger", "dest"):
        a.add_argument(name, type=Path)
    a.add_argument("sources", nargs="+", type=Path)
    for name, default in (
        ("parts", 1),
        ("shard", 0),
        ("start", 0),
        ("count", 999999),
        ("seed", 705078),
        ("batch", 6),
    ):
        a.add_argument("--" + name, type=int, default=default)
    choice = a.add_mutually_exclusive_group()
    choice.add_argument("--last", action="store_true", help="One defensive wrist input while beaten")
    choice.add_argument(
        "--carrying", action="store_true", help="Vary the carrier while the defender responds"
    )
    choice.add_argument("--transfer", action="store_true", help="React to taking control from a rival")
    a.add_argument("--resume", action="store_true")
    collect(a.parse_args())
