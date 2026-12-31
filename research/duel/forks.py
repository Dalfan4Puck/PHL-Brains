"""Learn on actual CTU contacts, one fresh process per counterfactual.

Vary the pitch or yaw request of one player. Both players continue to choose
their own actions from their resulting observations. Freeze goalie requests
in training. The comparison in run.py has no interventions and live goalies.
"""

from pathlib import Path
import argparse
import time
import numpy as np
import torch
from phl_brains.ctu import geometry as g, score
from phl_brains.ctu.protocol import timing
from research.brain import openings, net
from research.flight.local import open_ice
from research.teamplay import Shift
from research.mentor import student
from . import pool, run

DELTAS = np.array([(0, 0), (0, -4.8), (0, 4.8), (-3.3, 0), (3.3, 0)], "f")
CURVE = (0.68, 1.0, 0.72)
LOOK = 25


def nudge(actor, obs, prior, cmd, offset):
    """Execute a small neural correction, accounting for handedness and slew."""
    flip = student.flip(obs[:, 10])
    aim = cmd[:, 5:8] * flip
    aim[:, 1:] += offset
    aim = np.clip(prior + np.clip(aim - prior, -student.LIMIT, student.LIMIT), student.LO, student.HI)
    actor.motor.old = aim
    actor.motor.rate = aim - prior
    cmd[:, 5:8] = aim * flip
    if hasattr(actor, "pose"):
        actor.pose = cmd.copy()
    j = actor.base.brain.cells
    actor.base.memory[0, 0, j : j + 4] = (net.encode(torch.from_numpy(cmd))[0] + 1).to(actor.base.memory)


class Intervene:
    def __init__(self, policy, at, offset):
        self.policy = policy
        self.at = at
        self.offset = offset

    def reset(self):
        self.policy.reset()
        self.tick = 0

    def step(self, o, role):
        old = self.policy.motor.old
        x = self.policy.step(o, role)
        elapsed = self.tick - self.at
        self.tick += 1
        if 0 <= elapsed < len(CURVE):
            if old is None:
                raise ValueError("Need a previous command")
            nudge(self.policy, o[:1], old, x[:1], CURVE[elapsed] * self.offset)
        return x


def play(dest, opening, team, models, seed, actor=None, start=None, offset=None, seconds=3):
    players = [team.new(model, seed + i) for i, model in enumerate(models)]
    if actor is not None:
        players[actor] = Intervene(players[actor], start, offset)
    turns = seconds * 30
    interface = Shift(opening, turns, *players)
    obs = [[], []]

    def capture(t, j, view, roles, request):
        obs[j].append(view[0])

    frames = []
    ticks = []
    orders = []
    for attempt in range(3):
        room = dest / str(attempt)
        try:
            with open_ice(room) as ice:
                pose = opening.reset(ice)
                frames.append(pose)
                for k in range(turns if start is None else min(turns, start + LOOK)):
                    cmd, _ = interface.step(pose, pose.hold(), {}, capture)
                    pose, samples = ice.interval(timing(k), cmd, {})
                    frames.append(pose)
                    ticks.append(samples)
                    orders.append(cmd)
                    if pose.f[11]:
                        break
            break
        except RuntimeError as err:
            if not str(err).startswith("Offline host failed to start.") or frames or attempt == 2:
                raise
    return frames, np.concatenate(ticks), np.stack(orders), np.stack(obs)


def matched(a, b, at):
    k = sum(timing(j) for j in range(at))
    if len(b[2]) <= at:
        return False
    # Compare all commands, both observations including the current one
    # and all 100 Hz physics samples leading up to the changed request.
    return (
        np.array_equal(a[1][:k], b[1][:k])
        and np.array_equal(a[2][:at], b[2][:at])
        and np.array_equal(a[3][:, : at + 1], b[3][:, : at + 1])
    )


def location(trial, opening):
    """Use training labels to find one imminent challenge. Never called in league play."""
    frames, t, cmd, view = trial
    b, h = score.samples(frames, t)
    held = score.custody(t[:, 4:10], b, h)
    j = opening.focus // 5
    challenger = view[1 - j]
    pressing = challenger[:, 29]
    frozen = np.cumsum([0] + [timing(k) for k in range(len(cmd) - 1)])
    usable = (held[frozen - 1] == j * 5) & (challenger[:, 17] < 4.9) & (pressing < 3.25)
    ids = np.arange(len(cmd))
    # Keep both late reaches and imminent contests in a large playable arc.
    near = pressing[np.minimum(ids[:, None] + np.arange(2, 9), len(cmd) - 1)].min(1)
    usable &= (near < 1.08) & (ids > 0) & (ids + 18 < len(cmd)) & (view[j, :, 18] < 0.37)
    if not usable.any():
        return None
    loss = abs(pressing - 1.03) * 0.48 + near + 0.002 * ids
    return int(np.argmin(np.where(usable, loss, 1e4)))


def quality(trial, at, side):
    frames, t, cmd, obs = trial
    m = sum(timing(j) for j in range(at))
    cut = min(len(t), sum(timing(j) for j in range(at + LOOK)))
    b, h = score.samples(frames, t)
    x = t[:, 4:10]
    owner = score.custody(x, b, h)
    s = slice(m, cut)
    slot = 5 * side
    foe = 5 - slot
    ours = owner[s] == slot
    theirs = owner[s] == foe
    before = owner[m - 1 : cut - 1] == foe
    own_hit = (h[s, slot, 0] > 0.5) & (h[s, slot, 1] > 0.003)
    other_hit = (h[s, foe, 0] > 0.5) & (h[s, foe, 1] > 0.003)
    tip = g.blade(b[s])[0]
    far = g.length(tip[:, foe] - x[s, :3])
    near = g.length(tip[:, slot] - x[s, :3])
    me = g.flat(b[s, slot, 4:7])
    them = g.flat(b[s, foe, 4:7])
    velocity = g.flat(b[s, slot, 11:14])
    speed = g.length(velocity)
    target = np.array([0.0, (2 * side - 1) * g.NET], "f")
    attack = g.unit(target - them)
    behind = np.sum((them - me) * attack, -1) > 0.65
    danger = behind & (np.sum(g.flat(b[s, foe, 11:14]) * attack, -1) > 2.7)
    line = target - g.flat(x[s, :3])
    depth = g.length(line)
    safe = (far > 1.4) & (depth >= depth[0]) & (np.sum(g.flat(x[s, 3:]) * line, -1) <= 0)
    hit = own_hit & before & ~theirs
    progress = depth[-1] - depth[0]

    def span(mask):
        edges = np.flatnonzero(np.diff(np.r_[0, mask, 0])).reshape(-1, 2)
        return int((edges[:, 1] - edges[:, 0]).max(initial=0))

    # A clear needs an actual interruption and must deny renewed control.
    def separated(mask):
        for j in np.flatnonzero(mask):
            k = j + 30
            if k <= len(ours) and not theirs[j:k].any() and safe[k - 1]:
                return True
        return False

    retouch = np.flatnonzero(own_hit & ours & ~other_hit)
    follow = bool(len(retouch) > 1 and (np.diff(retouch) > 3).any())
    blocked = (speed < 1.0) | (g.board(me)[0] < 0.62)
    supported = (speed >= 4.0) & ours
    touched = own_hit & ours
    carry = span(touched)
    stayed = span(ours)
    stuck = carry if carry >= 50 else 0
    goal = int(t[cut - 1, 11]) * (1 - 2 * side)
    return np.array(
        [
            ours.sum(),
            theirs.sum(),
            stayed,
            stuck,
            supported.sum(),
            hit.any(),
            own_hit.any(),
            separated(hit),
            separated(hit & behind),
            (theirs & danger).sum(),
            follow,
            (own_hit & other_hit).sum(),
            blocked.sum(),
            (near < 0.37).sum(),
            progress,
            ours[-15:].mean(),
            far[-15:].mean(),
            goal,
            len(ours),
        ],
        "f",
    )


def choose(src, folders):
    """Prioritise likely contests by training scans only. Actual time is selected on a fresh host."""
    from . import data

    selected = set()
    for p in folders:
        for f in sorted(p.glob("ice-*/link-*.npz")):
            with np.load(f, allow_pickle=False) as z:
                q = data.collate(z)
            view = data.expand(q["view"])
            for i, (game, t, slot) in enumerate(q["row"]):
                ids = np.arange(view.shape[1])
                gap = view[i, :, 29]
                near = gap[np.minimum(ids[:, None] + np.arange(2, 9), len(ids) - 1)].min(1)
                if np.any(
                    (q["owner"][i] == 2)
                    & (gap < 2.75)
                    & (near < 1.05)
                    & (ids + 18 < q["valid"][i].sum())
                ):
                    selected.add((game, t))
    return [i for i, key in enumerate(zip(src["game"], src["tick"])) if key in selected or not folders]


@torch.inference_mode()
def collect(a):
    torch.set_num_threads(1)
    if not 0 <= a.shard < a.parts:
        raise ValueError("Wrong worker number")
    source = pool.load(a.source, "learn")
    team = run.Team(a.brain, a.wrist)
    ids = choose(source, a.shifts)[a.start : a.start + a.count][a.shard :: a.parts]
    t0 = time.monotonic()
    kept = missed = fail = 0
    a.dest.mkdir(exist_ok=True, parents=True)
    print("starts", len(ids), flush=True)
    for ix in ids:
        if (a.dest / "stop").exists():
            break
        d = a.dest / f"play-{ix:05d}"
        file = d / "labels.npz"
        if file.exists() and a.resume:
            continue
        opening = openings.built(source, ix)
        c = opening.focus // 5
        models = [a.carrier, a.defender][:: 1 - 2 * c]
        seed = a.seed + 2 * ix
        first = play(d / "raw", opening, team, models, seed)
        at = location(first, opening)
        rows = []
        if at is not None:
            for attack in (0, 1):
                side = c if attack else 1 - c
                values = [quality(first, at, side)]
                for n, step in enumerate(DELTAS[1:], 1):
                    test = play(d / f"side-{side}-{n}", opening, team, models, seed, side, at, step)
                    if not matched(first, test, at):
                        fail += 1
                        break
                    values.append(quality(test, at, side))
                if len(values) == len(DELTAS):
                    rows.append((side, attack, np.stack(values)))
        else:
            missed += 1
        with file.open("xb") as f:
            if rows:
                kept += 1
                seats, attack, scores = map(np.asarray, zip(*rows))
                np.savez_compressed(
                    f,
                    at=at,
                    game=source["game"][ix],
                    tick=source["tick"][ix],
                    seat=seats,
                    orders=first[2][: at + 1, seats * 5, :8].transpose(1, 0, 2),
                    attack=attack,
                    values=scores,
                    obs=first[3][seats, : at + 1],
                    options=DELTAS,
                )
            else:
                np.savez(f, at=-1)
        print(ix, at, len(rows), kept, missed, fail, round(time.monotonic() - t0, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "brain", "wrist", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("shifts", type=Path, nargs="*")
    p.add_argument("--defender", default="six")
    p.add_argument("--carrier", default="six")
    p.add_argument("--count", type=int, default=240)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--seed", type=int, default=81205)
    p.add_argument("--resume", action="store_true")
    collect(p.parse_args())
