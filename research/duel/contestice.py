"""Let both players respond to the same challenge on their own observations."""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
from phl_brains.ctu import score, geometry as g
from research.mentor.outcomes import stretches

from . import encounter, livehands, melee, observer, reach, recount, run, scrimmage, tipcast, turns

N = encounter.N
OPTIONS = [divmod(k % (N * N), N) for k in range(N * N + 1)]
ACTIONS = np.asarray(OPTIONS, "i4")
HORIZON = encounter.HORIZON
EXTRA = "owner current movingFree push faces back swings rollFlips wristChange urgent firstChallenge scoreClock".split()
COLS = scrimmage.FIELDS_OUT + EXTRA
FIELDS = COLS + ["rival" + name[0].upper() + name[1:] for name in COLS]


def models(motion, other, eye):
    with np.load(other, allow_pickle=False) as f:
        blade = tipcast.read(f, json.loads(f["othercfg"].tobytes()))
    with np.load(eye, allow_pickle=False) as f:
        settings = json.loads(f["eyeinfo"].tobytes())
        if not settings.get("sticks"):
            raise ValueError("Expected a second observer with blade prediction")
        vision = observer.read(f, settings)
    return reach.load_motion(motion, "cpu"), blade, vision


def setup(a):
    if run.digest(a.player) != recount.SWITCH or run.digest(a.rival) != recount.SWITCH:
        raise ValueError("Both skaters need the same parent")
    src = [a.brain, a.wrist, a.player, a.rival, a.motion, a.other, a.eye, *a.source]
    return livehands.mix(a.source), models(a.motion, a.other, a.eye), src


def ongoing(owner, slot, start):
    """Time remaining in the original carry, not time from a later recovery."""
    was = int(owner[start - 1] == slot) - int(owner[start - 1] == 5 - slot)
    length = 0
    if was == 1:
        length = int(np.argmax(np.r_[owner[start : start + 100] != slot, True]))
    return was, length


def extra(owner, b, h, raw, commands, start, i, decision):
    was, unchanged = ongoing(owner, i, start)
    mine = owner == i
    contact = (h[:, i, 0] > 0.5) & (h[:, i, 1] > 0.003)
    held = mine & contact
    pushing = stretches(held, 50)
    speed = g.length(g.flat(b[:, i, 11:14]))
    moving = mine & (speed >= 4)
    valid = held & ((h[:, i, 4] > 0) ^ (h[:, i, 5] > 0))
    back = (h[:, i, 4] > 0)[start:][valid[start:]]
    changes = int((back[1:] != back[:-1]).sum())
    u = commands[decision - 2 :, i, 5:8]
    d = np.diff(u, axis=0)
    flips = (d[1:] * d[:-1] < 0) & (np.minimum(abs(d[1:]), abs(d[:-1])) > 3)
    jerk = np.linalg.norm(np.diff(d[:, 1:], axis=0), axis=-1)
    roll = int((d[1:, 0] * d[:-1, 0] < 0).sum())
    goal = np.array([0, (1 if i == 5 else -1) * g.NET])
    rival = g.flat(b[start - 1, 5 - i, 4:7])
    body = g.flat(b[start - 1, i, 4:7])
    ahead = (rival - body) @ g.unit(goal - rival)
    urgent = was == -1 and ahead > 0.65
    # Future impacts are for analysis only. A missed intervention stays in the results.
    hits = (h[start:, 5 - i, 0] > 0.5) & (h[start:, 5 - i, 1] > 0.003)
    theirs = np.flatnonzero(hits if was == 1 else contact[start:])
    return np.array(
        [
            was,
            unchanged,
            (moving & ~pushing)[start:].sum(),
            (moving & pushing)[start:].sum(),
            changes,
            back.any(),
            flips[:, 1:].any(-1).sum(),
            roll,
            jerk.sum(),
            urgent,
            theirs[0] if len(theirs) else -1,
            len(raw) - start,
        ],
        "f",
    )


def outcomes(stage, start, seats, decision):
    raw = np.concatenate(stage.raw)
    b, h = score.samples(stage.frames, raw)
    owner = score.custody(raw[:, 4:10], b, h)
    orders = np.stack(stage.commands)
    result = []
    for seat in seats:
        base = scrimmage.outcome(stage.frames, raw, start, seat * 5)
        detail = extra(owner, b, h, raw, orders, start, seat * 5, decision)
        result.append(np.r_[base, detail])
    return np.concatenate(result)


def paired(ice, op, team, policy, read, seat, seed, capture=None, protect=False, lesson=None):
    """Index by starting defender then starting carrier. Each can change roles."""
    if protect or seat != 1 - int(op.focus) // 5:
        raise ValueError("Wrong training seats")
    seats = (seat, 1 - seat)

    def fresh():
        players = [team.new(policy[k ^ seat], seed + k) for k in range(2)]
        for player in players:
            if player.hands is not None:
                raise ValueError("Expected the ordinary parent")
            player.hands = encounter.Duel(read, once=True)
            player.reset()
        return players

    actors = fresh()
    scout = scrimmage.Ice(ice, op, 180)
    for decision in range(encounter.STOP):
        if scout.step(actors):
            return None, "finished"
        moves = [actors[k].hands.current for k in seats]
        if all(q is not None for q in moves):
            break
    else:
        return None, "outside"
    state = np.stack([q.state for q in moves])
    keys = np.stack([q.keys for q in moves])
    roles = np.array([actors[k].hands.role for k in seats], "i1")
    path, clone = turns.restore(op, scout, decision, fresh)
    start = sum(map(len, path.raw))
    values = np.zeros((len(OPTIONS), len(FIELDS)), "f")
    changes = np.zeros((len(OPTIONS), 2), "i2")
    drift = 0.0
    for j in np.random.default_rng(seed + 379).permutation(len(OPTIONS)):
        stage = scrimmage.Ice(ice, op, 180)
        if not melee.repeat(stage, path):
            return None, "prefix"
        players = clone()
        for k, m in zip(seats, OPTIONS[j], strict=True):
            players[k].hands.decide = lambda x, v, role, index=m: (index, 0.0)
        for n in range(HORIZON):
            end = stage.step(players)
            if not n:
                for i, k in enumerate(seats):
                    arm = players[k].hands
                    q = arm.first
                    if q is None or q.step != decision or arm.role != roles[i]:
                        return None, "reread"
                    drift = max(drift, float(abs(q.state - state[i]).max()))
                    if drift > 0.20:
                        return None, "drift"
            if end:
                break
        changes[j] = [players[k].hands.count for k in seats]
        if capture is not None:
            capture(int(j), stage)
        values[j] = outcomes(stage, start, seats, decision)
    size = len(COLS)
    if (
        changes[ACTIONS == 0].any()
        or not np.isfinite(values).all()
        or not np.array_equal(values[:, 7], values[:, size + 8])
    ):
        raise ValueError("Ordinary commands or possession did not agree")
    return dict(
        x=state,
        keys=keys,
        scores=values,
        changes=changes,
        roles=roles,
        step=np.int32(decision),
        drift=np.float32(drift),
        retries=np.int32(0),
    ), "used"


def record(row, q, j, tally):
    v = row["scores"][0].reshape(2, -1)
    tally["both"] += int(row["roles"].sum() == 3)
    tally["hold"] += int(bool(v[:, COLS.index("owner")].max()))
    tally["early"] += int(v[:, COLS.index("firstChallenge")].max() >= 10)
    tally["beaten"] += int(v[:, COLS.index("urgent")].max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("brain", "wrist", "player", "rival", "motion", "other", "eye", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("source", nargs=4, type=Path)
    for key, value in dict(
        seed=792259, parts=1, shard=0, count=livehands.TOTAL, start=0, batch=5, record=0
    ).items():
        parser.add_argument("--" + key, type=int, default=value)
    parser.add_argument("--resume", action="store_true")
    parser.set_defaults(seat="defender", protect=False)
    livehands.collect(parser.parse_args(), sys.modules[__name__])
