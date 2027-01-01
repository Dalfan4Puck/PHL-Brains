"""Practice moving the skates and stick together against either of two live checkers."""

import argparse
from pathlib import Path
import sys

import numpy as np
from phl_brains.ctu import geometry as g, score
from . import contestice, livehands, melee, pool, recount, run, scrimmage, shoulder, turns

HORIZON = 45
N = shoulder.N
ACTIONS = np.array([*shoulder.PAIRS, shoulder.PAIRS[0]], "i4")
EXTRA = "firstLoss looseEarly earlyCheck opponentTook throughBody lateralEdit opponentEdit closingGap".split()
FIELDS = contestice.COLS + EXTRA


def setup(a):
    expected = recount.EXCHANGE["exchangeQ" if a.ordinary else "exchangeAJ"]
    if [run.digest(a.player), run.digest(a.rival)] != expected:
        raise ValueError("Expected Evade against either Seize or Pursuit")
    q = pool.load(a.source, "learn")
    if len(q["game"]) != 2520 or set(q["kind"]) != {"practice angle"}:
        raise ValueError("Use the fixed pressure starts")
    src = [a.brain, a.wrist, a.player, a.rival, a.motion, a.other, a.eye, a.source]
    return q, contestice.models(a.motion, a.other, a.eye), src


def detail(owner, h, b, p, orders, i, start, decision, other_edits):
    j = 5 - i
    # The previous tick is the last tick observable at decision time.
    was, same = contestice.ongoing(owner, i, start)
    target = slice(start, start + 40)
    contact = (h[:, :, 0] > 0.5) & (h[:, :, 1] > 0.003)
    lose = int(was == 1 and same < min(40, len(owner) - start))
    loose = (~np.isin(owner[target], [i, j])).sum()
    poke = np.flatnonzero(contact[target, j])
    giveaway = int(was == 1 and (owner[target] == j).any())
    # Is the body on the segment from the other blade to the puck?
    # This is a diagnostic, never a source of credit for skating into a check.
    body = g.flat(b[target, i, 4:7])
    disk = g.flat(p[target, :3])
    stick = g.flat(g.blade(b[target, j])[0])
    line = stick - disk
    s = ((body - disk) * line).sum(1) / (line * line).sum(1).clip(0.01)
    inside = (
        (g.length(body - disk - s[:, None] * line) < 0.57) & (s > 0.0) & (s < 1.0) & (owner[target] == i)
    )
    lateral = np.count_nonzero(np.diff(orders[decision - 1 :, i, 0]))
    distance = g.length(g.blade(b[start - 1, j])[0] - p[start - 1, :3])
    return [lose, loose, bool(len(poke)), giveaway, inside.sum(), lateral, other_edits, distance]


def grade(stage, start, seat, decision, other_edits):
    raw = np.concatenate(stage.raw)
    b, h = score.samples(stage.frames, raw)
    owner = score.custody(raw[:, 4:10], b, h)
    orders = np.stack(stage.commands)
    i = seat * 5
    base = scrimmage.outcome(stage.frames, raw, start, i)
    extra = contestice.extra(owner, b, h, raw, orders, start, i, decision)
    details = detail(owner, h, b, raw[:, 4:10], orders, i, start, decision, other_edits)
    return np.r_[base, extra, details].astype("f")


def paired(ice, op, team, policy, read, seat, seed, capture=None, protect=False, lesson=None):
    if protect or seat != int(op.focus) // 5:
        raise ValueError("Use the initial carrier")

    def fresh():
        players = [team.new(policy[k ^ seat], seed + k) for k in range(2)]
        if players[seat].spar is not None or players[seat].hands is not None:
            raise ValueError("Start with the ordinary Evade player")
        players[seat].spar = shoulder.Protect(read, once=True)
        for player in players:
            player.reset()
        return players

    actors = fresh()
    scout = actors[seat].spar
    trial = scrimmage.prefix(ice, op, actors, scout, 180, 72)
    if trial is None:
        return None, "outside"
    step, x = scout.first
    if step < 3 or len(trial.raw) != step + 1:
        raise ValueError("Bad protection clock")
    path, clone = turns.restore(op, trial, step, fresh)
    start = sum(map(len, path.raw))
    values = np.zeros((N + 1, len(FIELDS)), "f")
    changes = np.zeros((N + 1, 2), "i2")
    drift = retries = 0
    earlier = None
    for k in np.random.default_rng(seed + 2753).permutation(N + 1):
        for _ in range(6):
            stage = scrimmage.Ice(ice, op, 180)
            if melee.repeat(stage, path):
                break
            retries += 1
        else:
            return None, "prefix"
        players = clone()
        head = players[seat].spar
        head.choose = lambda v, key=int(k % N): (key, 0.0)
        rival = players[1 - seat].hands
        earlier = int(rival.count) if rival is not None else 0
        for t in range(HORIZON):
            stop = stage.step(players)
            if t == 0:
                if head.first is None or head.first[0] != step:
                    return None, "read"
                drift = max(drift, float(abs(head.first[1] - x).max()))
                if drift > 0.20:
                    return None, "drift"
            if stop:
                break
        changes[k] = head.edits
        edits = int(rival.count) - earlier if rival is not None else 0
        values[k] = grade(stage, start, seat, step, edits)
        if capture is not None:
            capture(int(k), stage)
    if changes[ACTIONS == 0].any() or not np.isfinite(values).all():
        raise ValueError("Invalid neutral attempt")
    return dict(
        x=x,
        scores=values,
        changes=changes,
        step=np.int32(step),
        side=np.int32(seat),
        priorOpponent=np.int32(earlier),
        drift=np.float32(drift),
        retries=np.int32(retries),
    ), "used"


def record(row, q, j, tally):
    y = row["scores"]
    i = FIELDS.index
    tally["hold"] += int(y[0, i("owner")] == 1)
    tally["challenged"] += int(y[0, i("earlyCheck")])
    tally["possibleHold"] += int(y[:, i("current")].max() > y[0, i("current")] + 8)
    tally["defence"] += int(y[:, i("opponentEdit")].max() > 0 or row["priorOpponent"] > 0)
    tally["both"] += int((row["changes"] > 0).all(1).any())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("brain", "wrist", "player", "rival", "motion", "other", "eye", "source", "dest"):
        p.add_argument(k, type=Path)
    for k, v in (
        ("seed", 486013),
        ("parts", 1),
        ("shard", 0),
        ("count", 999999),
        ("start", 0),
        ("batch", 5),
        ("record", 0),
    ):
        p.add_argument("--" + k, type=int, default=v)
    p.add_argument("--ordinary", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.set_defaults(seat="carrier", protect=False)
    livehands.collect(p.parse_args(), sys.modules[__name__])
