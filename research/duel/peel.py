"""Choose a stride while in possession and within reach of a checking stick."""

import numpy as np
from phl_brains.ctu import geometry as g, score
from . import distance, escape, guard, livehands, melee, mind, scrimmage, turns

ACTIONS = escape.ACTIONS
N = len(ACTIONS)
HORIZON = 60
FIELDS = (
    livehands.FIELDS + guard.EXTRA + ["createdRoom", "startingGap", "firstMotion", "freeBlade", "turns"]
)
INPUT = 141


def eligible(o, belief):
    if not (
        o[0, 9] < 0.5
        and o[0, 18] < 0.46
        and o[0, 17] < 3.38
        and o[0, 29] <= 1.0
        and o[0, 82] < 5.5
        and belief[0, 1] > 0.54
    ):
        return False
    _, tip, _ = mind.relative(o)
    return np.linalg.norm(tip[0] - o[0, 15:17]) <= 2.55


class Turn:
    """A new decision can only start near a stick. The ordinary wrist is always free."""

    def __init__(self, choose=None, once=False):
        self.choose = choose
        self.once = once
        self.reset()

    def reset(self):
        self.first = None
        self.time = self.changes = self.off = self.move = self.left = 0
        self.output = [0.0] * 4

    def skate(self, o, one, three, reading, prior, base):
        t = self.time
        self.time += 1
        self.output = [0.0] * 4
        if self.off:
            self.off -= 1
        if self.left and (
            o[0, 9] > 0.5
            or reading[0, 1] < 0.26
            or reading[0, 2] > 0.36
            or o[0, 17] > 3.82
            or o[0, 18] > 0.64
        ):
            self.left = 0
        if not self.left:
            if self.off or (self.once and self.first is not None) or t < 3 or not eligible(o, reading):
                return
            x = escape.readout(o, one, three, reading, base)
            if x.shape != (INPUT,) or not np.isfinite(x).all():
                raise ValueError("Invalid turn input")
            if self.first is None:
                self.first = t, x.copy()
            self.move = 0 if self.choose is None else int(self.choose(x))
            if self.move not in range(N):
                raise ValueError("Unknown skating control")
            self.off = 21 if self.move else 4
            self.left = escape.LENGTH if self.move else 0
        if self.left:
            self.left -= 1
            feet = ACTIONS[self.move].copy()
            feet[0] *= o[0, 10]
            change = not np.array_equal(feet, base[0, :5])
            self.changes += int(change)
            base[0, :5] = feet
            self.output = [
                float(1 + (self.move - 1) % 3),
                float(1 + (self.move - 1) // 3),
                0.0,
                float(change),
            ]

    def reach(self, o, prior, action):
        return action, False


def gap_bonus(control, positions, frames, start, i):
    """Measure space created while retaining the puck. No reward for the rival moving away."""
    lo = start - 1
    hi = lo + 51
    if lo < 0:
        raise ValueError("Missing approach")
    j = 5 - i
    gap = np.linalg.norm(g.blade(frames[lo, j])[0] - positions[lo, :3])
    if hi > len(control) or not np.all(control[lo:hi] == i):
        return [0.0, gap, 0.0, False]
    pair = frames[lo:hi][:, [i, j]]
    b = np.zeros((*pair.shape[:2], 10), "f")
    b[:, :, :2] = pair[:, :, [4, 6]]
    b[:, :, 4:6] = g.body_axes(pair)[1]
    b[:, :, 7:10] = g.blade(pair)[0]
    terms = distance.gap_parts(positions[lo:hi], b[:, 0], b[:, 1])
    growth = terms["gainGap"] - terms["opponentReach"]
    # If both sticks are still together, there was no actual escape.
    gain = max(0.0, min(growth, terms["gainGap"], 1.5)) if gap <= 2.55 else 0.0
    pace = g.length(g.flat(pair[:, 0, 11:14]))
    return [gain, gap, (pace >= 4).mean(), bool(gain >= 0.25 and terms["endGap"] > 1.55)]


def grade(stage, start, step, seat):
    raw = np.concatenate(stage.raw)
    i = seat * 5
    b, h = score.samples(stage.frames, raw)
    puck = raw[:, 4:10]
    owner = score.custody(puck, b, h)
    y = scrimmage.outcome(stage.frames, raw, start, i)
    z = livehands.detail(raw, stage.frames, stage.commands, start, seat, step)
    label = guard.detail(raw, stage.frames, start, seat)
    extra = gap_bonus(owner, puck, b, start, i)
    keys = np.stack(stage.commands)[step:, i, :5]
    switches = np.any(np.diff(keys, axis=0) != 0, axis=1).sum()
    return np.r_[y, z, label, extra, switches].astype("f")


def table(ice, op, team, parent, opponent, seat, seed, capture=False):
    def fresh():
        people = [team.new(parent if k == seat else opponent, seed + k) for k in (0, 1)]
        if people[seat].spar is not None:
            raise ValueError("Turn already fitted")
        people[seat].spar = Turn(once=True)
        for player in people:
            player.reset()
        return people

    pair = fresh()
    probe = pair[seat].spar
    trial = scrimmage.prefix(ice, op, pair, probe, 180, 72)
    if trial is None:
        return None, "outside", {}
    step, x = probe.first
    if step < 3 or len(trial.raw) != step + 1:
        raise ValueError("Invalid turn clock")
    path, clone = turns.restore(op, trial, step, fresh)
    start = sum(map(len, path.raw))
    values = np.empty((N + 1, len(FIELDS)), "f")
    changed = np.zeros(N + 1, "i1")
    drift = retries = 0
    films = {}
    for k in np.random.default_rng(seed + 8533).permutation(N + 1):
        for _ in range(8):
            stage = scrimmage.Ice(ice, op, 180)
            if melee.repeat(stage, path):
                break
            retries += 1
        else:
            return None, "prefix", {}
        players = clone()
        turn = players[seat].spar
        turn.choose = lambda v, j=int(k % N): j
        for t in range(HORIZON):
            end = stage.step(players)
            if not t:
                if turn.first is None or turn.first[0] != step:
                    return None, "read", {}
                drift = max(drift, float(np.max(abs(turn.first[1] - x))))
                if drift > 0.20:
                    return None, "drift", {}
            if end:
                break
        values[k] = grade(stage, start, step, seat)
        changed[k] = turn.changes
        if capture:
            films[int(k)] = stage
    if changed[[0, -1]].any() or not np.isfinite(values).all():
        raise ValueError("Bad control")
    row = dict(
        x=x,
        scores=values,
        changes=changed,
        step=np.int32(step),
        side=np.int32(seat),
        drift=np.float32(drift),
        retries=np.int32(retries),
    )
    return row, "used", films
