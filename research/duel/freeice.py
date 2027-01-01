"""Play out both skaters' actual reactions to a change of line at a free puck."""

import argparse
from pathlib import Path
import sys
import numpy as np
from phl_brains.ctu import score, geometry as g
from . import freecourse, meetstride, melee, recount, scrimmage, turns, review
from .meetstride import N

ACTIONS = meetstride.ACTIONS

HORIZON = 36
LIMIT = 10
SEED = 638917
TIMES = (10, 20, 35, 60, 100)
REVISION = "free-race-1"
EXTRA = (
    "freeBefore first25 first50 firstTicks laterHit rivalFirst arrivalTime arrivalGap "
    "ownTicks theirTicks movingTicks rivals25 instantBack instantFore wallTicks stuckTicks flips"
).split()
FIELDS = scrimmage.FIELDS_OUT + EXTRA
F = FIELDS.index


def validate(q, spec):
    if spec[2] != recount.BOTH_ENDS or len(q["game"]) != 1673 or set(q["kind"]) != set(freecourse.KINDS):
        raise ValueError("Use the fixed Two-way free puck practice")
    spec.append(REVISION)


def measure(owners, slot, free):
    if len(owners) < 1 or slot not in (0, 5) or not np.isin(owners, [-1, 0, 5]).all():
        raise ValueError("Expected one real possession clock")

    def first(who):
        return int(np.argmax(np.r_[owners == who, True]))

    def longest(mask):
        return int(np.diff(review.bursts(mask), axis=1).max(initial=0))

    # A gap before or between our claims is OK. A rival possession is final.
    stop = first(5 - slot)
    before = longest(owners[:stop] == slot) if free else 0
    after = longest(owners[stop:] == slot)
    theirs = longest(owners[: first(slot)] == 5 - slot) if free else 0
    return [
        free,
        before >= 25,
        before >= 50,
        before,
        after >= 25,
        free and stop < first(slot),
        first(slot),
        theirs >= 25,
    ]


def stats(stage, start, step, seat, observed):
    slot = seat * 5
    raw = np.concatenate(stage.raw)
    t = raw[start:]
    full = scrimmage.outcome(stage.frames, raw, start, slot)
    bodies, hits = score.samples(stage.frames, raw)
    owner = score.custody(raw[:, 4:10], bodies, hits)
    free = owner[start - 1] < 0
    clock = owner[start:]
    receipt = measure(clock, slot, free)
    b = bodies[start:, slot]
    h = hits[start:, slot]
    mine = clock == slot
    theirs = clock == 5 - slot
    stick = g.flat(g.blade(b)[0])
    disk = t[:, [4, 6]]
    body = g.flat(b[:, 4:7])
    speed = g.length(g.flat(b[:, 11:14]))
    gap = g.length(stick - disk)
    board = g.board(body)[0] < 0.62
    touch = mine & (h[:, 0] > 0.5) & (h[:, 1] > 0.003)
    j = int(np.argmax(touch))
    back, fore = h[j, 4:6] > 0
    valid = bool(touch.any() and back != fore)
    rate = np.diff(np.stack(stage.commands)[step - 2 :, slot, 6:8], axis=0)
    snaps = ((rate[1:] * rate[:-1] < 0) & (np.minimum(abs(rate[1:]), abs(rate[:-1])) > 3)).any(-1)
    values = np.r_[
        full,
        receipt[:7],
        gap.min(),
        mine.sum(),
        theirs.sum(),
        (mine & (speed >= 4)).sum(),
        receipt[7],
        valid and back,
        valid and fore,
        board.sum(),
        (board & (speed < 1)).sum(),
        snaps.sum(),
    ]
    # Coordinates relative to the skater's original body and hand, recorded
    # only after play. They are targets for the motion forecast.
    base = observed[11:13]
    s, c = observed[13:15]
    at = np.minimum(len(t), np.array(TIMES)) - 1
    rival = g.flat(bodies[start:, 5 - slot, 4:7])
    p = np.stack([body, stick, disk, rival], axis=1)[at] * (1 - 2 * seat) - base
    local = np.stack(
        [(c * p[..., 0] + s * p[..., 1]) * observed[10], c * p[..., 1] - s * p[..., 0]], axis=-1
    )
    tape = np.full(121, -2, "i1")
    tape[: len(clock) + 1] = owner[start - 1 :]
    return values.astype("f"), local.astype("f"), tape


def matrix(ice, op, team, model, seed):
    seat = int(op.focus) // 5

    def fresh():
        players = [team.new(model, seed + k) for k in (0, 1)]
        if any(player.spar is not None for player in players):
            raise ValueError("Cannot replace another skating choice")
        players[seat].spar = meetstride.Approach(once=True)
        for p in players:
            p.reset()
        return players

    players = fresh()
    probe = players[seat].spar
    scout = scrimmage.prefix(ice, op, players, probe, 180, LIMIT)
    if scout is None:
        return None, "outside"
    step, x = probe.first
    path, clone = turns.restore(op, scout, step, fresh)
    start = sum(map(len, path.raw))
    attempts = N + 1
    y = np.zeros((attempts, len(FIELDS)), "f")
    poses = np.zeros((attempts, len(TIMES), 4, 2), "f")
    commands = np.zeros((attempts, HORIZON, 8), "f")
    edit = np.zeros(attempts, "i1")
    tape = np.zeros((attempts, 121), "i1")
    drift = retries = 0
    for option in np.random.default_rng(seed + 5331).permutation(attempts):
        for _ in range(6):
            stage = scrimmage.Ice(ice, op, 180)
            if melee.repeat(stage, path):
                break
            retries += 1
        else:
            return None, "prefix"
        now = clone()
        move = now[seat].spar
        move.choose = lambda _, choice=int(option % N): choice
        for k in range(HORIZON):
            end = stage.step(now)
            if k == 0:
                if move.first is None or step != move.first[0]:
                    return None, "read"
                drift = max(drift, float(np.max(abs(move.first[1] - x))))
                if drift > 0.2:
                    return None, "drift"
            commands[option, k] = stage.commands[-1][5 * seat, :8]
            if end:
                break
        y[option], poses[option], tape[option] = stats(stage, start, step, seat, move.raw)
        edit[option] = move.edits
    if edit[[0, -1]].any() or not np.isfinite(y).all() or not np.isfinite(poses).all():
        raise ValueError("Invalid control or practice")
    return dict(
        x=x,
        raw=probe.raw,
        scores=y,
        changes=edit,
        poses=poses,
        wrist=commands,
        clock=tape,
        step=step,
        drift=drift,
        retries=retries,
    ), "used"


def aligned(y):
    a, b = y[..., 0, :], y[..., -1, :]
    return (
        (a[..., F("goal")] == b[..., F("goal")])
        & (a[..., F("first25")] == b[..., F("first25")])
        & (np.abs(a[..., F("ownTicks")] - b[..., F("ownTicks")]) <= 10)
        & (np.abs(a[..., F("theirTicks")] - b[..., F("theirTicks")]) <= 10)
        & (np.ptp(y[..., F("freeBefore")], axis=-1) == 0)
    )


def count(tally, y):
    tally["noise"] += int(not aligned(y))
    tally["pickup"] += int(y[0, F("first25")])
    tally["possible"] += int(y[:, F("first25")].max() > y[0, F("first25")])
    tally["difference"] += int(np.ptp(y[:, F("ownTicks")]) >= 20)
    tally["goal"] += int(y[:, F("goal")].any())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("brain", "wrist", "player", "source", "dest"):
        p.add_argument(field, type=Path)
    for key, default in (
        ("seed", SEED),
        ("start", 0),
        ("count", 100000),
        ("shard", 0),
        ("parts", 1),
        ("batch", 4),
    ):
        p.add_argument("--" + key, type=int, default=default)
    p.add_argument("--resume", action="store_true")
    melee.collect(p.parse_args(), sys.modules[__name__])
