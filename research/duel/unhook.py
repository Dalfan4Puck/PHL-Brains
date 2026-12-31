"""Start separating the puck from an approaching blade before the two sticks meet."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from phl_brains.ctu import geometry as g, score
from research.mentor import student
from . import hands, livehands, mind, rake, reach, review, tipcast

ACTIONS = ("ordinary", "draw-away", "cup-left", "cup-right", "across-left", "across-right", "absorb")
N = len(ACTIONS)
STOP = 58
HORIZON = 48
LENGTH = 6
ADDED = "present took firstWin contactWin complete safeTime sharedLoss lostAlone firstDuration returns separated within movingWin".split()
FIELDS = livehands.FIELDS + ADDED


def poised(o):
    return o[0, 9] < 0.5 and o[0, 17] < 3.65 and o[0, 18] < 0.46 and o[0, 82] < 5.3 and o[0, 29] < 1.55


def contest(o, belief, tips, risk):
    gap = o[0, 24:26] - o[0, 15:17]
    relative = o[0, 27:29] - o[0, 19:21]
    future = gap + 0.083 * relative
    reach = min(np.linalg.norm(gap), np.linalg.norm(future))
    rival = np.linalg.norm(tips[0] - o[0, 15:17])
    return belief[0, 1] < 0.58 and reach < 0.93 and (risk[:2].max() > 0.26 or rival < 0.89)


def vectors(disk, enemy, body, ours):
    # Generate alternatives for both faces, independent of the score or which one will win.
    radial = rake.unit(body - disk)
    tangent = radial[[1, 0]] * np.array([1, -1], "f")
    away = rake.unit(disk - enemy)
    # With almost coincident tips, there is no reliable side. Use the opposing
    # skater and our own line of travel for the remaining component.
    pull = rake.unit(away + 0.53 * rake.unit(disk - ours) + 0.36 * radial)
    return np.stack(
        [
            pull,
            rake.unit(0.69 * radial + tangent),
            rake.unit(0.69 * radial - tangent),
            rake.unit(tangent + 0.27 * pull),
            rake.unit(-tangent + 0.27 * pull),
            radial,
        ]
    )


def path(o, one, three, belief, prior, request, step, motion, history, tips, risk, drive, progress):
    hand = o[0, 10]
    flip = np.array([hand, 1, hand], "f")
    sign = flip[:2]
    ask = rake.bounded(prior, rake.choices(prior, request, hand), history)
    pred = rake.predict(o, prior, ask, step, motion)
    blade, disk = pred[:, :, :3], pred[0, :, 3:]
    other = tips * sign
    mine = o[0, 3:5] * sign
    body, _, skating = mind.relative(o)
    body = (body[0] + 0.1 * skating[0]) * sign
    direction = vectors(disk[-1, :2], other[1], 0.10 * mine, body)
    if drive is not None:
        aligned = rake.carried_direction(drive[0], o, drive[1])
        direction = rake.unit(0.78 * aligned + 0.22 * direction)
    miss = blade - disk
    miss[..., 2] *= 1.7
    gaps = g.length(miss)
    contact = np.minimum(gaps[:, 1] + 0.055, gaps[:, 2])
    # The response model covers the next three inputs. Prefer an early meeting,
    # cross into free space, then reduce the relative speed to retain control.
    advance = miss[:, -1, :2] - miss[:, 0, :2]
    sweep = advance @ direction.T
    gap = g.length(blade[:, -1, :2] - other[1])
    speed = (g.length(advance)).clip(0, 2)
    width = np.array([0.31, 0.27, 0.27, 0.40, 0.40, 0.12], "f")
    desire = width * (0.75 if not progress else 1.12 if progress < 4 else 0.57)
    residual = miss[:, -1:, 0:2] - direction * desire[:, None]
    aim = np.sqrt((residual**2).sum(-1) + miss[:, -1:, 2] ** 2)
    delta = (ask[:, 5:8] - prior[0, 5:8]) * flip / student.LIMIT
    roll = np.array([0, -1, 1, -1, 1, 0], "f")
    brake = progress >= 4 or belief[0, 1] > 0.7
    cost = (
        0.65 * contact[:, None]
        + aim
        - (0.13 if brake else 0.41) * sweep
        + (0.23 if brake else 0.045) * speed[:, None]
        + 0.12 * risk[1] * np.maximum(0, 0.60 - gap[:, None])
        + 0.04 * (delta[:, :1] - roll) ** 2
        + 0.021 * (delta * delta).sum(1, keepdims=True)
    )
    idx = np.r_[0, np.argmin(cost[1:], axis=0) + 1]
    pose = blade[idx]
    extra = np.concatenate([np.zeros((1, 2), "f"), direction])
    state = np.r_[
        mind.perception(o, one, three)[0],
        belief[0],
        hands.signal(request, prior, hand),
        other.ravel(),
        risk,
        (disk[-1, :2] - other[1]),
        history * flip[1:],
    ].astype("f")
    features = np.column_stack(
        [
            np.eye(N, dtype="f"),
            extra,
            delta[idx],
            (ask[idx, 5:8] - request[0, 5:8]) * flip,
            pose.reshape(N, -1),
            (pose - blade[:1]).reshape(N, -1),
            miss[idx].reshape(N, -1),
            gaps[idx],
            advance[idx],
            gap[idx],
            speed[idx],
            contact[idx],
            pose[:, 2, :2] - other[1],
            pose[:, 0, :2] - other[0],
        ]
    ).astype("f")
    return rake.Contact(step, state, features, ask[idx], direction)


class Sweep:
    def __init__(self, models, decide=None, once=False):
        self.motion, self.other = models
        self.decide = decide
        self.once = once
        self.reset()

    def reset(self):
        self.before = self.first = self.current = self.drive = None
        self.t = self.off = self.count = self.left = 0
        self.output = [0.0] * 4

    @torch.inference_mode()
    def act(self, o, one, three, belief, prior, request):
        t = self.t
        self.t += 1
        self.current = None
        self.output = [0.0] * 4
        current = prior[0, 6:8]
        rate = current - self.before if self.before is not None else np.zeros(2, "f")
        self.before = current.copy()
        if self.off:
            self.off -= 1
        if t < 3 or not poised(o):
            self.left = 0
            return request
        if not self.left and (self.off or (self.once and self.first is not None)):
            return request
        tips, risk = tipcast.predict(self.other, o, one, three)
        if not self.left and not contest(o, belief, tips[0], risk[0]):
            return request
        point = path(
            o,
            one,
            three,
            belief,
            prior,
            request,
            t,
            self.motion,
            rate,
            tips[0],
            risk[0],
            self.drive if self.left else None,
            LENGTH - self.left if self.left else 0,
        )
        if not self.left:
            self.current = point
            if self.decide is None:
                return request
            self.key, self.gain = self.decide(point.state, point.keys)
            if not 0 <= self.key < N:
                raise ValueError("Unknown alternative")
            if self.first is None:
                self.first = point
            self.off = 2
            if not self.key:
                return request
            self.off = 12
            self.left = LENGTH
            self.drive = (o[:, :15].copy(), point.direction.copy())
        self.left -= 1
        chosen = point.aims[self.key : self.key + 1].copy()
        changed = not np.array_equal(request, chosen)
        self.count += int(changed)
        self.output = [
            float(-10 - self.key),
            float(self.gain),
            float(LENGTH - self.left),
            float(changed),
        ]
        return chosen if changed else request


def metrics(mine, theirs, touch, both, blocked, speed, gap, start):
    hits = review.disruptions(
        theirs, mine, touch, blocked, np.zeros(len(mine)), np.zeros(len(mine)), np.zeros(len(mine), bool)
    )
    after = [q for q in hits if start - 3 <= q["tick"] < start + 36]
    result = np.zeros(len(ADDED), "f")
    result[0] = bool(theirs[start - 1])
    if not after:
        return result
    hit = after[0]
    t = hit["tick"]
    end = min(t + 100, len(mine))
    rival = np.flatnonzero(theirs[t:end])
    j = int(rival[0]) + t if len(rival) else end
    first = review.bursts(mine[t:j])
    result[1] = 1
    result[4] = int(hit["held"])
    result[5] = int(not len(rival) and end == t + 100)
    result[9] = int(bool(len(rival)))
    if len(first):
        a, z = map(int, first[0] + t)
        result[2] = 1
        result[3] = int(a == t)
        if z < end:
            result[6] = int(both[z])
            result[7] = int(theirs[z] and not both[z])
        result[8] = z - a
        result[10] = int((mine[a:j] & (gap[a:j] > 0.95)).sum() >= 15)
        result[11] = int(a < t + 15)
        result[12] = int((mine[a:j] & (speed[a:j] >= 4)).sum())
    return result


def detail(raw, frames, start, seat):
    b, h = score.samples(frames, raw)
    i = 5 * seat
    puck = raw[:, 4:10]
    owner = score.custody(puck, b, h)
    contact = (h[..., 0] > 0.5) & (h[..., 1] > 0.003)
    both = contact[:, i] & contact[:, 5 - i]
    blocked = (h[..., 6:8] > 0).any((1, 2))
    reach = g.length(g.blade(b[:, 5 - i])[0] - puck[:, :3])
    return metrics(
        owner == i,
        owner == 5 - i,
        contact[:, i],
        both,
        blocked,
        g.length(g.flat(b[:, i, 11:14])),
        reach,
        start,
    )


def setup(a):
    q = livehands.mix(a.source)
    with np.load(a.other, allow_pickle=False) as f:
        other = tipcast.read(f, json.loads(f["othercfg"].tobytes()))
    return (
        q,
        (reach.load_motion(a.motion, "cpu"), other),
        [a.brain, a.wrist, a.player, a.rival, a.motion, a.other, *a.source],
    )


def record(row, q, j, tally):
    y = row["scores"]
    for k in ("took", "firstWin", "complete", "sharedLoss", "returns", "separated"):
        v = y[:, FIELDS.index(k)]
        tally[k] += int(v[0])
        tally[k + "Possible"] += int(v[:-1].any())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("brain", "wrist", "player", "rival", "motion", "other", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("source", nargs="+", type=Path)
    for key, val in [
        ("seed", 343801),
        ("parts", 1),
        ("shard", 0),
        ("count", 999999),
        ("start", 0),
        ("batch", 5),
        ("record", 0),
    ]:
        p.add_argument("--" + key, type=int, default=val)
    p.add_argument("--resume", action="store_true")
    p.set_defaults(seat="defender", protect=False)
    livehands.collect(p.parse_args(), sys.modules[__name__])
