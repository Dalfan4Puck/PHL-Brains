"""Three puck decisions based on each skater's own view of an approaching check."""

import numpy as np
import torch
from research.mentor import student
from . import hands, mind, observer, rake, returnstroke, tipcast

ACTIONS = ("ordinary", "draw-or-left", "clear-or-right")
N = len(ACTIONS)
LENGTH = 7
TAIL = 5
HORIZON = 45
STOP = 52
LOOK = np.array([0, 0.10, 0.20], "f")[:, None]


def sight(o, reading, tips, risk):
    """Can both blades contest the puck soon? Only use a forecast of the rival."""
    puck = o[0, 15:17]
    v = o[0, 19:21]
    now = o[0, 24:26] - puck
    delta = o[0, 27:29] - v
    eta = np.clip(-(now @ delta) / max(0.1, float(delta @ delta)), 0.0, 0.18)
    ours = np.linalg.norm(now + eta * delta)
    them = np.linalg.norm(tips - puck - LOOK * v, axis=1)
    if not (o[0, 9] < 0.5 and o[0, 17] < 3.6 and o[0, 18] < 0.44 and o[0, 82] < 5.6 and o[0, 29] < 2.28):
        return 0
    if reading[0, 1:3].max() < 0.44:
        return 0
    if reading[0, 1] > reading[0, 2]:
        return int(o[0, 29] < 1.20 and (them.min() < 1.96 or risk.max() > 0.20))
    return 2 if ours < 1.37 and (them.min() < 1.26 or risk.max() > 0.28) else 0


def proposed(prior, request, h, previous, *, carrying=False, close=False):
    """Keep the ordinary request unchanged and avoid fast reversals on proposals."""
    ask = rake.choices(prior, request, h)
    u = prior[0, 5:8]
    if carrying:
        # A carrier already has a working contact. Vary the requested
        # motion around that contact instead of around a stationary wrist.
        offset = rake.GRID[:, 1:] * [1, h] * student.LIMIT[1:] * 0.24
        adjusted = request[0, 6:8] + offset
        step = np.clip(adjusted - u[1:], -student.LIMIT[1:], student.LIMIT[1:])
        ask[1:, 6:8] = np.clip(u[1:] + step, student.LO[1:], student.HI[1:])
        if close:
            ask[1:, 5] = request[0, 5]
    rate = u - previous
    ask = rake.bounded(prior, ask, rate[1:])
    delta = ask[1:, 5:8] - u
    stop = (delta * rate < 0) & (abs(rate) > [0.5, 3.0, 3.0])
    cap = np.array([0.0, 2.75, 2.75], "f")
    ask[1:, 5:8] = u + np.where(stop, np.clip(delta, -cap, cap), delta)
    ask[1:, 5:8] = np.clip(ask[1:, 5:8], student.LO, student.HI)
    return ask


def ways(role, point, body, enemy, advance, goal):
    """The two carries are curved pulls, the two checks are soft and firm."""
    inside = rake.unit(body - point)
    tangent = inside[[1, 0]] * np.array([1, -1], "f")
    away = rake.unit(point - enemy)
    if role == 1:
        pull = 0.58 * inside + 0.56 * away
        return rake.unit(np.stack([pull - tangent, pull + tangent]))
    if role != 2:
        raise ValueError("A decision needs a local role")
    recover = inside + 0.61 * away
    # Carry velocity as well as the direction away from our own net.
    clear = rake.unit(advance) + 0.83 * rake.unit(point - goal) + 0.30 * away
    return rake.unit(np.stack([recover, clear]))


def options(
    o,
    one,
    three,
    belief,
    prior,
    request,
    t,
    forward,
    previous,
    reading,
    tips,
    risk,
    role,
    progress=0,
    drive=None,
):
    """Resolve a direction using the predicted motion of this blade and the puck."""
    h = o[0, 10]
    flip = np.array([h, 1, h], "f")
    sign = flip[:2]
    ask = proposed(prior, request, h, previous, carrying=role == 1, close=o[0, 29] < 0.44)
    forecast = rake.predict(o, prior, ask, t, forward)
    blade = forecast[:, :, :3]
    disk = forecast[0, :, 3:]
    rival = tips * sign
    point = disk[-1, :2]
    body = 0.10 * o[0, 3:5] * sign
    approach = point - o[0, 24:26] * sign
    direction = ways(role, point, body, rival[1], approach, o[0, 33:35] * sign)
    if drive is not None:
        saved = rake.carried_direction(drive[0], o, drive[1])
        direction = rake.unit(0.68 * saved + 0.32 * direction)

    gap = blade - disk
    gap[..., 2] *= 1.65
    distance = np.linalg.norm(gap, axis=-1)
    close = np.minimum(distance[:, 1] + 0.035, distance[:, 2])
    travel = gap[:, -1, :2] - gap[:, 0, :2]
    speed = np.linalg.norm(travel, axis=-1)
    away = np.linalg.norm(blade[:, -1, :2] - rival[1], axis=-1)
    reaches = travel @ direction.T
    push = np.array([0.0, float(role == 2)], "f")
    width = 0.32 + 0.19 * push
    if role == 2:
        width[0] = 0.19
    phase = 0.66 if progress < 2 else (1.0 if progress < 5 else 0.70)
    end = gap[:, -1:, 0:2] - direction * (phase * width[:, None])
    miss = np.sqrt((end * end).sum(-1) + gap[:, -1:, 2] ** 2)
    rate = (ask[:, 5:8] - prior[0, 5:8]) * flip / student.LIMIT
    old = (prior[0, 5:8] - previous) * flip / student.LIMIT
    turn = (rate[:, 1:] - old[1:]) ** 2
    cost = (
        0.93 * close[:, None]
        + miss
        - (0.32 + 0.26 * push) * reaches
        + (0.15 - 0.11 * push) * speed[:, None]
        + 0.10 * risk[1] * np.maximum(0, 0.56 - away[:, None])
        + 0.046 * turn.sum(-1, keepdims=True)
        + 0.023 * (rate * rate).sum(-1, keepdims=True)
    )
    if role == 1:
        orient = ask[:, 5:6] * h
        cost += 0.030 * np.clip(orient - np.array([-2, 2], "f"), -2, 2) ** 2
    indices = np.r_[0, 1 + cost[1:].argmin(axis=0)]
    selected = ask[indices]
    if progress:
        return rake.Contact(t, None, None, selected, direction)

    delta = np.zeros((N, 2), "f")
    delta[1:] = direction
    f = np.column_stack(
        [
            np.eye(N, dtype="f"),
            delta,
            rate[indices],
            selected[:, 5:8] * flip,
            (selected[:, 5:8] - request[0, 5:8]) * flip,
            gap[indices].reshape(N, -1),
            (blade[indices] - blade[:1]).reshape(N, -1),
            (blade[indices, -1, :2] - rival[1]),
            distance[indices],
            travel[indices],
            away[indices],
            speed[indices],
            close[indices],
        ]
    ).astype("f")
    body, _, v = mind.relative(o)
    axis = rake.unit(o[:, 33:35] - body)
    scene = np.r_[
        mind.perception(o, one, three)[0],
        belief[0],
        reading[0],
        [role == 1, role == 2],
        old,
        hands.signal(request, prior, h),
        (rival - (o[0, 15:17] + LOOK * o[0, 19:21]) * sign).ravel(),
        risk,
        body[0] @ axis[0],
        v[0] @ axis[0],
        (v[0] - o[0, 3:5]) @ axis[0],
    ].astype("f")
    return rake.Contact(t, scene, f, selected, direction)


class Duel:
    """No information crosses between skaters. Zero leaves the entire player unchanged."""

    def __init__(self, models, decide=None, once=False):
        self.motion, self.other, self.eye = models
        self.eyes = observer.Tracker(self.eye)
        self.decide = decide
        self.once = once
        self.reset()

    def reset(self):
        self.eyes.reset()
        self.t = self.left = self.rest = self.tail = self.count = self.role = self.key = 0
        self.current = self.first = self.drive = self.last = None
        self.output = [0.0] * 4

    @torch.inference_mode()
    def act(self, o, one, three, belief, prior, request):
        t = self.t
        self.t += 1
        self.output = [0.0] * 4
        self.current = None
        old = prior[0, 5:8]
        previous = self.last if self.last is not None else old
        self.last = old.copy()
        if self.once and self.first is not None and not (self.left or self.tail):
            return request
        reading = self.eyes.step(o)
        self.rest = max(0, self.rest - 1)
        if self.left and (
            o[0, 9] > 0.5 or o[0, 18] > 0.54 or o[0, 17] > 3.9 or reading[0, 3 - self.role] > 0.72
        ):
            self.left = 0
        if not self.left and self.tail:
            self.tail -= 1
            aim = request.copy()
            aim[0, 5:8] = returnstroke.ease(previous, old, request[0, 5:8])
            phase = LENGTH + TAIL - self.tail
        else:
            if not self.left and (
                t < 3 or self.rest or o[0, 82] >= 5.6 or o[0, 17] >= 3.6 or o[0, 29] >= 2.28
            ):
                return request
            tips, risk = tipcast.predict(self.other, o, one, three)
            if not self.left:
                self.role = sight(o, reading, tips[0], risk[0])
                if not self.role:
                    return request
            step = LENGTH - self.left if self.left else 0
            q = options(
                o,
                one,
                three,
                belief,
                prior,
                request,
                t,
                self.motion,
                previous,
                reading,
                tips[0],
                risk[0],
                self.role,
                step,
                self.drive if self.left else None,
            )
            if not self.left:
                self.current = q
                if self.decide is None:
                    return request
                self.key, self.value = self.decide(q.state, q.keys, self.role)
                if not 0 <= self.key < N:
                    raise ValueError("Bad decision")
                if self.first is None:
                    self.first = q
                self.rest = 3
                if not self.key:
                    return request
                self.rest = LENGTH + TAIL + 2
                self.left = LENGTH
                self.tail = TAIL
                self.drive = (o[:, :15].copy(), q.direction.copy())
            self.left -= 1
            phase = step + 1
            aim = q.aims[self.key : self.key + 1].copy()
        changed = not np.array_equal(aim, request)
        self.count += int(changed)
        self.output = [
            float(-40 - self.role * 3 - self.key),
            float(self.value),
            float(phase),
            float(changed),
        ]
        return aim if changed else request
