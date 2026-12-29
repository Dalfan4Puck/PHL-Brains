from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import phl_brains.ctu.roster.team.crease_model as physics
import phl_brains.ctu.roster.team.crease_return as glide
import phl_brains.ctu.roster.team.value_flight as arc
import phl_brains.ctu.roster.team.value_lawly_cover as mod_team_value_lawly_cover
import phl_brains.ctu.roster.team.value_lawly_reach as reach
import phl_brains.ctu.roster.team.value_lawly_ready as low
from phl_brains.ctu.roster.data import body_axes

BRAKE = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype="<f4")

DIST = np.array(
    [
        0.0,
        0.25,
        0.5,
        0.75,
        1.0,
        1.25,
        1.5,
        1.75,
        2.0,
        2.25,
        2.5,
        2.75,
        3.0,
        3.25,
        3.5,
        3.75,
        4.0,
        4.25,
        4.5,
        4.75,
        5.0,
    ],
    dtype="<f4",
)

H = 12

HOLD = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype="<f4")

KEY = np.array([0, 1, 2, 3, 4, 10], dtype="<i8")

NET = 40.25924

PROBE = 0.105

SLIP = 0.075

T = np.array(
    [
        0.10000000149011612,
        0.20000000298023224,
        0.30000001192092896,
        0.4000000059604645,
        0.5,
        0.6000000238418579,
        0.699999988079071,
        0.800000011920929,
        0.9000000357627869,
        1.0,
        1.100000023841858,
        1.2000000476837158,
    ],
    dtype="<f4",
)


@dataclass
class Line:
    x: float
    vx: float
    end: float
    body: float
    floor: np.ndarray
    time: np.ndarray

    def at(self, d):
        return self.x - self.vx * d


def path(f, b, continuing=False):
    sign = float(b[0])
    depth = NET + sign * float(f[6])
    initial = NET + sign * float(b[6])
    closing = -sign * float(f[9])
    speed = float(np.hypot(f[7], f[9]))
    if (
        depth - initial < 0.18
        or depth < 0.33
        or depth > 54.0
        or (closing < 4.4)
        or (speed < (8.0 if continuing else 15.15))
        or (abs(b[4]) > 3.35)
        or (initial < 0.38)
        or (initial > 4.6)
    ):
        return None
    x = sign * float(f[4])
    slope = sign * float(f[7]) / closing
    finish = x + depth * slope
    if abs(finish) > 2.17 or depth / closing > 2.75:
        return None
    raw, eta, ok = arc._travel(
        (depth - DIST).clip(0.0) * (speed / closing), np.full_like(DIST, speed), np.full_like(DIST, f[8])
    )
    altitude = np.maximum(0.077, float(f[5]) + raw)
    if not ok[0] or altitude[0] > 2.05 or eta[0] > 3.0:
        return None
    tau = float(np.interp(initial, DIST, eta))
    if tau < 0.06:
        return None
    return Line(finish, slope, float(eta[0]), tau, altitude, eta)


def menu(prior):
    moves = np.concatenate((prior[None], glide.MENU), 0)
    constant = np.repeat(moves[:, None], H, 1)
    stop = constant.copy()
    stop[:, 4:] = BRAKE
    down = constant.copy()
    down[:, 6:] = HOLD
    delay = constant.copy()
    delay[:, 0] = prior
    return np.concatenate((constant, stop, down, delay), 0)


def lateral(frame, k, reading):
    x = mod_team_value_lawly_cover.initial(frame, k)[None]
    paired = reach.orient(x)
    r = np.einsum("nb,tbd->ntd", reach.basis(paired), reading.table[1])
    r[0, :, 0] *= -1
    q = paired[1, 22:24]
    right = q[::-1] * np.array([1.0, -1.0], "f")
    axes = np.stack((right, q))
    return r @ axes


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / np.maximum(0.05, norm(x)[..., None])


def court(positions):
    tight = np.maximum(0.0, 0.665 - glide.cage(positions[:, :, 0], positions[:, :, 1]))
    return 3.0 * tight.max(1) ** 2 + 0.34 * tight.mean(1)


def model(brain, frame, k, prior):
    body = frame.b[k]
    side = float(body[0])
    options = menu(prior)
    n = len(options)
    motion = physics.simulate(
        brain.recovery.glide,
        np.broadcast_to(body, (n, len(body))),
        np.full(n, frame.extra[k, 11], "f"),
        options,
    )
    xy = motion[:, :, :2] * side + np.array([0.0, NET], "f")
    face = physics.axes(motion[:, :, 2]) * side
    return (options, xy, face, norm(motion[:, :, 3:5]))


def near(positions, seen, k, s):
    other = (seen[:, 0] != 0) & (np.arange(10) != k)
    p = seen[other][:, [4, 6]] * s + np.array([0.0, NET], "f")
    v = seen[other][:, [11, 13]] * s
    hot = norm(p) < 7.0
    if not np.any(hot):
        return 0.0
    route = p[hot, None] + np.minimum(T[:, None] + 0.1, 0.5) * v[hot, None]
    cost = np.maximum(1.2 - norm(positions[:, None] - route[None]), 0.0) ** 2
    return cost.max((1, 2))


def first_choice(score, options, prior):
    initial = options[:, 0]
    previous = (initial == prior).all(1)
    best = int(score.argmin())
    standby = float(score[previous].min())
    return (initial[best].copy(), float(score[best]), standby)


def crossing(line, xy, face, times, down):
    depth = xy[:, :, 1]
    clock = np.interp(depth, DIST, line.time)
    past = times[None, :] >= clock
    i = np.where(past.any(1), past.argmax(1), len(times) - 1)
    m = np.arange(len(i))
    body = xy[m, i]
    facing = face[m, i]
    d = body[:, 1]
    target = line.at(d)
    y = np.interp(d, DIST, line.floor)
    miss = np.abs(target - body[:, 0]) / np.hypot(1.0, line.vx)
    high = np.maximum(0.0, y - (1.13 + 0.56 * (1.0 - down[m, i])))
    angle = unit(np.array([-line.vx, 1.0]))
    cost = miss + 0.61 * high + 0.29 * (1.0 - facing @ angle) + 0.065 * np.abs(d - 1.57)
    return (cost, i, miss)


def flight(brain, frame, k, prior, line, reading, can_dash):
    b = frame.b[k]
    s = float(b[0])
    options, xy, facing, v = model(brain, frame, k, prior)
    value, h, err = crossing(line, xy, facing, T, options[:, :, 3])
    rows = np.arange(len(h))
    uncertainty = np.clip((line.body - 0.42) * 0.48, 0.0, 0.44)
    cost = (
        value
        + court(xy)
        + 0.009 * np.abs(options[:, 0] - prior).sum(1)
        + uncertainty * np.abs(xy[rows, h, 0] - 0.22 * line.x) * 0.26
        + 0.024 * v[rows, h]
    )
    key, price, before = first_choice(cost, options, prior)
    dash = 0
    if can_dash and 0.105 <= line.body <= 0.77 and (b[17] >= 0.27):
        location = b[[4, 6]] * s + np.array([0.0, NET], "f")
        pos = lateral(frame, k, reading) + location[None, None, :]
        face0 = body_axes(b)[1] * s
        direction = np.broadcast_to(face0, pos.shape)
        reach_cost, _, _ = crossing(line, pos, direction, reach.TIMES, np.ones(pos.shape[:2], "f"))
        paid = reach_cost + court(pos) + 0.17 + 0.1 * abs(b[15])
        best = int(paid.argmin())
        if paid[best] < price:
            price = float(paid[best])
            dash = -1 if best == 0 else 1
            key = HOLD.copy()
    gain = before - price
    return (key if gain >= PROBE else None, gain, dash if gain >= PROBE else 0)


def anchor(f, b):
    s = b[0]
    puck = f[[4, 6]] * s + np.array([0.0, NET], "f")
    pose = b[[4, 6]] * s + np.array([0.0, NET], "f")
    if abs(pose[0]) > 2.32 or not 0.44 < pose[1] < 3.6 or puck[1] < 0.38:
        return None
    v = f[[7, 9]] * s
    lead = 0.28 * min(1.0, norm(puck) / 6.0)
    aim = puck + v * min(lead, 3.5 / max(norm(v), 0.01))
    aim[1] = max(0.44, aim[1])
    z = float(np.clip(1.17 + 0.021 * aim[1], 1.0, 1.9))
    cx = aim[0] * z / max(1.25, aim[1])
    center = np.clip(cx, -1.27, 1.27)
    if aim[1] > 20.0:
        center *= np.clip(1.38 - aim[1] / 46.0, 0.13, 1.0)
    goal = np.array([center, z], "f")
    heading = unit(aim - goal)
    ahead = pose + 0.4 * b[[11, 13]] * s
    gap = max(abs(ahead[0] - center), 0.7 * abs(ahead[1] - z))
    if gap < 0.53 and np.dot(body_axes(b)[1] * s, heading) > 0.85:
        return None
    return (goal, heading)


def balance(brain, frame, k, seen, prior, target):
    goal, heading = target
    options, xy, facing, v = model(brain, frame, k, prior)
    distance = norm((xy - goal) * np.array([1.0, 0.76], "f"))
    face = 1.0 - facing @ heading
    cost = distance + 0.63 * face + 0.081 * v**2 * np.exp(-0.92 * distance) + 0.017 * options[:, :, 2]
    score = (
        0.47 * cost[:, -1]
        + 0.53 * cost[:, 2:].mean(1)
        + court(xy)
        + near(xy, seen, k, frame.b[k, 0])
        + 0.005 * np.abs(options[:, 0] - prior).sum(1)
    )
    key, after, before = first_choice(score, options, prior)
    return (key if before - after >= SLIP else None, before - after)


class Reading:
    def begin(self, play):
        self.recent = list(play.b[-4:-1].copy())
        if len(self.recent) != 3:
            raise ValueError("Need three earlier snapshots")
        self.until = 0
        self.key = None
        self.next = 0
        self.lastV = None
        self.previous = None
        self.block = -1
        self.request = None
        self.data = []

    def step(self, frame, k, u, covered, saving, tick):
        if self.next != tick:
            raise ValueError("Wrong 30 Hz control phase")
        self.next += {0: 3, 3: 4, 7: 3}[tick % 10]
        f, b = (frame.f, frame.b[k])
        s = float(b[0])
        seen = self.recent.pop(0)
        self.recent.append(frame.b.copy())
        v = f[[7, 9]].copy()
        turn = low.turns(self.lastV, v)
        self.lastV = v
        current = 0
        line = path(f, b, self.previous == 1 and (not turn))
        goal = None
        if b[3] < 0.5 and (not covered):
            if line is not None:
                current = 1
            elif (
                self.variant == "balance"
                and (not saving)
                and (k not in self.brain.recovery.run)
                and (not u[8:10].any())
                and (norm(v) < 17.0)
            ):
                goal = anchor(f, b)
                current = 2 if goal is not None else 0
        if current != self.previous or turn:
            self.key = None
            self.request = None
            self.until = tick
        self.previous = current
        self.planned = False
        self.changed = False
        self.triggered = 0
        self.gain = 0.0
        self.mode = current
        answer = u
        if u[11]:
            self.key = None
            self.request = None
            self.block = tick + 100
            self.until = tick + 10
        elif not current:
            self.key = None
            self.request = None
        elif tick >= self.until:
            self.until = tick + (10 if current == 1 else 20)
            self.planned = True
            if current == 1:
                self.key, self.gain, dash = flight(
                    self.brain, frame, k, u[KEY], line, self.reading, tick >= self.block
                )
                if dash:
                    self.request = (tick, dash)
            else:
                self.key, self.gain = balance(self.brain, frame, k, seen, u[KEY], goal)
        if self.key is not None and current:
            answer = u.copy()
            answer[KEY] = self.key
            if answer[3] < 0.5:
                answer[8:10] = 0.0
            if self.request is not None:
                at, direction = self.request
                if tick > at + 7 or b[17] < 0.25:
                    self.request = None
                elif b[20] > 0.5:
                    answer[11] = direction
                    self.triggered = direction
                    self.request = None
                    self.block = tick + 100
            self.changed = not np.array_equal(answer, u)
        if self.log and (self.changed or self.planned):
            depth = NET + s * b[6]
            self.data.append(
                [
                    tick,
                    k,
                    current,
                    self.planned,
                    self.changed,
                    self.gain,
                    self.request is not None,
                    line.x if line else 0.0,
                    line.body if line else 0.0,
                    line.at(depth) - s * b[4] if line else 0.0,
                    np.interp(depth, DIST, line.floor) if line else 0.0,
                    depth,
                    self.triggered,
                    self.key is not None,
                    covered,
                    saving,
                ]
            )
        return answer
