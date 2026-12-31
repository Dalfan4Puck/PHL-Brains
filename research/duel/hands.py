"""Choose among learned PHL paths in a contest and re-aim at each decision."""

from dataclasses import dataclass
import numpy as np
import torch
from research.mentor import student
from . import intent, forecast, battles, mind, translate, motion

# Entry zero always keeps the original neural controls. Positive and negative
# excursions use one learned scale across the entire path, in stick space.
ACTIONS = np.array([[-1, 0]] + [[c, q] for q in (0, -1, 1) for c in range(4)], "f")
N = len(ACTIONS)
LENGTH = 4
HORIZON = 39
DURATION = 180
OFF = 10
DATES = np.array((0,) + battles.FUTURE)
TIMES = np.arange(LENGTH)[:, None] + DATES[None, 1:]
RECENTER = np.stack([np.interp(TIMES, DATES, row) for row in np.eye(4, dtype="f")], -1).astype("f")


def radius(o):
    """Availability of an observed pressure play, independent of the possession label."""
    if o[0, 9] > 0.5 or o[0, 17] >= 3.7 or o[0, 18] > 0.4 or o[0, 82] >= 6.2 or o[0, 29] > 2.15:
        return False
    foe = o[0, 86:88] + 0.10 * o[0, 84:86] - o[0, 15:17]
    gap = np.linalg.norm(foe)
    return gap < 2.45 and min(gap, o[0, 29]) < 1.12


def paths(blade, means, spread):
    """Shape (12,3,3). Excursions follow the tangent to the projected swing."""
    modes = ACTIONS[1:, 0].astype(int)
    offset = ACTIONS[1:, 1, None, None]
    line = means[modes].copy()
    joint = blade[:2] + np.array([0.5, -0.30], "f") + line[..., :2]
    edge = joint[..., [1, 0]] * np.array([1, -1], "f")
    edge /= np.linalg.norm(edge, axis=-1, keepdims=True).clip(0.4)
    scale = np.minimum(spread[modes, :, :1], np.array([0.18, 0.41, 0.65], "f")[None, :, None])
    line[..., :2] += offset * edge * scale
    return line


def signal(request, prior, h):
    """Both wrist and feet are in handed coordinates."""
    u = request[0, :8].copy()
    u[[0, 5, 7]] *= h
    v = prior[0, 5:8] * np.array([h, 1, h], "f")
    return np.r_[u[:5], v, u[5:] - v, motion.wrist_map(v[None])[0]].astype("f")


def information(o, one, three, belief, prior, request, forecast_values, read):
    """No labels, no opponent inputs. The last four readings are both gaps and both changes."""
    h = o[0, 10]
    sign = np.array([h, 1], "f")
    ours = o[0, 33:35] * sign
    attack = o[0, 30:32] * sign
    wall = o[0, 37:39] * sign
    body, _, vel = mind.relative(o)
    axis = ours - body[0] * sign
    away = axis / np.linalg.norm(axis).clip(0.2)
    trailing = (body[0] * sign) @ away
    rush = (vel[0] * sign) @ away
    return np.r_[
        read[0],
        forecast_values,
        belief[0, 3:11],
        signal(request, prior, h),
        ours,
        attack,
        wall,
        trailing,
        rush,
        (o[0, 24:26] - one[0, 24:26]) * sign * 30,
        (o[0, 24:26] - three[0, 24:26]) * sign * 10,
        o[0, 26] - three[0, 26],
        o[0, 88],
        o[0, 90],
        o[0, 10],
    ].astype("f")


def options(o, one, three, belief, prior, request, t, motor, plans, logp, width):
    """Rate distinct paths, their initial control and their projected relation to the puck."""
    h = o[0, 10]
    sign = np.array([h, 1], "f")
    flip = np.array([h, 1, h], "f")
    net, mu, sd = motor
    state = translate.state(o, one, three, prior[:, 5:8], request[:, :5], request[:, 5], np.array([t]))
    x = ((torch.from_numpy(state) - mu) / sd).clamp(-6, 6)
    change = net(x.expand(len(plans), -1), torch.from_numpy(plans)).numpy() * student.LIMIT[1:]
    now = prior[0, 5:8] * flip
    u = np.clip(now[None, 1:] + change, student.LO[1:], student.HI[1:])
    target = np.column_stack([np.full(len(plans), h * request[0, 5], "f"), u])
    original = request[0, 5:8] * flip
    point = battles.pos(o)[0]
    travel = belief[0, 11:15].reshape(2, 2) * mind.SCALES[:2, None]
    time = DATES[1:, None].astype("f") / 30
    shift = travel[[0, 0, 1]] * np.array([[2 / 3], [4 / 3], [7 / 6]], "f")
    puck = (o[0, 15:17] + shift - time * o[0, 3:5]) * sign
    other = (o[0, 86:88] + 0.1 * o[0, 84:86] + time * (o[0, 84:86] - o[0, 3:5])) * sign
    modes = ACTIONS[1:, 0].astype(int)
    k = [
        ACTIONS[1:, 1],
        logp[modes],
        width[modes, :, 0],
        target[:, 1:] - now[1:],
        target[:, 1:] - original[1:],
        motion.wrist_map(target) - motion.wrist_map(original[None]),
    ]
    for j in range(3):
        d = point + plans[:, j]
        gap = d[:, :2] - puck[j]
        rival = d[:, :2] - other[j]
        k.extend(
            [
                plans[:, j],
                d[:, 2],
                gap,
                np.linalg.norm(gap, axis=1),
                rival,
                np.linalg.norm(rival, axis=1),
            ]
        )
    features = np.column_stack(k).astype("f")
    keys = np.zeros((N, features.shape[1] + 1), "f")
    keys[0, 0] = 1.0
    keys[1:, 1:] = features
    return keys, u


@dataclass
class Menu:
    step: int
    state: np.ndarray
    keys: np.ndarray
    poses: np.ndarray
    aims: np.ndarray


class Choose:
    """A rollout selects just one motion. A live player can use both skills repeatedly."""

    def __init__(self, models, decide=None, once=False):
        self.style, self.motor, self.risk = models
        self.reader = intent.Read(self.risk)
        self.decide = decide
        self.once = once
        self.reset()

    def reset(self):
        self.reader.reset()
        self.t = 0
        self.key = 0
        self.left = self.off = self.count = 0
        self.first = None
        self.current = None
        self.output = [0.0] * 4

    def make(self, o, one, three, belief, prior, request, read, t):
        net, mu, sd = self.style
        z = torch.from_numpy(battles.inputs(o, one, three))
        logp, line, spread = net(((z - mu) / sd).clamp(-6, 6))
        if line.shape != (1, 4, 3, 3):
            raise ValueError("Wrong shape of PHL paths")
        project = forecast.predict(torch.from_numpy(read), self.risk)[0].numpy()
        state = information(o, one, three, belief, prior, request, project, read)
        point = battles.pos(o)[0]
        plan = paths(point, line[0].numpy(), spread[0].numpy())
        keys, aims = options(
            o,
            one,
            three,
            belief,
            prior,
            request,
            t,
            self.motor,
            plan,
            logp[0].numpy(),
            spread[0].numpy(),
        )
        loc = np.zeros((N - 1, 4, 3), "f")
        loc[:, 1:] = plan
        loc += point
        return Menu(t, state, keys, loc, aims)

    @torch.inference_mode()
    def act(self, o, one, three, belief, prior, request):
        self.current = None
        self.output = [0.0] * 4
        t = self.t
        self.t += 1
        read = self.reader.inputs(o, one, three, belief)
        if self.off:
            self.off -= 1
        if self.left and (o[0, 9] > 0.5 or o[0, 17] > 4.1 or o[0, 18] > 0.67):
            self.left = 0
        if (
            not self.left
            and not self.off
            and read is not None
            and radius(o)
            and (not self.once or self.first is None)
        ):
            menu = self.make(o, one, three, belief, prior, request, read, t)
            self.current = menu
            if self.decide is None:
                return request
            self.key, self.gain = self.decide(menu.state, menu.keys)
            if not 0 <= self.key < N:
                raise ValueError("Unknown movement")
            if self.first is None:
                self.first = menu
            if not self.key:
                self.off = 3
                self.output = [0.0, self.gain, 0.0, 0.0]
                return request
            self.off = OFF
            self.left = LENGTH
            self.path = menu.poses[self.key - 1]
            self.aim = menu.aims[self.key - 1]
        if not self.left:
            return request
        i = LENGTH - self.left
        self.left -= 1
        if not i:
            wish = self.aim
        else:
            net, mu, sd = self.motor
            state = translate.state(
                o, one, three, prior[:, 5:8], request[:, :5], request[:, 5], np.array([t])
            )
            x = ((torch.from_numpy(state) - mu) / sd).clamp(-6, 6)
            relative = RECENTER[i] @ self.path - battles.pos(o)
            y = net(x, torch.from_numpy(relative[None]))[0].numpy() * student.LIMIT[1:]
            wish = prior[0, 6:8] * np.array([1, o[0, 10]], "f") + y
        # Handed to physical. Wheel and feet remain in the neural player's hands.
        aim = wish * np.array([1, o[0, 10]], "f")
        mix = (0.87, 0.94, 0.78, 0.52)[i]
        p = prior[0, 6:8]
        out = request.copy()
        u = out[0, 6:8]
        u[:] = np.clip(
            p + np.clip(mix * (aim - p) + (1 - mix) * (u - p), -student.LIMIT[1:], student.LIMIT[1:]),
            student.LO[1:],
            student.HI[1:],
        )
        changed = float(np.max(abs(request[0, 6:8] - u)) > 1e-5)
        self.count += int(changed)
        self.output = [float(self.key), float(self.gain), float(i + 1), changed]
        return out if changed else request
