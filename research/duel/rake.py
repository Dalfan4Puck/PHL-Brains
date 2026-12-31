"""Learn which short defensive blade path to try before the attacking stick goes past.

One model predicts physical response and supplies options. The second learns
which option to use (including declining) from repeated CTU play. No access
to a contact flag, true future puck motion, opponent inputs or player IDs.
"""

from dataclasses import dataclass

import numpy as np
import torch
from research.mentor import student
from . import battles, hands, mind, motion

# First option is always the underlying neural policy. The others aim to
# meet, follow through or pull the puck, from either face. The predicted
# path and the actual requests depend on the current observation every step.
ACTIONS = ("ordinary", "meet", "through", "forehand", "backhand", "pull", "out")
N = len(ACTIONS)
LENGTH = 4
GRID = (
    np.stack(np.meshgrid([-1, 0, 1], [-1, -0.5, 0, 0.5, 1], [-1, -0.5, 0, 0.5, 1]), -1)
    .reshape(-1, 3)
    .astype("f")
)


def unit(x, floor=0.12):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(floor)


def opening(o, belief):
    """A nearby attack or a crossing in the next few commands."""
    if o[0, 9] > 0.5 or o[0, 17] > 3.36 or o[0, 18] > 0.45 or o[0, 82] > 5.3 or o[0, 29] > 2.35:
        return False
    if belief[0, 1] > 0.50:
        return False
    body, tip, v = mind.relative(o)
    axis = unit(o[:, 33:35] - body)
    front = float(body[0] @ axis[0])
    pace = float(v[0] @ axis[0])
    later = front + 0.16 * float((v[0] - o[0, 3:5]) @ axis[0])
    gap = np.linalg.norm(tip[0] - o[0, 15:17])
    return (
        max(front, later) > 0.12
        and pace > 1.65
        and (gap <= 1.20 or (belief[0, 2] >= 0.20 and gap <= 2.0))
    )


def choices(prior, request, h):
    """Physical wrist units. All candidates keep the current neural skate request."""
    now = prior[0, 5:8]
    rate = student.LIMIT * np.array([1.0, 0.90, 0.94], "f")
    grid = np.clip(now + GRID * rate * np.array([h, 1, h], "f"), student.LO, student.HI)
    ask = np.repeat(request, 1 + len(grid), axis=0)
    ask[1:, 5:8] = grid
    return ask


def predict(o, prior, ask, t, forward):
    """Three predicted positions in the player's current handed frame."""
    net, (xm, xs, um, us, ym, ys), _ = forward
    phase = np.array([t])
    x = motion.sensors(o, prior[:, 5:8], phase)
    u = motion.command(o, prior[:, 5:8], ask)
    z = torch.from_numpy((x - xm) / xs).clamp(-7, 7).expand(len(ask), -1)
    controls = torch.from_numpy((u - um) / us).clamp(-7, 7)
    return net(z, controls).numpy() * ys + ym + motion.reference(o, phase)


@dataclass
class Contact:
    step: int
    state: np.ndarray
    keys: np.ndarray
    aims: np.ndarray
    direction: np.ndarray


def carried_direction(orientation, o, direction):
    """Turn the stored horizontal vector into today's handed body coordinates."""
    flip = np.array([o[0, 10], 1], "f")
    return mind.rot(orientation, o, direction * flip) * flip


def bounded(prior, orders, velocity):
    """Bound acceleration on the proposed pitch and yaw. The ordinary row is bit identical."""
    if velocity.shape != (2,) or not np.isfinite(velocity).all():
        raise ValueError("Expected prior angular rate")
    limits = student.LIMIT[1:]
    old = prior[0, 6:8]
    initial = np.clip(velocity / limits, -1, 1)
    change = (orders[1:, 6:8] - old) / limits - initial
    fraction = np.minimum(1.0, 0.70 / np.linalg.norm(change, axis=1, keepdims=True).clip(1e-5))
    new = initial + change * fraction
    out = orders.copy()
    out[1:, 6:8] = np.clip(old + new * limits, student.LO[1:], student.HI[1:])
    return out


def menu(
    o,
    one,
    three,
    belief,
    prior,
    request,
    t,
    forward,
    progress,
    last,
    finish=False,
    drive=None,
    velocity=None,
):
    h = o[0, 10]
    sign = np.array([h, 1], "f")
    flip = np.array([h, 1, h], "f")
    ask = choices(prior, request, h)
    if velocity is not None:
        ask = bounded(prior, ask, velocity)
    forecast = predict(o, prior, ask, t, forward)
    blade = forecast[..., :3]
    puck = forecast[0, :, 3:]
    current = battles.pos(o)[0]
    target = puck[-1, :2]
    mid = current[:2] + o[0, 3:5] * 0.10 * sign
    across = unit(target - mid)
    pole = target - o[0, 3:5] * 0.10 * sign + np.array([0.5, -0.30], "f")
    side = unit(pole[[1, 0]] * np.array([1, -1], "f"))
    safe = unit(target - o[0, 33:35] * sign)
    pull = unit(o[0, 3:5] * 0.10 * sign - target)
    direction = np.stack([across * 0, across, -side, side, pull, safe])
    if drive is not None:
        direction = carried_direction(drive[0], o, drive[1])
    # Small pull or sweep around the moving puck. Look at the whole short
    # approach. The player can decline on either side, or after losing reach.
    gap = blade - puck
    gap[..., 2] *= 1.6
    near = np.linalg.norm(gap, axis=2)
    toward = blade[:, -1, :2] - blade[:, 0, :2] - (puck[-1, :2] - puck[0, :2])
    closeness = np.minimum(near[:, -1], near[:, -2] + 0.12)
    clearance = np.array([0.03, 0.38, 0.35, 0.35, 0.23, 0.33], "f")
    if finish:
        # More follow-through after the sweep has gathered pace.
        distance = min(1.0, (progress + 1) / 3)
        clearance = np.array([0, 0.42, 0.47, 0.47, 0.26, 0.42], "f") * (0.58 + distance)
    residual = gap[:, -1:, :2] - direction * clearance[:, None]
    end = np.sqrt((residual**2).sum(-1) + gap[:, -1:, 2] ** 2)
    change = (ask[:, 5:8] - prior[0, 5:8]) * flip / student.LIMIT
    roll = change[:, :1]
    roll_wish = np.array([0, 0, -1, 1, -1, 1], "f")
    loss = (
        0.58 * closeness[:, None]
        + 0.95 * end
        - 0.24 * (toward @ direction.T)
        + 0.055 * (roll - roll_wish) ** 2
        + 0.013 * (change * change).sum(-1, keepdims=True)
    )
    if finish:
        # Avoid turning straight back while crossing the puck.
        loss -= 0.37 * (toward @ direction.T)
        if progress:
            loss += 0.12 * np.maximum(0, -change * last).sum(-1, keepdims=True)
            roll_target = np.array([0, 0, -2, 2, -2, 2], "f")
            loss += 0.05 * ((ask[:, 5:6] * h - roll_target).clip(-2, 2) ** 2)
    if progress:
        loss += 0.061 * ((change - last) ** 2).sum(-1, keepdims=True)
    index = np.r_[0, np.argmin(loss[1:], axis=0) + 1]
    state = np.r_[mind.perception(o, one, three)[0], belief[0], hands.signal(request, prior, h)].astype(
        "f"
    )
    body, stick, vel = mind.relative(o)
    axis = unit(o[:, 33:35] - body)
    state = np.r_[state, body[0] @ axis[0], vel[0] @ axis[0], (stick[0] - o[0, 15:17]) * sign].astype(
        "f"
    )
    chosen = ask[index]
    poses = blade[index]
    k = np.column_stack(
        [
            np.eye(N, dtype="f"),
            change[index],
            chosen[:, 5:8] * flip,
            (chosen[:, 5:8] - request[0, 5:8]) * flip,
            poses.reshape(N, -1),
            (poses - blade[:1]).reshape(N, -1),
            gap[index].reshape(N, -1),
            near[index],
            toward[index],
            toward[index] @ safe,
            toward[index] @ side,
        ]
    ).astype("f")
    return Contact(t, state, k, chosen, direction)


class Sweep:
    """One short intervention at a time. Continue to observe the carrier while reaching."""

    length = LENGTH
    earliest = 3
    finish = False
    velocity = None

    def __init__(self, forward, decide=None, once=False):
        self.forward = forward
        self.decide = decide
        self.once = once
        self.reset()

    def reset(self):
        self.t = self.off = self.left = self.count = 0
        self.key = 0
        self.first = self.current = self.last = self.drive = None
        self.output = [0.0] * 4

    @torch.inference_mode()
    def act(self, o, one, three, belief, prior, request):
        t = self.t
        self.t += 1
        self.current = None
        self.output = [0.0] * 4
        if self.off:
            self.off -= 1
        if self.left and (o[0, 9] > 0.5 or o[0, 17] > 3.78 or o[0, 18] > 0.58 or belief[0, 1] > 0.67):
            self.left = 0
        if not self.left:
            if (
                self.off
                or (self.once and self.first is not None)
                or t < self.earliest
                or not opening(o, belief)
            ):
                return request
        progress = (self.length - self.left) if self.left else 0
        data = menu(
            o,
            one,
            three,
            belief,
            prior,
            request,
            t,
            self.forward,
            progress,
            self.last,
            self.finish,
            self.drive if self.left else None,
            self.velocity,
        )
        if not self.left:
            self.current = data
            if self.decide is None:
                return request
            self.key, self.gain = self.decide(data.state, data.keys)
            if not 0 <= self.key < N:
                raise ValueError("Unknown stroke")
            if self.first is None:
                self.first = data
            if not self.key:
                self.off = 2
                self.output = [0.0, float(self.gain), 0.0, 0.0]
                return request
            self.off = 10
            self.left = self.length
            if self.finish:
                self.drive = (o[:, :15].copy(), data.direction.copy())
        self.left -= 1
        chosen = data.aims[self.key : self.key + 1].copy()
        rate = chosen[0, 5:8] - prior[0, 5:8]
        self.last = rate * np.array([o[0, 10], 1, o[0, 10]], "f") / student.LIMIT
        changed = not np.array_equal(chosen, request)
        self.count += int(changed)
        # Negative codes distinguish these six-decision checks from four-step carry strokes in films.
        self.output = [
            -float(self.key) if self.finish else float(self.key),
            float(self.gain),
            float(self.length - self.left),
            float(changed),
        ]
        return chosen if changed else request


class Follow(Sweep):
    """Keep the original direction of a check while updating the puck prediction."""

    length = 6
    earliest = 1
    finish = True


class SmoothFollow(Follow):
    """Record the intervening wrist rates even when no check is being attempted."""

    def reset(self):
        super().reset()
        self.before = self.velocity = None

    def act(self, o, one, three, belief, prior, request):
        current = prior[0, 6:8]
        self.velocity = np.zeros(2, "f") if self.before is None else current - self.before
        self.before = current.copy()
        return super().act(o, one, three, belief, prior, request)


SMOOTH = tuple("smooth-" + k if i else k for i, k in enumerate(ACTIONS))
