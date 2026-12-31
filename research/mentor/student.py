"""A recurrent wrist for the night brain. One learned action per observation.
No teacher, future frame, start identifier, score or contact sensor at inference.
"""

from pathlib import Path
import json
import numpy as np
import torch
from torch import nn

# In wrist order (roll, pitch, yaw). Physical bounds of one controller update.
SCALE = np.array([1.0, 10.0, 15.0], "f")
LIMIT = np.array([1.0, 11.5, 17.0], "f")
LO = np.array([-4.0, -25.0, -92.5], "f")
HI = np.array([4.0, 80.0, 92.5], "f")


def angles(p):
    """Horizontal reach of the stick in its own handed frame, in degrees."""
    x, z = p[:, 0] + 0.5, p[:, 1] - 0.30
    pitch = np.rad2deg(np.arccos(np.clip(np.hypot(x, z) / 2.50, 0.0, 1.0)))
    yaw = np.rad2deg(np.arctan2(x, z))
    return np.column_stack([pitch.clip(-25, 80), yaw.clip(-92.5, 92.5)])


def flip(hand):
    return np.stack([hand, np.ones_like(hand), hand], axis=-1)


def reset_wrist(o):
    a = angles(o[:, 24:26] * flip(o[:, 10])[:, :2])
    return np.column_stack([np.zeros(len(o), "f"), a])


def features(o, last, old, rate, feet):
    """Geometry, optical motion since the previous observation and the skater's current keys.
    Mirror to one hand. The second axis of each pair points forward. All arrays have a batch axis.
    """
    h = o[:, 10]
    side = flip(h)[:, :2]
    p = o[:, 15:17] * side
    b = o[:, 24:26] * side
    speed = o[:, 3:5] * side
    puck = o[:, 19:21] * side - speed
    blade = o[:, 27:29] * side - speed
    spin = np.clip(30.0 * (last[:, 13] * o[:, 14] - last[:, 14] * o[:, 13]) * h, -6.0, 6.0)

    def turn(q):
        return spin[:, None] * np.column_stack([-q[:, 1], q[:, 0]])

    v = puck + turn(p)
    w = blade + turn(b)
    gap = p - b
    sep = v - w
    transit = np.clip(-(gap * sep).sum(1) / (sep**2).sum(1).clip(0.01), 0.0, 0.21)
    approach = gap + transit[:, None] * sep
    tangent = np.column_stack([b[:, 1] - 0.30, -b[:, 0] - 0.5])
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True).clip(0.3)

    def local(q):
        return np.column_stack([(tangent * q).sum(1), tangent[:, 0] * q[:, 1] - tangent[:, 1] * q[:, 0]])

    # Supply both world and local relative motion. A short projected angle greatly
    # reduces the error of estimating a fast pass in degrees from metre inputs.
    a = angles(p)
    a1 = angles(p + 0.06 * v)
    a2 = angles(p + 0.14 * v)
    ab = angles(b)
    delta = (o[:, [15, 16, 18, 24, 25, 26]] - last[:, [15, 16, 18, 24, 25, 26]]) * np.column_stack(
        [side, side[:, 1], side, side[:, 1]]
    )
    x = np.column_stack(
        [
            o[:, [2, 5, 6, 7, 8, 9, 17, 18, 21, 22, 23, 26, 29, 36, 39, 40]],
            speed,
            o[:, 13:15] * side,
            o[:, 30:32] * side,
            o[:, 37:39] * side,
            spin,
            p,
            b,
            puck,
            blade,
            v,
            w,
            gap,
            sep,
            gap + 0.05 * sep,
            transit,
            approach,
            local(gap),
            local(sep),
            local(v),
            local(w),
            a,
            ab,
            a1,
            a2,
            a - old[:, 1:],
            a1 - old[:, 1:],
            a2 - old[:, 1:],
            ab - old[:, 1:],
            np.clip(a - old[:, 1:], -12.0, 12.0),
            np.clip(a1 - old[:, 1:], -12.0, 12.0),
            delta,
            old,
            rate,
            np.column_stack([feet[:, 0] * h, feet[:, 1:5]]),
        ]
    )
    return x.astype("f", copy=False)


def pressure(o, last):
    """Approach speed and lane to the closest opponent. Rival sensors already lag by 100 ms."""
    h = flip(o[:, 10])[:, :2]

    def project(x, s):
        return x[:, s : s + 2] * h

    r = project(o, 80)
    tip = project(o, 86)
    vr = project(o, 84)
    puck = project(o, 15)
    us = project(o, 24)
    # Changes of separation partly cancel skater translation in the moving frame.
    old = project(last, 86) - project(last, 15)
    to = tip - puck
    trend = ((to - old) * 30.0).clip(-21, 21)
    to_us = tip - us

    def close(x):
        return np.clip(x, -6.0, 6.0)

    # Map absent players to the same far distance as out-of-play rivals.
    mask = o[:, 82:83] < 12
    contact = np.column_stack(
        [r, tip, vr, to, to_us, r - puck, trend, to + 0.1 * trend, to + 0.20 * trend]
    )
    contact = np.where(mask, close(contact), 0.0)
    return np.column_stack(
        [
            contact,
            mask,
            np.clip(o[:, [41, 42, 82, 88, 89]], 0, 8),
            o[:, 26] - o[:, 18],
            ((o[:, 26] - last[:, 26]) * 30).clip(-9, 9),
            o[:, 26] - last[:, 26] - o[:, 18] + last[:, 18],
            np.linalg.norm(to.clip(-6, 6), axis=-1).clip(0, 4) * mask[:, 0],
            (o[:, 29] - last[:, 29]).clip(-2, 2),
            np.clip(o[:, 36] - o[:, 39] * 0.35, -1, 6),
            np.clip(puck[:, 0] * to[:, 1] - puck[:, 1] * to[:, 0], -6, 6) * mask[:, 0],
        ]
    ).astype("f")


def approach(o, before):
    """Optical motion over the last three decisions. No access to touch labels."""
    hand = o[:, 10:11]
    p = o[:, 15:17]
    b = o[:, 24:26]
    gap = p - b
    old = before[:, 15:17] - before[:, 24:26]
    v = o[:, 19:21] - o[:, 27:29]
    side = flip(hand[:, 0])[:, :2]
    h = o[:, 26] - o[:, 18]
    z = before[:, 26] - before[:, 18]
    dp = 10 * (gap - old)
    df = (o[:, 29] - before[:, 29]) * 10.0

    def flat(xy):
        return np.linalg.norm(xy, axis=1)

    # Estimate movement independently from sampled positions and velocities.
    def dot(x, y):
        return np.sum(x * y, axis=1)

    def cross(x, y):
        return (x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]) * hand[:, 0]

    radial = gap / flat(gap)[:, None].clip(0.12)
    k = np.column_stack(
        [
            df,
            10 * (h - z),
            h,
            np.abs(h),
            h + 0.06 * 10 * (h - z),
            o[:, 29] + 0.09 * df,
            flat(p) - flat(b),
            10 * (flat(b) - flat(before[:, 24:26])),
            10 * (flat(p) - flat(before[:, 15:17])),
            gap * side,
            dp * side,
            (gap + 0.10 * dp) * side,
            dot(radial, v),
            cross(radial, v),
            dot(radial, dp),
            cross(radial, dp),
            flat(dp - v),
            np.abs(o[:, 26]),
            o[:, 26] - before[:, 26],
            o[:, 18] - before[:, 18],
            (o[:, 29] - 0.38).clip(-0.45, 0.45),
        ]
    )
    return k.clip(-8, 8).astype("f")


class Wrist(nn.Module):
    def __init__(self, inputs, width=160, memory=96, outputs=27):
        super().__init__()
        self.config = dict(inputs=inputs, width=width, memory=memory, outputs=outputs)
        self.eye = nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.mind = nn.GRU(width, memory, batch_first=True)
        self.motor = nn.Sequential(
            nn.Linear(memory + width, width), nn.SiLU(), nn.Linear(width, outputs)
        )

    def forward(self, x, state=None):
        a = self.eye(x)
        y, state = self.mind(a, state)
        return self.motor(torch.cat((a, y), -1)), state


def save(path, model, mu, sd, notes):
    info = json.dumps(
        dict(config=model.config, notes=notes, format="phl.link-student.v1"), sort_keys=True
    )
    arrays = {k: v.detach().float().cpu().numpy() for k, v in model.state_dict().items()}
    with Path(path).open("xb") as f:
        np.savez_compressed(f, settings=np.frombuffer(info.encode(), "u1"), mu=mu, sd=sd, **arrays)


def load(path):
    with np.load(path, allow_pickle=False) as f:
        info = json.loads(f["settings"].tobytes())
        if info["format"] != "phl.link-student.v1":
            raise ValueError("Expected a Link student")
        if info["notes"].get("router"):
            from .route import Routed

            model = Routed(**info["config"])
        else:
            model = Wrist(**info["config"])
        model.load_state_dict({k: torch.from_numpy(f[k]) for k in model.state_dict()})
        return model.eval(), f["mu"], f["sd"], info["notes"]


class Motor:
    def __init__(self, weights):
        self.model, self.mu, self.sd, self.notes = (
            load(weights) if isinstance(weights, (str, Path)) else weights
        )
        self.reset()

    def reset(self):
        self.last = self.old = self.rate = self.state = None
        self.trail = []

    @torch.inference_mode()
    def step(self, obs, feet, proposal=None):
        h = flip(obs[:, 10])
        if self.last is None:
            self.last = obs
            self.old = reset_wrist(obs)
            self.rate = np.zeros_like(self.old)
        x = features(obs, self.last, self.old, self.rate, feet)
        if self.notes.get("opposed"):
            x = np.column_stack([x, pressure(obs, self.last)])
        if self.notes.get("approach"):
            x = np.column_stack([x, approach(obs, self.trail[0] if self.trail else obs)])
            self.trail = (self.trail + [obs.copy()])[-3:]
        y, self.state = self.model(
            torch.from_numpy(((x - self.mu) / self.sd).clip(-6, 6))[:, None], self.state
        )
        change = y[:, 0, :3].numpy() * SCALE
        target = np.clip(self.old + np.clip(change, -LIMIT, LIMIT), LO, HI)
        if self.notes.get("kind") == "lesson2":
            # A roll change is a direction, not a continuous angle. Predict
            # the discrete control in the same mirrored frame as pitch/yaw.
            target[:, 0] = np.clip(self.old[:, 0] + y[:, 0, 28:31].argmax(-1).numpy() - 1, -4.0, 4.0)
            if proposal is not None:
                # Confidence of seeing a near puck in the next twelve observations.
                # Both proposals are neural. Neither reads or queries the teacher.
                p = y[:, 0, 27:28].sigmoid().numpy()
                w = np.clip((p - 0.12) / 0.80, 0, 1)
                prior = proposal * h
                blend = w * target + (1.0 - w) * prior
                target = np.clip(self.old + np.clip(blend - self.old, -LIMIT, LIMIT), LO, HI)
        target[:, 0] = np.rint(target[:, 0])
        self.rate = target - self.old
        self.old = target
        self.last = obs.copy()
        return h * target


class Student:
    """The neural brain keeps its feet and receives the commands actually played."""

    def __init__(self, base, weights):
        self.base = base
        self.motor = Motor(weights)

    def reset(self):
        self.motor.reset()
        self.base.reset()

    @torch.inference_mode()
    def step(self, obs, roles):
        from research.brain.net import encode

        u = self.base.step(obs, roles)
        seats = np.flatnonzero(roles)
        u[seats, 5:8] = self.motor.step(obs[seats], u[seats, :5], u[seats, 5:8])
        j = self.base.brain.cells
        self.base.memory[0, seats, j : j + 4] = (encode(torch.from_numpy(u[seats])) + 1).to(
            self.base.memory
        )
        return u
