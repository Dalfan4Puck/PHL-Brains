from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

import phl_brains.ctu.roster.team.giving as giving
import phl_brains.ctu.roster.team.runner as runner
import phl_brains.ctu.roster.team.sweep as sweep
from phl_brains.ctu.roster.data import blade, body_axes, flat, length

DRAG = np.array(
    [
        0.03976086527109146,
        0.13518252968788147,
        0.22783933579921722,
        0.3178119659423828,
        0.4051772654056549,
        0.49001213908195496,
        0.572388768196106,
        0.6523791551589966,
        0.7300517559051514,
        0.8054742813110352,
        0.8787111043930054,
        0.9498267769813538,
        1.0188815593719482,
        1.0859359502792358,
        1.151047945022583,
        1.2142727375030518,
    ],
    dtype="<f4",
)

TIMES = np.array(
    [
        0.4399999976158142,
        0.5379999876022339,
        0.6359999775886536,
        0.734000027179718,
        0.8320000171661377,
        0.9300000071525574,
        1.027999997138977,
        1.1260000467300415,
        1.2239999771118164,
        1.3220000267028809,
        1.4199999570846558,
        1.5180000066757202,
        1.6160000562667847,
        1.7139999866485596,
        1.812000036239624,
        1.909999966621399,
    ],
    dtype="<f4",
)


@dataclass
class Option:
    actor: int
    receiver: int
    score: float
    probability: float
    time: float
    controls: np.ndarray
    catch: np.ndarray


class Passing:
    @torch.inference_mode()
    def forecast(self, frame, i, base):
        f, b = (frame.f, frame.b[i])
        grip = np.array([b[35] * b[1], frame.aim[i, 0], frame.aim[i, 1] * b[1]], "f")
        obs = giving.context(f, b, grip)
        poses = sweep.options(obs, grip, self.library, self.exclude)
        action = np.zeros((len(poses), 12, 8), "f")
        action[:, :, :5] = base[:5]
        action[:, :, 0] *= b[1]
        action[:, :, 5:] = poses
        values = [
            m(torch.from_numpy(obs[None]), torch.from_numpy(grip[None]), torch.from_numpy(action[None]))
            for m in self.nets
        ]
        pred = torch.stack([z[0][0] for z in values])
        scores = torch.stack([z[1][0].sigmoid() for z in values])
        scale = torch.stack([z[2][0, :, -1].exp() for z in values])
        mean = pred.mean(0).numpy()
        quality = scores.mean(0).numpy()
        spread = scale.mean(0).numpy() * 9.0
        spread += pred[:, :, -1, 6:8].std(0, unbiased=False).numpy()
        axes = np.stack(body_axes(b))
        p = flat(f[4:7])
        position = p + mean[:, -1, 3:5] @ axes
        movement = mean[:, -1, 6:8] @ axes
        tail = position[:, None] + DRAG[None, :, None] * movement[:, None]
        return (sweep.reverse_hands(action, b), tail, movement, quality[:, -1], spread)

    @staticmethod
    def destinations(y, js):
        s = y["s"][js]
        sign = s[:, 0, None, None]
        velocity = y["future"][js] * 8.0 * sign
        duration = (TIMES + 0.1)[None, :]
        a = ((duration - 0.5) / 0.5).clip(0.0, 1.0)[..., None]
        b = ((duration - 1.0) / 0.7).clip(0.0, 1.0)[..., None]
        ahead = (1 - a) * velocity[:, 0:1] + (a - b) * velocity[:, 1:2] + b * velocity[:, 2:3]
        centre = s[:, None, 3:5] + (0.12 * s[:, None, 5:7] + 0.88 * ahead) * duration[..., None]
        trend = y["trend"][js, :, 2:] * 2.3 * sign
        stick = (1 - a) * trend[:, 0:1] + (a - b) * trend[:, 1:2] + b * trend[:, 2:3]
        live = s[:, None, 9:11] - s[:, None, 3:5]
        return (centre, centre + (0.16 * live + 0.84 * stick))

    def consider(self, frame, y, i, base, ranked=False):
        f, b = (frame.f, frame.b[i])
        if b[2] or b[0] == 0 or f[5] > 0.46:
            return None
        s = y["s"]
        p = flat(f[4:7])
        qs = np.flatnonzero(y["mates"][i])
        current = length(s[qs, 3:5] - p)
        js = qs[(current > 3.3) & (current < 30.0)]
        if len(js) == 0 or length(blade(b)[0] - f[4:7]) > 0.91:
            return None
        actions, tail, velocity, q, spread = self.forecast(frame, i, base)
        receiver, stick = self.destinations(y, js)
        guess = y["flight"][i, js]
        drop = s[js, 3:5] + guess[:, :2] * 9.0 * b[0]
        when = (guess[:, 2] * 1.5).clip(0.45, 1.9)
        pace = (guess[:, 3] * 20.0).clip(7.0, 26.0)
        requested = 0.74 * stick + 0.26 * drop[:, None]
        extension = 0.9 + np.maximum(0, TIMES[None] - 0.5) * 0.72
        err = tail[None] - requested[:, None]
        gap = length(err)
        speed = length(velocity)
        miss = length(tail[None] - receiver[:, None])
        diff = tail - p
        direction = diff / length(diff).clip(0.3)[..., None]
        error_scale = length(spread[:, None, :] * direction[..., ::-1])
        sigma = extension + 0.22 * TIMES[None] * error_scale
        grade = np.exp(-0.5 * (gap / sigma) ** 2) / np.sqrt(sigma)
        grade *= np.exp(-0.5 * (np.maximum(0.0, miss - 2.1) / 1.25) ** 2)
        room = y["room"][js, :4]
        clearance = np.minimum(room[:, 2], room[:, 3])
        space = np.minimum(room[:, 0], room[:, 1])
        safety = 0.2 + 0.8 * np.minimum(1.0, (0.7 * clearance + 0.3 * space) / 2.4)
        retention = y["retain"][i, js]
        timing = np.exp(-0.5 * ((TIMES[None] - when[:, None]) / 0.8) ** 2)
        speed_fit = np.exp(-0.5 * ((speed[None] - pace[:, None]) / 12.0) ** 2)
        real = q[:, 3] ** 0.68 * np.clip((speed - 4.0) / 5.0, 0.0, 1.0)
        decision = 0.35 + 0.65 * y["recipient"][i, js] ** 0.48
        value = grade * decision[:, None, None] * safety[:, None, None] * real[None, :, None]
        value *= (0.64 + 0.36 * timing[:, None]) * (0.68 + 0.32 * speed_fit[:, :, None])
        value *= 0.45 + 0.55 * retention[:, None, None]
        value *= np.clip(0.98 - 0.022 * error_scale, 0.5, 1.0)[None, :, :]
        value *= np.where(length(diff) > 3.6, 1.0, 0.0)[None]
        if ranked:
            return dict(
                js=js,
                actions=actions,
                tail=tail,
                velocity=velocity,
                quality=q,
                spread=spread,
                body=receiver,
                stick=stick,
                requested=requested,
                value=value,
                sigma=sigma,
                gap=gap,
                real=real,
            )
        j, a, t = np.unravel_index(value.argmax(), value.shape)
        return Option(
            int(i),
            int(js[j]),
            float(value[j, a, t]),
            float(q[a, 3]),
            float(TIMES[t]),
            actions[a],
            tail[a, t].copy(),
        )


class Distribute(runner.Combine):
    def begin(self, play):
        super().begin(play)
        self.release = None
        self.ready = 0
        self.pending = None

    def check(self, frame, u):
        i = self.contest
        if i < 0 or self.tick % 4 or self.tick < self.ready or (not self.y["mates"][i].any()):
            return
        p = self.passing.consider(frame, self.y, i, u[i])
        if p is None:
            return
        self.plan[i, 11:14] = (p.score, p.probability, p.time)
        ask = float(self.y["soon"][i, 1])
        ask_scale = 0.73 + 0.63 * min(1.0, ask / 0.095)
        if p.score * ask_scale >= self.threshold:
            self.release = p
            self.sent = self.tick
            self.ready = self.tick + 27
            self.pending = p
            self.skill.reset()

    def modify(self, frame, u):
        self.plan[:, 9] = -1
        self.plan[:, 11:] = 0
        if self.release is None:
            u = super().modify(frame, u)
            self.check(frame, u)
        if self.release is not None:
            p = self.release
            elapsed = self.tick - self.sent
            u[p.actor, :8] = p.controls[elapsed]
            self.plan[:, 10] = 0
            self.plan[p.actor, 9:14] = (p.receiver, 2, p.score, p.probability, p.time)
            if elapsed == len(p.controls) - 1:
                self.release = None
        return u
