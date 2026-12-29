from __future__ import annotations

import numpy as np
import torch

import phl_brains.ctu.roster.mechanics.aim as aim
import phl_brains.ctu.roster.mechanics.launch as launch
import phl_brains.ctu.roster.mechanics.launch_motion as launch_motion
import phl_brains.ctu.roster.mechanics.measures as measures
import phl_brains.ctu.roster.team.options as options
import phl_brains.ctu.roster.team.serve as serve
from phl_brains.ctu.roster.data import body_axes, flat, length


def travel(speed, lift, elapsed):
    """CTU drag for the fast part, followed by ordinary exponential glide."""
    speed = speed.copy()
    lift = lift.copy()
    x = np.zeros_like(speed)
    y = np.zeros_like(speed)
    for j in range(16):
        h = np.clip(elapsed - 0.01 * j, 0.0, 0.01)
        excess = (np.hypot(speed, lift) - 20.0).clip(0.0, 37.0)
        d = 1.0 - 0.3 * h * (1.0 + 0.0014 * excess**3)
        speed *= d
        lift = (lift - 9.81 * h) * d
        x += h * speed
        y += h * lift
    t = (elapsed - 0.16).clip(0.0)
    fade = np.exp(-0.3 * t)
    glide = (1.0 - fade) / 0.3
    x += speed * glide
    y += (lift + 32.7) * glide - 32.7 * t
    return (x, y, speed * fade, (lift + 32.7) * fade - 32.7)


def wrist_grid(shooter, z, keys, targets, exclude=-1, n=10, extras=36):
    groups = []
    for point in targets:
        u, _ = launch_motion.propose(
            z, keys[:5], shooter.book, shooter.search[:extras], count=n, exclude=exclude, goal=point
        )
        groups.append(u[1:])
    all_ = np.concatenate(groups)
    pack = np.ascontiguousarray(all_[:, :, 5:8].astype("f"))
    hashable = (
        pack.reshape(len(pack), -1)
        .view(np.dtype((np.void, pack.shape[1] * pack.shape[2] * pack.itemsize)))
        .reshape(-1)
    )
    _, first = np.unique(hashable, return_index=True)
    return all_[np.sort(first)]


@torch.inference_mode()
def rollout(shooter, z, cmd):
    samples = np.broadcast_to(z, (len(cmd), len(z)))
    packed = launch.prepare(samples, cmd)
    pred = [m(*packed) for m in shooter.models]
    quality = torch.stack([r[2].sigmoid() for r in pred]).mean(0).numpy()
    w = torch.cat([r[3].softmax(-1) for r in pred], -1).numpy() / len(pred)
    raw = torch.cat([r[4] for r in pred], -2).numpy()
    sigma = torch.cat([r[5] for r in pred], -2).numpy()
    position, v, dev = launch.restore(z, raw, sigma)
    delay = raw[..., 6].clip(0.02, 0.43)
    radius = length(flat(v))
    direction = flat(v) / radius[..., None].clip(0.05)
    x, y, vx, vy = travel(radius, v[..., 1], 0.4 - delay)
    start = flat(position) + x[..., None] * direction
    speed = vx[..., None] * direction
    minimum = position[..., 1] + y
    path = torch.stack([r[0] for r in pred]).mean(0).numpy()
    taps = torch.stack([r[1].sigmoid() for r in pred]).mean(0).numpy()
    last = (path[:, -2] * 2.0 + path[:, -1]) / 3.0
    right, front = body_axes(z[12:60])
    axes = np.stack((right, front))
    point = z[[4, 6]] + last[:, 3:5] @ axes
    velocity = last[:, 6:8] @ axes
    horizontal = (w[..., None] * speed).sum(1)
    centre = (w[..., None] * start).sum(1)
    std = np.sqrt((w[..., None] * ((speed - horizontal[:, None]) ** 2 + flat(dev) ** 2)).sum(1))
    gap = length(horizontal - velocity)
    cv = np.exp(-0.5 * (gap / 7.0) ** 2)
    centre = 0.82 * centre + 0.18 * point
    horizontal = 0.82 * horizontal + 0.18 * velocity
    pace = length(horizontal)
    tail = centre[:, None] + serve.DRAG[None, :, None] * horizontal[:, None]

    def logistic(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -18.0, 18.0)))

    low = logistic((0.37 - minimum) / 0.16) * np.where(
        minimum < 0.06, 0.9, logistic((2.1 - np.abs(vy)) / 0.82)
    )
    flat_p = (w * low).sum(-1)
    level = 0.64 * flat_p + 0.36 * logistic((0.36 - last[:, 5]) / 0.15) * logistic(
        (2.0 - np.abs(last[:, 8])) / 0.86
    )
    hit = 1.0 - np.prod(1.0 - taps * 0.7, -1)
    free = (
        quality[:, 0] * (0.25 + 0.75 * logistic((last[:, 9] - 1.24) / 0.42)) * logistic((pace - 6.6) / 1.9)
    )
    depart = free * level * (0.3 + 0.7 * cv)
    events = np.column_stack(
        [np.maximum(hit, free), level, free, depart, np.zeros_like(level), np.zeros_like(level)]
    )
    duration = serve.TIMES[None, None] - delay[..., None]
    rise = v[..., 1, None] * duration - 4.905 * duration**2 + position[..., 1, None]
    height = (logistic((0.32 - rise) / 0.14) * w[..., None]).sum(1)
    return (tail, horizontal, events.astype("f"), std, height)


class Extra:
    """Compatible pass forecaster with a second source of wrist motions."""

    def consider(self, frame, y, i, base, ranked=True):
        self.proposals.clear()
        f, b = (frame.f, frame.b[i])
        s = y["s"]
        p = flat(f[4:7])
        ids = np.flatnonzero(y["mates"][i])
        gap = length(s[ids, 3:5] - p)
        js = ids[(gap > 3.3) & (gap < 30.0)]
        if not len(js):
            return None
        body, tips = self.planner.destinations(y, js)
        z = aim.visible(f, b, frame.aim[i])
        cmd = wrist_grid(
            self.shooter,
            z,
            base,
            0.24 * body[:, 5] + 0.76 * tips[:, 5],
            self.planner.exclude,
            self.templates,
            self.explore,
        )
        if not len(cmd):
            return None
        tail, v, h, spread, low = rollout(self.shooter, z, cmd)
        displacement = tail - p
        radius = length(displacement)
        ray = displacement / radius.clip(0.1)[..., None]
        lateral = length(spread[:, None] * ray[..., ::-1])
        width = 0.91 + 0.56 * (serve.TIMES - 0.4)
        sigma = width[None] + (0.1 + 0.19 * (serve.TIMES[None] - 0.4)) * lateral
        drop = s[js, 3:5] + 9.0 * b[0] * y["flight"][i, js, :2]
        request = 0.78 * tips + 0.15 * body + 0.07 * drop[:, None]
        miss = length(request[:, None] - tail[None])
        drift = length(body[:, None] - tail[None])
        reach = np.exp(-0.5 * (np.maximum(0.0, drift - 1.95) / 1.08) ** 2)
        hit = np.exp(-0.5 * (miss / sigma[None]) ** 2) * reach / np.sqrt(sigma[None])
        relative = (
            v[None, :, None] * np.exp(-0.3 * (serve.TIMES[None, None, :, None] - 0.4))
            - s[js, None, None, 5:7]
        )
        catch = length(relative)
        smooth = np.exp(-0.5 * (np.maximum(0.0, catch - 10.0) / 8.5) ** 2)
        belief = (0.45 + 0.55 * y["retain"][i, js]) * (0.46 + 0.54 * y["recipient"][i, js] ** 0.48)
        separation = h[:, 3] ** 0.67 * np.clip((length(v) - 4.0) / 5.0, 0.0, 1.0)
        value = hit * belief[:, None, None] * separation[None, :, None]
        value *= (0.32 + 0.68 * smooth) * (0.18 + 0.82 * low[None])
        value *= np.clip(0.98 - 0.03 * lateral, 0.38, 1.0)[None]
        value *= np.where(radius > 3.6, 1.0, 0.0)[None]
        top = np.argsort(-value.max(-1), axis=1, kind="stable")[:, :28]
        j = np.repeat(np.arange(len(js)), top.shape[1])
        a = top.reshape(-1)
        t = value[j, a].argmax(-1)
        clearance = options.defence(s, y, i, tail[a, t], serve.TIMES[t])
        close = np.minimum(clearance[:, 0] / 1.0, clearance[:, 1] / 0.83)
        exposure = 0.22 + 0.78 * np.minimum(1.0, close / 1.64)
        safe = np.zeros_like(value)
        safe[j, a] = value[j, a] * exposure[:, None]
        k = measures.steps(12, int(f[0])).cumsum() - 1
        endpoints = cmd[:, k].copy()
        self.proposals = {a.tobytes(): c for a, c in zip(endpoints, cmd)}
        return dict(
            js=js,
            actions=endpoints,
            tail=tail,
            velocity=v,
            quality=h,
            spread=spread,
            body=body,
            stick=tips,
            value=safe,
            gap=miss,
        )

    def menu(self, frame, y, i, base, limit=4):
        m = options.evaluate(self, frame, y, i, base, limit=limit)
        if m is not None:
            for o in m.options:
                o.high = self.proposals[o.controls.tobytes()]
                o.steps = measures.steps(12, int(frame.f[0]))
                if not np.array_equal(o.high[o.steps.cumsum() - 1], o.controls):
                    raise ValueError("Wrong high-rate gesture selected")
        return m


def combined(current, alternative):
    if current is None:
        return alternative
    if alternative is None:
        return current
    if not np.array_equal(current.state, alternative.state):
        raise ValueError("Different pre-pass state")
    return options.Menu(
        current.state,
        current.options + alternative.options,
        np.concatenate([current.moves, alternative.moves]),
    )


class Extended:
    """Mixin for possession.Actions. Supply command samples for a selected pass."""

    def begin(self, play):
        super().begin(play)
        self.thread = None

    def release_pass(self, option):
        super().release_pass(option)
        self.thread = option if hasattr(option, "high") else None

    def wrists(self, frame, t, u):
        extra = super().wrists(frame, t, u)
        if self.thread is not None:
            p = self.thread
            step = t - self.sent
            if (
                0 <= step < len(p.steps)
                and self.plan[p.actor, 9] == p.receiver
                and (self.plan[p.actor, 10] == 2)
            ):
                end = int(p.steps[: step + 1].sum())
                if p.actor in extra:
                    raise ValueError("Two simultaneous stick controllers")
                extra[p.actor] = p.high[end - p.steps[step] : end, 5:8]
            else:
                self.thread = None
        return extra
