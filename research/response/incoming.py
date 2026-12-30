"""Read the arriving puck before carrying. Yield to Read on a strike or recent control."""

import numpy as np

from phl_brains.ctu.geometry import estimate

from . import meet
from .around import clamp
from .course import hazards, project
from .flight import load
from .recovery import velocity
from .release import Aligned
from .together import Join, feet


def receiving(o, y):
    (
        hit,
        _fore,
        _back,
        held,
        late,
        _early,
        _x1,
        _z1,
        x,
        z,
        _vx,
        _vz,
        high,
        gap,
        _bx,
        _bz,
        bh,
        rx,
        rz,
        _w,
        _bmax,
        _mid,
        pf,
        pb,
        firm,
        _edge,
        _cross,
        _xc,
        _zc,
        med,
        _duty,
        _onset,
    ) = np.moveaxis(y, -1, 0)
    # A useful reception has real impulse, control at the end of the hand path, and space for another touch.
    X = x + 0.105 * rx
    Z = z + 0.105 * rz
    speed = np.hypot(rx, rz)
    reach = np.hypot(X + 0.50, Z - 0.30)
    room = np.maximum(0.0, reach - 2.21) + np.maximum(0.0, 0.83 - Z) + np.maximum(0.0, abs(X + 0.23) - 1.60)
    drift = np.hypot(X + 0.23, Z - 1.61)
    pocket = np.exp(-0.56 * drift**2 - 0.025 * speed**2)
    value = 1.05 * held + 0.57 * late + 0.82 * firm + 0.2 * med + 0.17 * hit + 0.21 * (pf + pb)
    value += 0.55 * pocket - 0.10 * speed - 0.29 * np.minimum(3.0, drift) - 0.37 * np.minimum(4.0, room)
    value -= 0.42 * np.maximum(0.0, gap - 0.37) + 1.6 * np.maximum(0.0, high - 0.14) + 0.49 * np.maximum(0.0, bh - 0.19)
    # Leaving a nearby challenger on the wrong side of the puck matters more than a glove change.
    if 0.01 < o[82] < 4.75:
        blade = (o[86:88] + 0.18 * (o[84:86] - o[3:5])) * [o[10], 1.0]
        value -= 0.62 * np.exp(-1.55 * ((x - blade[0]) ** 2 + (z - blade[1]) ** 2))
    return value.mean(0) - 0.51 * value.std(0)


class Receive(Join):
    def __init__(self, base, folder):
        super().__init__(base, folder, coupled=True)
        self.reception = load(folder / "meet1.npz")

    def clear(self):
        super().clear()
        self.moves = 0
        self.feet_moves = 0
        self.early_plan = None
        self.recent = 0
        self.incoming = 0
        self.in_stroke = False
        self.proposals = 0

    def applied(self, cmd, previous):
        if previous is not None and not np.array_equal(cmd, self.prev):
            self.early_plan = None
        super().applied(cmd, previous)

    def step(self, obs, roles):
        i = int(np.flatnonzero(roles)[0])
        o = obs[i]
        prior = self.prev
        old = self.previous
        rates = self.rate
        heading = self.heading
        if heading is None:
            heading = o[13:15].copy()
            old = np.r_[0.0, 1.0, o[6:9]]
            aim = estimate(0.5 * o[24:26] * [o[10], 1.0])
            aim[1] *= o[10]
            prior = np.r_[0.0, aim]
        out = super().step(obs, roles)
        u = out[i]
        # Eligibility comes from the current puck/arm motion. There is no possession flag in the observation.
        h = o[10]
        spin = velocity(o, heading)
        dv = o[19:21] - o[3:5]
        rate = np.hypot(*dv)
        closing = np.dot(o[15:17] - o[24:26], o[27:29] - o[19:21]) / max(0.15, o[29])
        # Estimate the phase from the measured approach. In-hand motions should stay with the carrier.
        self.recent = max(0, self.recent - 1)
        self.incoming = max(0, self.incoming - 1)
        at_blade = o[29] < 0.46 or (o[40] and (rate < 2.5 or self.firm >= 3))
        if at_blade and o[18] < 0.24:
            self.recent = 12
            self.incoming = 0
        if self.recent or self.in_stroke or (rate < 2.15 and o[17] < 2.45):
            self.early_plan = None
            return out
        towards = -np.dot(o[15:17] - [-0.23 * h, 1.60], dv) / max(0.40, np.linalg.norm(o[15:17] - [-0.23 * h, 1.60]))
        if o[29] > 0.59 and (o[23] > 1.3 or towards > 1.2 or (closing > 2.5 and towards > -0.2)):
            self.incoming = 4
        if not self.incoming or (closing < -0.75 and towards < 0.45):
            self.early_plan = None
            return out
        gate = (
            not o[9]
            and o[18] < 0.30
            and o[26] < 0.50
            and 0.12 < o[16]
            and o[17] < 4.65
            and 0.30 < o[29] < 2.36
            and 1.1 < rate < 17.3
        )
        gate = gate and (self.firm < 3 or (self.early_plan is not None and self.firm <= 5) or o[29] > 0.8)
        if not gate or (closing < -3.6 and o[29] > 0.81 and self.early_plan is None):
            self.early_plan = None
            return out
        rng = np.random.default_rng(548442)
        keys = feet(o, u, old)

        paths = meet.relation(o, heading, old, keys)
        gap = np.hypot(paths[:, :2, 1] + 0.24, paths[:, :2, 2] - 1.57)
        if gap.min() > 1.90 and o[29] > 1.15:
            self.early_plan = None
            return out
        self.proposals += 1
        n = 52
        pos = meet.plans(o, prior, keys, paths, spin, n, rng)
        pos[2::n] = clamp(prior, np.repeat(u[None, None, 5:8], 9, axis=1))[0]
        if self.early_plan is not None:
            pos[3::n] = clamp(prior, self.early_plan[None, [1, 2, 3, 4, 5, 6, 7, 8, 8]])[0]

        def rep(v):
            return np.broadcast_to(v, (len(pos), len(v)))

        command = np.repeat(keys, n, 0)
        skating = np.repeat(paths, n, 0)
        in_x = meet.features(rep(o), rep(prior), command, pos, spin, skating)
        Y = meet.predict(self.reception, in_x, rep(o), skating)
        score = receiving(o, Y)
        # Retain momentum and reject a line into an obstacle, even for an easy meet.
        speed = np.hypot(skating[:, 1, 6], skating[:, 1, 7])
        score += 0.08 * np.minimum(7.0, speed) + 0.04 * np.clip(skating[:, 1, 7], -4.0, 7.0)
        if len(keys) > 1:
            t, x, z, _s, _c, _r, _f, _w = project(o, heading, old, keys)[:, ::2].transpose(2, 0, 1)
            score -= 1.61 * np.repeat(hazards(o, x, z, t).max(0), n)
            score -= abs(command - u[:5]) @ np.array([0.18, 0.23, 0.10, 0.13, 0.16])
            score -= abs(command - old[:5]) @ np.array([0.074, 0.068, 0.044, 0.054, 0.053])
            score -= 0.07 * np.minimum(3.0, gap[:, 1]).repeat(n)
        score -= 0.23 * np.maximum(0.0, np.minimum(o[2], speed[0]) - speed)
        score -= 0.073 * np.linalg.norm((pos[:, 0] - u[5:]) / [1.7, 7.0, 12.0], axis=1)
        score -= 0.073 * np.linalg.norm((pos[:, 0] - prior - rates) / [1.6, 7.0, 10.0], axis=1)
        score[2::n] += 0.088
        if self.early_plan is not None:
            score[3::n] += 0.113
        best = int(score.argmax())
        belief = np.mean(Y[:, best, [0, 4, 24]], axis=0)
        if best == 2 or (belief[0] < 0.21 and belief[1] < 0.13):
            self.early_plan = None
            return out
        self.early_plan = pos[best].copy()
        self.moves += 1
        self.feet_moves += int(best >= n)
        u[:5] = command[best]
        u[5:8] = pos[best, 0]
        self.rate = u[5:8] - prior
        self.prev = u[5:8].copy()
        self.previous = u[:5].copy()
        self.trace = None
        if hasattr(self.base, "last"):
            self.base.last[i] = u.copy()
        return out


class InPlay(Aligned):
    def step(self, obs, roles):
        self.pupil.in_stroke = self.plan is not None
        return super().step(obs, roles)
