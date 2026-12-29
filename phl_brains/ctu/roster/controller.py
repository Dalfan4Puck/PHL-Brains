from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

import phl_brains.ctu.roster.reception as reception
from phl_brains.ctu.roster.actions import discretize
from phl_brains.ctu.roster.choice import Choice
from phl_brains.ctu.roster.choice import Decision as from_choice_Decision
from phl_brains.ctu.roster.grip import Blend
from phl_brains.ctu.roster.grip import Weight as from_grip_Weight
from phl_brains.ctu.roster.model import predictions
from phl_brains.ctu.roster.modes import choose, select
from phl_brains.ctu.roster.navigate import Profile as from_navigate_Profile
from phl_brains.ctu.roster.navigate import responses
from phl_brains.ctu.roster.observations import situation
from phl_brains.ctu.roster.release import order
from phl_brains.ctu.roster.targets import embedding
from phl_brains.ctu.roster.tempo import Tempo as from_tempo_Tempo
from phl_brains.ctu.roster.tempo import Timing, gesture

D = 14

FUTURE = (1, 3, 6, 9, 12, 18, 24, 36)

LAGS = 30

LENGTH = 12

OPTIONS = ("natural", "retain", "exit", "stride", "sweep", "back", "fore", "release", "shoot")

PRESETS = {
    "steady": from_grip_Weight(scale=0.86, strength=0.06, memory=0.5, continuation=0.18),
    "glide": from_grip_Weight(scale=0.86, strength=0.32, memory=0.6, continuation=0.16),
    "swing": from_grip_Weight(scale=0.93, strength=0.64, memory=0.54, continuation=0.12),
    "broad": from_grip_Weight(scale=0.9, strength=1.03, memory=0.38, continuation=0.0),
    "return": from_grip_Weight(scale=0.65, strength=0.72, memory=0.24, continuation=0.22),
    "gentle": from_grip_Weight(scale=0.58, strength=0.42, memory=0.48, continuation=0.08),
    "history": from_grip_Weight(scale=0.0, strength=0.0, memory=0.0, continuation=0.28),
}

ROUTES = {
    "space": from_navigate_Profile(
        safety=2.2,
        space=0.89,
        post=0.83,
        bind=0.48,
        body=0.0,
        maintain=0.44,
        avoid=0.083,
        smooth=0.1,
        track=False,
        protect=0.0,
        hands=0.0,
    ),
    "route": from_navigate_Profile(
        safety=2.2,
        space=0.89,
        post=0.83,
        bind=0.48,
        body=0.45,
        maintain=0.44,
        avoid=0.083,
        smooth=0.1,
        track=False,
        protect=0.0,
        hands=0.0,
    ),
    "sight": from_navigate_Profile(
        safety=2.2,
        space=0.89,
        post=0.83,
        bind=0.48,
        body=0.78,
        maintain=0.44,
        avoid=0.083,
        smooth=0.1,
        track=True,
        protect=0.0,
        hands=0.0,
    ),
    "protect": from_navigate_Profile(
        safety=2.2,
        space=0.89,
        post=0.83,
        bind=0.48,
        body=0.78,
        maintain=0.44,
        avoid=0.083,
        smooth=0.1,
        track=True,
        protect=1.55,
        hands=32.0,
    ),
    "retain": from_navigate_Profile(
        safety=2.2,
        space=0.89,
        post=0.83,
        bind=0.48,
        body=0.78,
        maintain=0.44,
        avoid=0.083,
        smooth=0.1,
        track=True,
        protect=1.55,
        hands=76.0,
    ),
    "testwide": from_navigate_Profile(
        safety=2.2,
        space=0.89,
        post=0.83,
        bind=0.48,
        body=0.78,
        maintain=0.44,
        avoid=0.083,
        smooth=0.1,
        track=True,
        protect=1.55,
        hands=150.0,
    ),
    "guard": from_navigate_Profile(
        safety=2.2,
        space=0.89,
        post=0.83,
        bind=0.48,
        body=0.78,
        maintain=0.44,
        avoid=0.083,
        smooth=0.1,
        track=True,
        protect=1.55,
        hands=0.0,
    ),
    "aware": from_navigate_Profile(
        safety=2.8,
        space=0.91,
        post=0.83,
        bind=0.62,
        body=0.64,
        maintain=0.44,
        avoid=0.083,
        smooth=0.1,
        track=True,
        protect=0.98,
        hands=0.0,
    ),
    "early": from_navigate_Profile(
        safety=3.8,
        space=1.1,
        post=1.0,
        bind=0.34,
        body=0.7,
        maintain=0.44,
        avoid=0.04,
        smooth=0.1,
        track=False,
        protect=0.0,
        hands=0.0,
    ),
    "tight": from_navigate_Profile(
        safety=3.4,
        space=0.82,
        post=0.89,
        bind=0.75,
        body=0.45,
        maintain=0.7,
        avoid=0.083,
        smooth=0.1,
        track=False,
        protect=0.0,
        hands=0.0,
    ),
    "cushion": from_navigate_Profile(
        safety=6.0,
        space=1.19,
        post=1.08,
        bind=0.3,
        body=0.45,
        maintain=0.3,
        avoid=0.02,
        smooth=0.1,
        track=False,
        protect=0.0,
        hands=0.0,
    ),
}

STRIDE = 2

TEMPOS = {
    "read": from_tempo_Tempo(
        threshold=0.025,
        timing=1.0,
        offset=0,
        wide=0.0,
        body=False,
        carry="exit",
        release=18,
        calibration=None,
        minimum=0.0,
    ),
    "quiet": from_tempo_Tempo(
        threshold=1.1,
        timing=1.0,
        offset=0,
        wide=0.0,
        body=False,
        carry="exit",
        release=18,
        calibration=None,
        minimum=0.0,
    ),
    "clock": from_tempo_Tempo(
        threshold=0.025,
        timing=1.0,
        offset=0,
        wide=0.0,
        body=False,
        carry="exit",
        release=18,
        calibration=5.0,
        minimum=0.0,
    ),
    "paired": from_tempo_Tempo(
        threshold=0.025,
        timing=1.0,
        offset=0,
        wide=0.0,
        body=False,
        carry="exit",
        release=18,
        calibration=0.011,
        minimum=0.0,
    ),
    "finish": from_tempo_Tempo(
        threshold=0.018,
        timing=1.0,
        offset=0,
        wide=0.0,
        body=False,
        carry="exit",
        release=18,
        calibration=0.005,
        minimum=0.0,
    ),
    "judge": from_tempo_Tempo(
        threshold=0.012,
        timing=1.0,
        offset=0,
        wide=0.0,
        body=False,
        carry="exit",
        release=18,
        calibration=0.011,
        minimum=0.14,
    ),
    "strict": from_tempo_Tempo(
        threshold=0.02,
        timing=1.0,
        offset=0,
        wide=0.0,
        body=False,
        carry="exit",
        release=18,
        calibration=0.011,
        minimum=0.21,
    ),
    "judgeonly": from_tempo_Tempo(
        threshold=0.018,
        timing=1.0,
        offset=0,
        wide=0.0,
        body=False,
        carry="exit",
        release=18,
        calibration=0.0,
        minimum=0.0,
    ),
    "range": from_tempo_Tempo(
        threshold=0.012,
        timing=0.0,
        offset=0,
        wide=0.0,
        body=False,
        carry="exit",
        release=18,
        calibration=None,
        minimum=0.0,
    ),
    "window": from_tempo_Tempo(
        threshold=0.007,
        timing=0.48,
        offset=0,
        wide=0.52,
        body=False,
        carry="exit",
        release=18,
        calibration=None,
        minimum=0.0,
    ),
    "cadence": from_tempo_Tempo(
        threshold=0.025,
        timing=0.7,
        offset=0,
        wide=0.72,
        body=False,
        carry="exit",
        release=18,
        calibration=None,
        minimum=0.0,
    ),
    "pulse": from_tempo_Tempo(
        threshold=0.012,
        timing=0.6,
        offset=0,
        wide=0.9,
        body=True,
        carry="exit",
        release=18,
        calibration=None,
        minimum=0.0,
    ),
    "deke": from_tempo_Tempo(
        threshold=0.025,
        timing=0.7,
        offset=0,
        wide=1.47,
        body=False,
        carry="exit",
        release=18,
        calibration=None,
        minimum=0.0,
    ),
    "plain": from_tempo_Tempo(
        threshold=0.025,
        timing=0.7,
        offset=0,
        wide=0.0,
        body=False,
        carry="exit",
        release=18,
        calibration=None,
        minimum=0.0,
    ),
    "hands": from_tempo_Tempo(
        threshold=1.1,
        timing=0.0,
        offset=0,
        wide=1.08,
        body=False,
        carry="exit",
        release=18,
        calibration=None,
        minimum=0.0,
    ),
}

TIMINGS = (8, 11, 14, 17, 20, 23)

VARIANTS = {
    "auto": from_choice_Decision(
        release=18, threshold=0.025, risk=0.12, carry="natural", exit="exit", shift=3, keys=True
    ),
    "careful": from_choice_Decision(
        release=12, threshold=0.1, risk=0.045, carry="natural", exit="exit", shift=3, keys=True
    ),
    "eager": from_choice_Decision(
        release=12, threshold=0.0075, risk=0.16, carry="natural", exit="exit", shift=3, keys=True
    ),
    "fast": from_choice_Decision(
        release=9, threshold=0.025, risk=0.12, carry="natural", exit="exit", shift=3, keys=True
    ),
    "smooth": from_choice_Decision(
        release=18, threshold=0.012, risk=0.08, carry="exit", exit="exit", shift=3, keys=True
    ),
    "preserve": from_choice_Decision(
        release=18, threshold=0.025, risk=0.12, carry="retain", exit="exit", shift=3, keys=True
    ),
    "control": from_choice_Decision(
        release=18, threshold=1.1, risk=0.06, carry="retain", exit="exit", shift=3, keys=True
    ),
}


@dataclass
class Settings:
    strategy: str = "medoid"
    horizon: int = 4
    lead: int = 0
    draws: int = 8
    steps: int = 8
    persistence: float = 0.35
    temp: float = 1.0
    route: str = ""
    style: str = ""
    receiving: str = ""


def commands(u, hand):
    """Convert a canonical joint trajectory to the physical handedness."""
    if hand not in (-1, 1):
        raise ValueError("Expected a side")
    a = np.asarray(u)
    return np.stack(
        [
            hand * a[..., 0],
            a[..., 1],
            a[..., 2],
            a[..., 3],
            a[..., 4],
            hand * 4.0 * a[..., 8],
            40.0 + 35.0 * a[..., 12],
            hand * 55.0 * a[..., 13],
        ],
        -1,
    ).astype("f")


class Controller:
    def reset(self, history=()):
        self.prev = None
        self.hist.clear()
        self.hist.extend(history)
        self.queue = deque()
        self.last = None
        self.elapsed = 0
        self.last_chance = None
        self.decisions = []
        self.route = None
        self.blend = Blend(PRESETS[self.cfg.style]) if self.cfg.style else None
        self.timing = Timing(TEMPOS[self.cfg.strategy]) if self.cfg.strategy in TEMPOS else None
        self.chooser = Choice(VARIANTS[self.cfg.strategy]) if self.cfg.strategy in VARIANTS else None

    def observe(self, f, b, delayed):
        x, o, _, _ = situation(f[None], b[None], delayed[None])
        self.add(x[0], o[0], int(b[1]))

    def observe_many(self, f, b, delayed):
        if not len(f) or len(f) != len(b) or len(f) != len(delayed):
            raise ValueError("Invalid history")
        x, o, _, _ = situation(np.asarray(f), np.asarray(b), np.asarray(delayed))
        self.hist.extend(x)
        self.other = o[-1].copy()
        self.hand = int(b[-1, 1])

    def add(self, x, o, hand):
        self.hist.append(x)
        self.other = o
        self.hand = hand

    @torch.inference_mode()
    def decide(self):
        s = self.cfg
        if self.queue:
            return self.queue.popleft()
        if len(self.hist) < LAGS + 1:
            raise ValueError("Need a full second of past play")
        x = torch.from_numpy(np.stack(list(self.hist)[::STRIDE]))[None].float()
        o = torch.from_numpy(self.other)[None].float()
        alternative = None
        if s.strategy == "center" or s.strategy.startswith(("ahead", "skate")):
            _, z, state = self.net.condition(x, o)
            plan = discretize(self.net.scale.decode(z, x))
            if s.strategy.startswith("ahead"):
                j = FUTURE.index(int(s.strategy[5:]))
                output = self.net.sensor.decode(x, *state)
                turn, drive, key = predictions(output, x)[:3]
                plan[:, :, 0] = turn[:, j].argmax(-1, keepdim=True) - 1
                plan[:, :, 1] = drive[:, j].argmax(-1, keepdim=True) - 1
                plan[:, :, 2:5] = (key[:, j : j + 1] > 0.0).float()
            elif s.strategy.startswith("skate"):
                shift = int(s.strategy[5:])
                idx = (torch.arange(LENGTH) + shift).clamp(0, LENGTH - 1)
                plan[:, :, :5] = plan[:, idx, :5]
        elif s.strategy in ("sample", "medoid"):
            n = 1 if s.strategy == "sample" else s.draws
            noise = torch.randn(1, n, LENGTH, D, generator=self.g) * s.temp
            _, plans, _ = self.net.plans(x, o, noise, s.steps)
            if n > 1:
                chosen = select(plans, self.net.scale.scale, self.prev, s.persistence)
                plan = choose(plans, chosen)
            else:
                plan = plans[:, 0]
        elif self.goals is not None:
            h, ref = embedding(self.net, x, o)
            token = re.fullmatch("([a-z]+)([0-9]*)", s.strategy)
            if token is None:
                raise ValueError("Unknown outcome request")
            name, number = token.groups()
            use_keys = name.endswith("keys")
            if use_keys:
                name = name[:-4]
            ticks = int(number) if number else 0
            eta = 0
            shift = 0
            mix = 0.0
            details = {}
            if self.timing:
                odds = self.goals.outcomes(self.goals.encode(h, ref)).sigmoid()
                p, clock = self.signals.estimate(h, ref)
                delay = float(clock[0] @ self.signals.centers)

                def assess(expected, weight):
                    dist = self.release.predict(self.goals, h, ref, p, clock)
                    grades = order(dist[0])
                    j = int((grades - weight * (self.release.tick - expected).abs()).argmax())
                    details["grades"] = np.round(grades.numpy().astype("d"), 4).tolist()
                    return (TIMINGS[j], float(grades[j]))

                req = self.timing.decide(self.elapsed, odds[0], p[0], delay, assess)
                name, eta, shift, use_keys = (req.label, req.after, req.shift, req.keys)
                mix = self.timing.weight
                details.update(
                    chance=round(float(p[0, 0]), 5), expected=round(delay, 2), sweep=round(mix, 4)
                )
            elif self.chooser:
                odds = self.goals.outcomes(self.goals.encode(h, ref)).sigmoid()
                req = self.chooser.choose(self.elapsed, odds[0])
                name, eta, shift, use_keys = (req.label, req.after, req.shift, req.keys)
            elif name in ("release", "shoot"):
                eta = max(0, (ticks or 12) - self.elapsed)
                if eta == 0:
                    name = "natural"
            else:
                shift = ticks
            if name not in OPTIONS:
                raise ValueError("Unknown intent " + name)
            opt = torch.tensor([OPTIONS.index(name)])
            plan, chance = gesture(self.goals, h, ref, opt, torch.tensor([eta]), use_keys, mix)
            if self.blend:
                if name in ("retain", "exit"):
                    plan, weights = self.blend.apply(self.grip, h, ref, plan, p[0], s.horizon)
                    details["hands"] = weights
                else:
                    self.blend.skip()
            if s.receiving and name in ("exit", "retain"):
                plan, alpha = reception.apply(self.receiver, h, ref, plan, reception.PROFILES[s.receiving])
                details["receive"] = round(alpha, 4)
            if s.route and ROUTES[s.route].hands and (name in ("exit", "retain")):
                alternative = responses(self.goals, h, ref)
            self.last_chance = chance[0].numpy()
            self.decisions.append(
                dict(
                    tick=self.elapsed,
                    request=name,
                    eta=eta,
                    odds=np.round(self.last_chance.astype("d"), 6).tolist(),
                    **details,
                )
            )
            if shift:
                idx = (torch.arange(LENGTH) + shift).clamp(0, LENGTH - 1)
                plan[:, :, :5] = plan[:, idx, :5]
        else:
            raise ValueError("Unknown policy")
        if s.route:
            control = 0.0 if self.last_chance is None else float(self.last_chance[1])
            plan, self.route, info = self.nav.plan(
                x[0], o[0], plan, ROUTES[s.route], self.route, control, alternative
            )
            if self.decisions and self.decisions[-1]["tick"] == self.elapsed:
                self.decisions[-1]["path"] = info
            else:
                self.decisions.append(dict(tick=self.elapsed, request=s.strategy, path=info))
        self.elapsed += s.horizon
        self.prev = plan[:, s.horizon : s.horizon + 4]
        if self.prev.shape[1] == 0:
            self.prev = None
        self.last = plan[0].numpy()
        full = commands(self.last, self.hand)
        self.queue.extend(full[s.lead : s.lead + s.horizon])
        return self.queue.popleft()
