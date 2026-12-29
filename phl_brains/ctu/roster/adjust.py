from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch

from phl_brains.ctu.roster.contact import index, physical, variants
from phl_brains.ctu.roster.controller import Controller, commands
from phl_brains.ctu.roster.pressure import state as pressure_state
from phl_brains.ctu.roster.response import inputs
from phl_brains.ctu.roster.starts import estimate

HOPS = np.array([2, 4, 6, 8, 10, 12], dtype="<i8")

HZ = 30

STRIDE = 2


@dataclass(frozen=True)
class Profile:
    cost: float = 0.026
    same: float = 0.008
    risk: float = 0.22
    face: float = 0.0
    reverse: float = 0.0
    wheel: float = 0.043
    spread: float = 0.3
    amplitude: float = 1.0
    max_yaw: float = 12.0
    hands: bool = True
    shooting: bool = True
    allow_wheel: bool = False
    receive_memory: float | None = None


def threat(history, others, reader):
    if reader is None:
        return None
    visible = others[others[:, 30] > 0.5]
    rivals = (visible[:, 23] < 0.5) & (visible[:, 24] < 0.5) & (visible[:, 3:5].norm(dim=1) < 2.65)
    if not bool(rivals.any()):
        return None
    values = pressure_state(history, others)
    paths, chance = reader(values[rivals])
    return (paths[:, :3, 2:], chance[:, :3].sigmoid())


def protect(y, x, rivals):
    t = y.new_tensor(HOPS[1::2] / HZ)
    body = x[:2][None, :] * 8.0 * t[:, None]
    puck = y[..., 1::2, 3:5] + body
    tip = y[..., 1::2, :2] + body
    rival, prob = rivals
    d = (puck[..., None, :, :] - rival).norm(dim=-1)
    near = (tip[..., None, :, :] - rival).norm(dim=-1)
    certainty = prob.sqrt() * 0.86 + 0.14
    risk = (
        0.8 * torch.exp(-0.5 * (d / 0.88).square()) + 0.2 * torch.exp(-0.5 * (near / 0.82).square())
    ) * certainty
    return 0.7 * risk.amax((-1, -2)) + 0.3 * risk.amax(-2).mean(-1)


def grade(y, x, shot, eta, rivals, cfg):
    """Only forecasted outcomes enter this computation.

    A face counts through a supported movement. Neither shaking a stick
    nor alternating its roll can earn additional credit by itself.
    """
    value = lambda name: y[..., index(name)]
    touch = value("touch")
    sustain = value("support")
    gap = value("gap").clamp_min(0.035)
    quiet = torch.exp(-gap / 0.6)
    outside = value("outside")
    sides = outside + value("inside")
    back = value("back")
    contact = back + value("fore")
    close = 0.41 * sustain + 0.17 * touch + 0.12 * contact + 0.1 * sides + 0.2 * quiet
    stable = 0.54 * sides + 0.46 * contact
    slow = 0.6 * outside + 0.4 * back
    useful = close + cfg.face * stable + cfg.reverse * slow
    interest = y.new_tensor([0.34, 0.73, 1.0, 1.0, 0.88, 0.7])
    hands = (useful * interest).sum(-1) / interest.sum()
    if shot:
        t = y.new_tensor(HOPS)
        release = torch.exp(-0.5 * ((t - eta - 1.0) / 4.7).square())
        weights = 0.34 + 0.66 * release
        score = (
            0.4 * value("strike")
            + 0.27 * value("accuracy")
            + 0.22 * value("opportunity")
            + 0.11 * value("drive")
        )
        best = (score * weights).amax(-1)
        angle = 0.68 * best + 0.32 * (score * weights).mean(-1)
        controls = 0.075 + 0.24 * min(1.0, max(0.0, (eta - 6.0) / 10.0))
        return angle + controls * hands
    if rivals is not None and cfg.risk:
        risk = protect(y, x, rivals)
        hands = hands - cfg.risk * risk * float(sustain[0, :3].mean().clamp(0.08, 1.0))
    return hands


def penalty(options, cfg, previous):
    pitch, yaw, wheel = options.T
    dist = np.hypot(pitch / 5.0, yaw / 7.0)
    cost = cfg.cost * (0.66 * dist + 0.34 * dist**2) + cfg.wheel * np.abs(wheel)
    if previous is not None:
        opposed = np.maximum(0.0, -pitch * previous[0] / 25.0 - yaw * previous[1] / 49.0)
        cost += cfg.same * opposed
    cost[1:] += 0.0015
    return torch.from_numpy(cost)


class DecisionContext:
    """Let both motor heads consume the same transformer evaluation.

    The frozen timing selector invokes encode on the current, unexpanded
    history before the motor head sees it. Each skater owns its own view.
    The model remains immutable and no hooks are installed on shared modules.
    """

    def encode(self, h, ref):
        self.current = (h, ref)
        return self.model.encode(h, ref)

    def __call__(self, *args, **kwargs):
        return self.model(*args, **kwargs)


class Adjust(Controller):
    """An optional physical readout attached to a frozen gesture predictor."""

    def reset(self, history=()):
        super().reset(history)
        if self.finishing:
            p = self.finishing
            self.timing.cfg = replace(
                self.timing.cfg, calibration=p.bias, threshold=p.threshold, minimum=p.gate
            )
        if self.styles is not None:
            self.context.current = None
            self.styles.reset()
        self.previous_change = None
        self.angles = None
        self.receiving = 0.0
        self.insight = None

    @torch.inference_mode()
    def decide(self):
        if self.queue:
            return super().decide()
        if self.context:
            self.context.current = None
        source = super().decide()
        d = self.decisions[-1]
        shot = d["request"] == "shoot"
        if not shot and getattr(self.receiver, "evidence", None) is not None:
            d["recovery"] = [round(q, 4) for q in self.receiver.evidence]
        cfg = self.profile
        x = self.hist[-1]
        if cfg.receive_memory is not None:
            self.receiving = max(d.get("receive", 0.0), self.receiving * cfg.receive_memory)
            if shot:
                self.receiving = 0.0
            if self.receiving > 0.4:
                self.previous_change = None
                self.insight = None
                if self.styles is not None:
                    self.styles.reset()
                    self.context.current = None
                self.angles = np.array([40.0 + 35.0 * self.last[3, 12], 55.0 * self.last[3, 13]], "f")
                d["receptionPriority"] = round(self.receiving, 4)
                return source
        if self.styles is not None:
            if self.context.current is None:
                raise RuntimeError("Need current transformer state")
            self.last = self.styles.apply(self, *self.context.current)
            self.context.current = None
            updated = commands(self.last, self.hand)
            source = updated[0]
            self.queue.clear()
            self.queue.extend(updated[1:4])
        direct = self.last
        self.insight = None
        if self.angles is None:
            self.angles = estimate(x[12:14])
        eligible = x[24] ** 2 + x[25] ** 2 < 2.475**2 and x[29] < 1.6
        if not eligible or (shot and (not cfg.shooting)) or (not shot and (not cfg.hands)):
            self.previous_change = None
            self.angles = np.array([40.0 + 35.0 * direct[3, 12], 55.0 * direct[3, 13]], "f")
            return source
        trials = variants(direct, self.options)
        state = torch.from_numpy(x)
        args = inputs(
            state[None],
            torch.tensor(self.angles, dtype=torch.float32)[None],
            torch.from_numpy(trials)[None],
        )
        rivals = None
        if cfg.risk and (not shot) and self.nav:
            hist = torch.from_numpy(np.stack(list(self.hist)[::STRIDE]))
            rivals = threat(hist, torch.from_numpy(self.other), self.nav.reader)
        predictions = torch.stack([net(*args)[0] for net in self.forecasts])
        scores = torch.stack([grade(y, state, shot, d["eta"], rivals, cfg) for y in predictions])
        gain = scores - scores[:, :1]
        score = (
            gain.mean(0)
            - cfg.spread * gain.std(0, unbiased=False)
            - penalty(self.options, cfg, self.previous_change)
        )
        best = int(score.argmax())
        self.insight = dict(
            selected=best,
            proposal=trials.copy(),
            risk=rivals is not None,
            score=score.numpy(),
            prediction=predictions.mean(0).numpy(),
        )
        self.previous_change = self.options[best].copy()
        d.update(correction=self.previous_change.tolist(), margin=round(float(score[best]), 5))
        if best:
            chosen = trials[best]
            if cfg.amplitude < 1.0:
                chosen[:, 6:] = trials[0, :, 6:] * (1.0 - cfg.amplitude) + cfg.amplitude * chosen[:, 6:]
            self.last = direct.copy()
            self.last[:, 8] = chosen[:, 5] * 0.25
            self.last[:, 12] = (chosen[:, 6] - 40.0) / 35.0
            self.last[:, 13] = chosen[:, 7] / 55.0
            result = physical(chosen[:4], self.hand)
            self.queue.clear()
            self.queue.extend(result[1:])
            source = result[0]
        self.angles = trials[best, 3, 6:].copy()
        return source
