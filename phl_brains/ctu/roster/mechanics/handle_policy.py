from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

import phl_brains.ctu.roster.mechanics.hand_menu as menu
import phl_brains.ctu.roster.mechanics.handle_fit as training
import phl_brains.ctu.roster.mechanics.handle_guard as guard
import phl_brains.ctu.roster.mechanics.handle_net as net
import phl_brains.ctu.roster.mechanics.handle_pulse as pulse
import phl_brains.ctu.roster.mechanics.handle_score as score
import phl_brains.ctu.roster.mechanics.measures as measures
import phl_brains.ctu.roster.mechanics.motions as motions
import phl_brains.ctu.roster.through as through
from phl_brains.ctu.roster.data import blade, body_axes, flat, length, vector


@dataclass
class HandPlan:
    begin: int
    choice: int
    confidence: float
    value: float
    controls: np.ndarray
    metrics: dict

    @property
    def hands(self):
        """Physical end-of-interval wrist targets for the committed prefix."""
        return self.controls[measures.steps(4, self.begin).cumsum() - 1, 5:8]

    def packet(self, tick, keys):
        """Expand one interval. The parent remains responsible for all keys."""
        offset = tick - self.begin
        if not 0 <= offset < 12:
            raise ValueError("Outside the handling plan")
        spans = measures.steps(offset + 1, self.begin)
        end = int(spans.sum())
        packet = self.controls[end - spans[-1] : end].copy()
        packet[:, :5] = keys[:5]
        return packet


def amend(actor, issued, plan):
    """Synchronize the v8 skater's wrist memory before draining its queue."""
    a = actor.body
    current = np.stack([issued, *a.queue])
    if current.shape != (4, 8):
        raise ValueError("Expected a 4-interval command")
    wrist = plan.hands * np.array([a.hand, 1.0, a.hand], "f")
    first = through.amend(a, wrist)
    if not np.array_equal(np.stack([first, *a.queue])[:, :5], current[:, :5]):
        raise ValueError("Unexpected skating override")
    return first


def eligible(z):
    """Domain of the native data. Do nothing when the puck is out of reach."""
    p, b = (z[4:7], z[12:50])
    if abs(b[0]) != 1 or abs(b[1]) != 1 or b[2] > 0.5 or (b[3] > 0.5):
        return False
    if p[1] >= 0.5 or abs(p[0]) >= 21.8 or abs(p[2]) >= 38.0:
        return False
    return bool(
        length(p - blade(b)[0]) < 1.06
        and length(flat(b[11:14])) > 2.5
        and (length(flat(z[7:10] - b[11:14])) < 10.5)
    )


def pressure(z, others, path):
    """Risk of the forecast puck meeting a delayed opponent's stick or body.

    Use only the supplied past pose and velocity. Extrapolation decays.
    No opposing command, impulse measurement or future opponent pose.
    """
    if others is None or not len(others):
        return np.zeros(len(path), "f")
    rivals = np.asarray(others, "f").reshape(-1, 48)
    rivals = rivals[(rivals[:, 0] == -z[12]) & (rivals[:, 3] < 0.5)]
    if not len(rivals):
        return np.zeros(len(path), "f")
    axes = body_axes(z[12:50])
    t = (np.arange(1, path.shape[1] + 1, dtype="f") * 0.04 + 0.1)[None, :, None]

    def reach(pos, velocity, width):
        a = pos[:, None] + 0.32 * (1.0 - np.exp(-t / 0.32)) * velocity[:, None]
        xy = vector(flat(a - z[4:7]), *axes)
        d2 = np.square(path[:, None] - xy).sum(-1)
        return np.exp(-d2 / width**2).max(1)

    tip, v = blade(rivals)
    stick = reach(tip, 0.7 * rivals[:, 11:14] + 0.3 * v, 1.15)
    body = reach(rivals[:, 4:7], rivals[:, 11:14], 1.55)
    risk = np.maximum(stick, 0.75 * body)
    return 0.6 * risk.mean(1) + 0.4 * risk.max(1)


def extend(z, options, previous, tick):
    """A smooth carry-over proposal competes with fresh observations."""
    if previous is None or tick != previous.begin + 4:
        return options
    consumed = int(measures.steps(4, previous.begin).sum())
    prior = previous.controls[consumed:, 5:8]
    if not np.allclose(motions.grip(z), previous.controls[consumed - 1, 5:8], atol=0.055):
        return options
    q = options[0].copy()
    q[: len(prior), 5:8] = prior
    q[len(prior) :, 5:8] = prior[-1]
    return np.concatenate((options, q[None]), axis=0)


class Hands:
    @torch.inference_mode()
    def evaluate(self, z, options):
        """Score issued actions. Neither prototype donor nor order is input."""
        state = np.broadcast_to(z, (len(options), 76))
        s, x = net.encode(state, options)
        results = [m(s, x) for m in self.nets]
        estimate = torch.stack([r[0].sigmoid() for r in results]).numpy()
        path = torch.stack([r[2] for r in results]).mean(0).numpy()
        return (estimate, path)

    @torch.inference_mode()
    def evaluate_prefix(self, z, options, tick):
        if not self.short:
            raise ValueError("This preference requires a next-step estimator")
        d = int(measures.steps(4, tick).sum())
        data = np.broadcast_to(z, (len(options), 76))
        s, x = pulse.encode(data, options[:, : pulse.TICKS], np.full(len(options), d))
        return torch.stack([m(s, x)[0].sigmoid() for m in self.short]).numpy()

    def choose(self, z, proposal, tick, others=None, mode="carry", previous=None, strategy=None, ex=-1):
        """Select a legal wrist continuation. ex indexes game.training()[0] or -1."""
        if mode in ("shoot", "pass", "shot", "release", "defend"):
            return None
        if mode == "hold":
            mode = "protect"
        if mode not in training.MODES:
            raise ValueError("Unknown handling preference")
        if (
            np.shape(z) != (76,)
            or np.shape(proposal) != (4, 8)
            or (not isinstance(tick, (int, np.integer)))
        ):
            raise ValueError("Need the current 76 fields, four proposals and a 30 Hz tick")
        clean = np.zeros(76, "f")
        clean[4:10], clean[12:50], clean[60:62] = (z[4:10], z[12:50], z[60:62])
        u = np.asarray(proposal, "f")
        if not np.isfinite(clean).all() or not np.isfinite(u).all():
            raise ValueError("Nonfinite observation or controls")
        if not eligible(clean):
            return None
        if not isinstance(ex, (int, np.integer)) or not -1 <= ex < 48:
            raise ValueError("Use the training game index or -1 to exclude no additional donor")
        options, _ = menu.candidates(clean, u, self.lib, tick, n=self.count, ex=int(ex))
        options = extend(clean, options, previous, tick)
        past = len(options) > self.count * 4 + 2
        name = self.strategy if strategy is None else strategy
        if name != "direct":
            preference = guard.PROFILES[name]
            options = guard.joined(options, tick, preference)
        estimates, path = self.evaluate(clean, options)
        p = estimates.mean(0)
        risk = pressure(clean, others, path[..., 11:13] * 3.0)
        if name != "direct":
            prefix = None
            if preference.instant:
                prefix = self.evaluate_prefix(clean, options[: (len(options) + 1) // 2], tick)
            j, value, more = guard.choose(
                clean, options, tick, estimates, path, risk, past, preference, mode, self.margin, prefix
            )
            if not j:
                return None
            stats = dict(zip(score.MARKS, p[j].tolist(), strict=True))
            stats.update(pressure=float(risk[j]), baseline=float(p[0, score.AT["retained"]]), **more)
            return HandPlan(int(tick), j, stats["retained"], value, options[j].copy(), stats)
        net_value = score.values(estimates, mode)
        gain = net_value - net_value[:, :1]
        wheel = np.column_stack((np.full(len(options), clean[47]), options[:, :, 5]))
        clicks = np.abs(np.diff(wheel)).sum(1)
        total = gain.mean(0) - 0.45 * gain.std(0) - (0.85 if mode == "protect" else 0.52) * risk
        total -= 0.042 * np.maximum(0.0, clicks - 3.0)
        retained = p[:, score.AT["retained"]]
        total -= 1.55 * np.maximum(0.0, retained[0] - retained - 0.04)
        if len(options) > 2 + self.count * 4:
            total[-1] += 0.15
        j = int(total.argmax())
        value = float(total[j] - total[0])
        if j == 0 or value < self.margin:
            return None
        stats = dict(zip(score.MARKS, p[j].tolist(), strict=True))
        stats.update(pressure=float(risk[j]), baseline=float(retained[0]))
        return HandPlan(int(tick), j, float(retained[j]), value, options[j].copy(), stats)
