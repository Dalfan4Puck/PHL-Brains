from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import phl_brains.ctu.roster.mechanics.hand_menu as menu
import phl_brains.ctu.roster.mechanics.handle_future as future
import phl_brains.ctu.roster.mechanics.handle_pulse as pulse
import phl_brains.ctu.roster.mechanics.handle_score as score
import phl_brains.ctu.roster.mechanics.measures as measures
import phl_brains.ctu.roster.mechanics.motions as motions


@dataclass(frozen=True)
class Preference:
    restraint: float
    continuation: float
    safety: float
    quiet: float
    confidence: float
    motion: float
    delay: int
    strength: float = 1.0
    instant: float = 0.0


PROFILES = {
    "paired": Preference(
        restraint=0.54,
        continuation=0.35,
        safety=1.0,
        quiet=0.8,
        confidence=0.59,
        motion=0.74,
        delay=7,
        strength=1.0,
        instant=0.0,
    ),
    "smooth": Preference(
        restraint=0.77,
        continuation=0.41,
        safety=1.42,
        quiet=1.12,
        confidence=0.7,
        motion=0.57,
        delay=10,
        strength=1.0,
        instant=0.0,
    ),
    "finish": Preference(
        restraint=0.34,
        continuation=0.78,
        safety=1.0,
        quiet=0.52,
        confidence=0.68,
        motion=0.67,
        delay=8,
        strength=1.0,
        instant=0.0,
    ),
    "gentle": Preference(
        restraint=0.28,
        continuation=0.28,
        safety=1.4,
        quiet=0.98,
        confidence=0.68,
        motion=0.68,
        delay=9,
        strength=0.31,
        instant=0.0,
    ),
    "anchor": Preference(
        restraint=0.49,
        continuation=0.22,
        safety=1.22,
        quiet=0.85,
        confidence=0.63,
        motion=0.72,
        delay=9,
        strength=0.57,
        instant=0.0,
    ),
    "vetted": Preference(
        restraint=0.35,
        continuation=0.55,
        safety=1.0,
        quiet=0.79,
        confidence=0.66,
        motion=0.8,
        delay=8,
        strength=1.0,
        instant=1.15,
    ),
    "settle": Preference(
        restraint=0.25,
        continuation=0.24,
        safety=1.2,
        quiet=0.88,
        confidence=0.64,
        motion=0.8,
        delay=9,
        strength=0.31,
        instant=1.1,
    ),
    "recover": Preference(
        restraint=0.41,
        continuation=0.4,
        safety=1.0,
        quiet=0.8,
        confidence=0.6,
        motion=0.7,
        delay=8,
        strength=1.0,
        instant=2.1,
    ),
}


def clip(path, start):
    """Clip roll and mouse speed, including transitions between segments."""
    y = np.asarray(path, "f").clip(*motions.LIMITS)
    y[..., 0] = np.rint(y[..., 0])
    prev = start
    for j in range(y.shape[1]):
        y[:, j] = np.clip(y[:, j], prev - menu.RATE, prev + menu.RATE)
        prev = y[:, j]
    return y


def joined(u, tick, preference):
    """Alternative paired tails. All use the identical movement keys."""
    c = int(measures.steps(4, tick).sum())
    committed = u[:1, :, 5:]
    tail = u[1:, :, 5:]
    t = np.arange(1, len(u[0]) - c + 1, dtype="f")
    weight = motions.smooth(t / preference.delay)[None, :, None]
    alt = u[1:].copy()
    alt[:, :c, 5:] = committed[:, :c]
    merged = committed[:, c:] + weight * (tail[:, c:] - committed[:, c:])
    alt[:, c:, 5:] = clip(merged, committed[:, c - 1])
    if preference.strength < 1.0:
        u = u.copy()
        adjusted = alt[:, :, 5:] + preference.strength * (tail - alt[:, :, 5:])
        u[1:, :, 5:] = clip(adjusted, adjusted[:, 0])
    return np.concatenate((u, alt), axis=0)


def smooth_cost(u, tick):
    """Penalize jerk and gratuitous deviation in the committed prefix."""
    c = int(measures.steps(4, tick).sum())
    delta = u[:, :c, 5:] - u[:1, :c, 5:]
    scale = np.array([2.8, 9.5, 16.0], "f")
    action_cost = np.sqrt(((delta / scale) ** 2).sum(-1).mean(-1))
    d = np.diff(u[:, :, 5:], axis=1)
    excess = np.maximum(0.0, np.abs(d[..., 0]).sum(-1) - 3.0)
    jerk = np.abs(np.diff(d[..., 1:], axis=1)).sum(-1)
    cost = 0.23 * action_cost + 0.034 * excess + 0.12 * jerk.clip(0.0, 4.0).mean(-1)
    return cost - cost[0]


def choose(z, options, tick, pred, path, pressure, past, pref, mode, margin, prefix=None):
    """Return a physical prefix only where replacing it is worth the risk."""
    p = pred.mean(0)

    def at(k):
        return p[:, score.AT[k]]

    retained = at("retained")
    near = 0.48 * at("first") + 0.34 * at("middle") + 0.18 * at("close")
    window = path[:, :5]
    slip = np.linalg.norm(window[..., 6:8], axis=-1) * 8.0
    gap = np.linalg.norm(window[..., 2:4], axis=-1) * 0.7
    escape = np.maximum(0.0, slip - 4.1) * 0.115 + np.maximum(0.0, gap - 0.51) * 0.95
    danger = 0.4 * escape.mean(-1) + 0.6 * escape.max(-1)
    secure = score.values(pred, mode="protect")
    full = score.values(pred)
    extra = pref.motion * (0.38 if mode == "protect" else 1.5 if mode == "sweep" else 1.0)
    forecast = secure + (full - secure) * extra
    consistency = (forecast - forecast[:, :1]).std(0)
    support = 0.8 * at("safe") + 0.86 * near + 0.68 * retained - 1.65 * danger
    quality = forecast.mean(0) + pref.safety * support - 0.4 * consistency
    quality -= (0.95 if mode == "protect" else 0.52) * pressure
    quality -= pref.quiet * smooth_cost(options, tick)
    n = (len(options) + 1) // 2
    alternatives = np.r_[0, np.arange(n, len(options))]
    baseline = alternatives[int(quality[alternatives].argmax())]
    keep = np.maximum(quality[n:], quality[0])
    reference = pref.restraint * quality[baseline] + (1.0 - pref.restraint) * keep
    gain = quality[1:n] - reference
    if past:
        gain[-1] += pref.continuation
    chance = np.minimum(retained[1:n], near[1:n])
    gain -= pref.safety * np.maximum(0.0, near[0] - near[1:n] - 0.03)
    gain -= 1.2 * np.maximum(0.0, retained[baseline] - retained[1:n] - 0.12)
    gain -= np.maximum(0.0, pref.confidence - chance) * 3.5
    if pref.instant:
        if prefix is None or prefix.shape[1] != n:
            raise ValueError("Need a counterfactual next-step estimate for every distinct prefix")
        now = pulse.utility(prefix, motion=0.55 if mode == "protect" else 1.0)
        delta = now[:, 1:] - now[:, :1]
        gain += pref.instant * (delta.mean(0) - 0.38 * delta.std(0))
        at_risk = prefix[..., pulse.AT["risk"]].mean(0)
        response = prefix[..., pulse.KEEP + future.AT["carry"]].mean(0)
        need = pref.strength
        bad = (response[1:] < response[0] - 0.11 * need) | (at_risk[1:] > at_risk[0] + 0.22 * need)
        gain[bad] = -np.inf
    j = int(gain.argmax())
    if gain[j] < margin * pref.strength or (chance[j] < pref.confidence and near[0] >= 0.68):
        return (0, 0.0, {})
    detail = dict(fallback=int(baseline), early=float(near[j + 1]), escape=float(danger[j + 1]))
    if pref.instant:
        detail.update(
            recovery=float(response[j + 1]),
            recoveryBase=float(response[0]),
            shortGain=float(delta[:, j].mean()),
        )
    return (j + 1, float(gain[j]), detail)
