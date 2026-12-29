from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

import phl_brains.ctu.roster.contact as contact
import phl_brains.ctu.roster.phrase as phrase
from phl_brains.ctu.roster.actions import discretize
from phl_brains.ctu.roster.controller import commands
from phl_brains.ctu.roster.starts import estimate

NAMES = (
    "actor",
    "receiver",
    "unadjusted",
    "blend",
    "likely",
    "second",
    "third",
    "spread",
    "next",
    "negative",
    "positive",
    "up",
    "down",
    "previous",
    "following",
)


class Visit:
    """Temporary view. A direct reference to the real gesture state survives."""

    def __init__(self, original):
        self.original = original
        self.snapshot = None

    @property
    def neutral(self):
        return self.original.neutral

    @neutral.setter
    def neutral(self, v):
        self.original.neutral = v

    def __getattr__(self, k):
        return getattr(self.original, k)

    def apply(self, actor, h, ref):
        prior = actor.last.copy()
        planned = self.original.apply(actor, h, ref)
        if actor.decisions[-1]["request"] in ("retain", "exit"):
            self.snapshot = (h, ref, prior, planned.copy())
        return planned


def body(player):
    """Look through optional trajectory and swing wrappers."""
    base = getattr(player, "body", player)
    return getattr(base, "skater", base)


@dataclass
class Proposals:
    history: np.ndarray
    phi: np.ndarray
    movement: np.ndarray
    intent: np.ndarray


def modified(canonical):
    """Small signed input variations with the same warm-up on either side."""
    u = np.broadcast_to(canonical, (6, 12, 8)).copy()
    change = np.array([[0, -6], [0, 6], [-3, 0], [3, 0], [0, 0], [0, 0]], "f")
    envelope = np.array([0.18, 0.46, 0.8, 1.0, 1.0, 1.0, 0.92, 0.8, 0.64, 0.4, 0.15, 0.0], "f")
    u[:, :, 6:8] = np.clip(
        u[:, :, 6:8] + change[:, None] * envelope[None, :, None], [-25.0, -92.5], [80.0, 92.5]
    )
    u[4:, :4, 5] = np.clip(u[4:, :4, 5] + np.array([[-1], [1]], "f"), -4.0, 4.0)
    return u


def limit(candidate, main):
    """Bound the additional angular travel over the current four requests.

    A proposal can smoothly diverge from the planned blade path. The
    previous input is fixed, so do not begin with a large discontinuity.
    """
    c = candidate.copy()
    c[..., :5] = main[:, :5]
    limit = np.array([0.26, 0.56, 0.86, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], "f")[
        :, None
    ] * np.array([6.0, 13.0], "f")
    delta = np.clip(c[:, :, 6:8] - main[None, :, 6:8], -limit, limit)
    c[:, :, 6:8] = np.clip(main[None, :, 6:8] + delta, [-25.0, -92.5], [80.0, 92.5])
    c[:, :, 5] = np.round(main[None, :, 5] + np.clip(c[:, :, 5] - main[None, :, 5], -1.0, 1.0)).clip(
        -4.0, 4.0
    )
    c[0] = main
    return c


@torch.no_grad()
def candidates(a, phi, net, snapshot):
    x = np.asarray(list(a.hist)[-phrase.STEPS :], "f")
    h, ref, prior, raw = snapshot
    frame = torch.from_numpy(x[:, phrase.HISTORY])[None]
    ctx, logits, status, size = net.encode(h, ref, frame)
    prob = status.sigmoid()[0]
    values, ids = (logits[0] - 0.27 * net.frequency.log()).topk(10)
    acts, track = net.decode(h, ref, frame, ctx, ids)
    now = phrase.current(frame)
    span = phrase.ranges(torch.cat([now.expand(len(ids), -1)[:, None], track], 1))
    distance = torch.minimum(span[:, :2], 1.35 * size[:, :2]).sum(1)
    wide = values + 1.25 * distance - 0.5 * (size[:, :2] - span[:, :2]).abs().sum(1)
    spread = int(wide[3:].argmax()) + 3
    other = int(wide[3:].argsort(descending=True)[1]) + 3
    selected = acts[[0, 1, 2, spread, other]]
    selectedWeight = 0.45 + 0.55 * min(1.0, float(prob[0]) * 2.7)
    neutral = torch.from_numpy(prior)
    modes = neutral[None].expand(5, -1, -1).clone()
    modes[:, :, net.pos] = torch.lerp(neutral[None, :, net.pos], selected, selectedWeight)
    plans = torch.cat(
        [
            torch.from_numpy(np.stack([a.last, prior, raw])),
            discretize((neutral + torch.from_numpy(a.last))[None] * 0.5),
            discretize(modes),
        ],
        0,
    )
    physical = commands(plans.numpy(), 1)
    main = physical[0]
    moves = limit(np.concatenate([physical, modified(main)]), main)
    if (
        moves.shape != (len(NAMES), 12, 8)
        or not np.isfinite(moves).all()
        or np.any(moves[:, :, :5] != main[None, :, :5])
    ):
        raise ValueError("Invalid hand alternatives")
    info = torch.cat([prob, size[0], values[:4] - values[0]]).numpy()
    return Proposals(x, phi, moves, info)


@torch.inference_mode()
def observe_plan(player, net):
    """Run a single real decision, with its queue intact."""
    a = body(player)
    if a.queue:
        raise ValueError("A new plan is required")
    x = a.hist[-1]
    if np.hypot(x[24], x[25]) > 2.475 or x[29] > 1.6:
        return (player.decide(), None)
    phi = estimate(x[12:14]) if a.angles is None else a.angles.copy()
    saved = a.styles
    probe = Visit(saved)
    a.styles = probe
    try:
        move = player.decide()
    finally:
        a.styles = saved
    if probe.snapshot is None or a.decisions[-1]["request"] == "shoot":
        return (move, None)
    options = candidates(a, np.asarray(phi, "f"), net, probe.snapshot)
    expected = contact.physical(options.movement[0, :4], a.hand)
    original = np.stack([move, *a.queue])
    if not np.allclose(original, expected, atol=1.6e-05, rtol=0.0):
        raise ValueError("Original plan disagrees with issued inputs")
    options.movement[0, :4] = contact.physical(original, a.hand)
    return (move, options)


def replace(a, u):
    """Commit the first four requests, then re-read the real player state."""
    if len(a.queue) != 3 or a.decisions[-1]["request"] == "shoot":
        raise ValueError("Only a voluntary carry plan may change")
    if (
        u.shape != (12, 8)
        or not np.isfinite(u).all()
        or (not np.array_equal(u[:, :5], commands(a.last, 1)[:, :5]))
    ):
        raise ValueError("Invalid proposal or different skating inputs")
    a.angles = u[3, 6:8].copy()
    a.last = a.last.copy()
    a.last[:4, 8] = u[:4, 5] / 4.0
    a.last[:4, 12] = (u[:4, 6] - 40.0) / 35.0
    a.last[:4, 13] = u[:4, 7] / 55.0
    result = contact.physical(u[:4], a.hand)
    a.queue.clear()
    a.queue.extend(result[1:])
    return result[0]
