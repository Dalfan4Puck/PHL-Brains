from __future__ import annotations

import numpy as np

import phl_brains.ctu.roster.contact as contact
from phl_brains.ctu.roster.controller import commands as packets

COUNT = 69

DIFFERENCES = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, -20.0, 0.0],
        [0.0, -13.0, 0.0],
        [0.0, -8.0, 0.0],
        [0.0, 8.0, 0.0],
        [0.0, 13.0, 0.0],
        [0.0, -15.0, -22.0],
        [0.0, -15.0, -11.0],
        [0.0, -15.0, 11.0],
        [0.0, -15.0, 22.0],
        [0.0, -9.0, -22.0],
        [0.0, -9.0, -11.0],
        [0.0, -9.0, 11.0],
        [0.0, -9.0, 22.0],
        [0.0, 0.0, -22.0],
        [0.0, 0.0, -11.0],
        [0.0, 0.0, 11.0],
        [0.0, 0.0, 22.0],
        [0.0, 7.0, -22.0],
        [0.0, 7.0, -11.0],
        [0.0, 7.0, 11.0],
        [0.0, 7.0, 22.0],
        [-1.0, -17.0, -18.0],
        [-1.0, -17.0, 0.0],
        [-1.0, -17.0, 18.0],
        [-1.0, -9.0, -18.0],
        [-1.0, -9.0, 0.0],
        [-1.0, -9.0, 18.0],
        [-1.0, 0.0, -18.0],
        [-1.0, 0.0, 0.0],
        [-1.0, 0.0, 18.0],
        [-1.0, 8.0, -18.0],
        [-1.0, 8.0, 0.0],
        [-1.0, 8.0, 18.0],
        [1.0, -17.0, -18.0],
        [1.0, -17.0, 0.0],
        [1.0, -17.0, 18.0],
        [1.0, -9.0, -18.0],
        [1.0, -9.0, 0.0],
        [1.0, -9.0, 18.0],
        [1.0, 0.0, -18.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 18.0],
        [1.0, 8.0, -18.0],
        [1.0, 8.0, 0.0],
        [1.0, 8.0, 18.0],
        [-2.0, -11.0, 0.0],
        [-2.0, 0.0, 0.0],
        [2.0, -11.0, 0.0],
        [2.0, 0.0, 0.0],
    ],
    dtype="<f4",
)

LIMITS = np.array([[-4.0, -25.0, -92.5], [4.0, 80.0, 92.5]], dtype="<f4")

NAMES = (
    "current",
    "finish",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "change",
    "suffix",
    "mix",
    "human",
    "suffix",
    "mix",
    "human",
    "suffix",
    "mix",
    "human",
    "suffix",
    "mix",
    "human",
    "suffix",
    "mix",
    "human",
    "suffix",
    "mix",
    "human",
)

START = 51

TOP = 6

UNITS = np.array([1.5499999523162842, 14.0, 29.0], dtype="<f4")


def scale(v):
    return v / UNITS


def choices(u, library):
    """Temporal action proposals. The caller supplies a canonical plan."""
    if (
        u.shape != (12, 8)
        or library.ndim != 3
        or library.shape[1:] != (8, 3)
        or (len(library) < TOP)
        or (not np.isfinite(u).all())
        or (not np.isfinite(library).all())
    ):
        raise ValueError("Invalid wind-up or gesture library")
    first = u[:8, 5:]
    w = np.array([1.5, 1.3, 1.1, 1.0, 0.78, 0.55, 0.36, 0.15], "f")
    cost = (scale(library - first) ** 2).sum(2) @ w
    ids = np.argsort(cost, kind="stable")[:TOP]
    human = library[ids]
    options = np.broadcast_to(u, (COUNT, 12, 8)).copy()
    ramp = np.array([0.13, 0.35, 0.66, 0.89, 1.0, 1.0, 0.86, 0.68], "f")
    options[:START, :8, 5:] = first + DIFFERENCES[:, None] * ramp[None, :, None]
    for i, (weight, taper) in enumerate(
        [
            (0.95, [0.0, 0.0, 0.0, 0.0, 0.58, 0.86, 1.0, 1.0]),
            (0.55, [0.2, 0.5, 0.82, 1.0, 1.0, 1.0, 1.0, 0.95]),
            (1.0, [0.2, 0.5, 0.82, 1.0, 1.0, 1.0, 1.0, 0.95]),
        ]
    ):
        blend = weight * np.array(taper, "f")
        options[START + i :: 3, :8, 5:] = first + (human - first) * blend[None, :, None]
    a = options[:, :8, 5:]
    a[:] = np.clip(a, *LIMITS)
    a[:, :, 0] = np.rint(a[:, :, 0])
    options[:2] = u
    return options


def initial(a, issued):
    """Read the exact first four commands and the proposed suffix."""
    if len(a.queue) != 3:
        raise ValueError("Expected a four-command shot")
    u = packets(a.last, 1)
    raw = contact.physical(np.stack([issued, *a.queue]), a.hand)
    if not np.allclose(raw, u[:4], atol=2e-05, rtol=0.0):
        raise ValueError("Unexpected shot prefix")
    u[:4] = raw
    return u


def amend(a, wrist):
    """Apply only the requested wheel and stick axes to the current plan."""
    if (
        len(a.queue) != 3
        or wrist.shape != (4, 3)
        or (not np.isfinite(wrist).all())
        or (wrist < LIMITS[0] - 0.0001).any()
        or (wrist > LIMITS[1] + 0.0001).any()
        or (wrist[:, 0] != np.rint(wrist[:, 0])).any()
    ):
        raise ValueError("Invalid shot suffix")
    u = packets(a.last, 1)[:4]
    u[:, 5:] = wrist
    a.angles = wrist[-1, 1:].copy()
    a.last = a.last.copy()
    a.last[:4, 8] = wrist[:, 0] / 4.0
    a.last[:4, 12] = (wrist[:, 1] - 40.0) / 35.0
    a.last[:4, 13] = wrist[:, 2] / 55.0
    out = contact.physical(u, a.hand)
    a.queue.clear()
    a.queue.extend(out[1:])
    return out[0]
