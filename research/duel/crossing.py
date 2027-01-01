"""Choose a smooth stroke from both sticks' anticipated paths, even in a contested read."""

import json
import numpy as np
import torch

from research.mentor import student
from . import data, deflect, mind, run, strikepath, tipcast, trajectory

VERSION = "deflection-crossing-1"
INPUTS = 103 + 11 + 6 + 3 + 3 + 3
OPTIONS = 46 + 6 + 3 + 1


def permitted(o, belief):
    # Physical range and who can play the puck are separate questions.
    return (
        (o[:, 9] < 0.5)
        & (o[:, 17] < 3.4)
        & (o[:, 18] < 0.38)
        & (o[:, 82] < 5)
        & (o[:, 29] < 1.6)
        & (belief[:, 0] < 0.55)
    )


def feasible(last, old, plans):
    """Vectorized deployment limit. The original wrist is always selectable."""
    if (
        plans.shape != (len(old), deflect.N, 3, 3)
        or old.shape != last.shape
        or old.shape != (len(old), 3)
    ):
        raise ValueError("Invalid requests")
    valid = np.isfinite(plans).all((2, 3)) & ((plans >= student.LO) & (plans <= student.HI)).all((2, 3))
    previous = np.broadcast_to(np.stack((last, old), axis=1)[:, None], (len(old), deflect.N, 2, 3))
    speed = np.diff(np.concatenate((previous, plans), axis=2), axis=2)
    valid &= (abs(speed[:, :, 1:]) <= student.LIMIT + 0.0001).all((2, 3))
    u, v = speed[:, :, :-1], speed[:, :, 1:]
    valid &= ~((u * v < 0) & (np.minimum(abs(u), abs(v)) > 3)).any((2, 3))
    acceleration = np.linalg.norm((v - u)[..., 1:] / student.LIMIT[1:], axis=-1)
    valid &= acceleration.max(2) <= 1
    valid[:, 0] = True
    return valid


@torch.inference_mode()
def encode(o, one, three, belief, last, old, ask, response, other, *, phase=None):
    x, k, actions, forecast = trajectory.encode(o, old, ask, response, poses=True, phase=phase)
    n = len(o)
    flip = student.flip(o[:, 10])
    plane = flip[:, :2]
    tip, risk = tipcast.predict(other, o, one, three)
    puck = o[:, None, 15:17] + np.concatenate(
        (np.zeros((n, 1, 2), "f"), belief[:, 11:15].reshape(n, 2, 2) * mind.SCALES[:2, None]), 1
    )
    gap = (tip - puck) * plane[:, None]
    distance = np.linalg.norm(gap, axis=-1)
    # Interpolate from the current estimate to 100 ms inside this stroke.
    if phase is None:
        fractions = np.asarray([0.3, 0.7, 1.0], "f")[None, :, None]
    else:
        from phl_brains.ctu.protocol import timing

        widths = np.asarray([[timing(i + k) for k in range(3)] for i in range(3)], "i")
        fractions = (widths.cumsum(1)[phase] / 10.0).astype("f")[:, :, None]
    line = (tip[:, 0:1] + (tip[:, 1:2] - tip[:, 0:1]) * fractions) * plane[:, None]
    sep = forecast[..., :2] - line[:, None]
    reach = np.linalg.norm(sep, axis=-1)
    away = trajectory.normalized(-gap[:, 1])
    predicted_push = (
        forecast[:, :, 2, :2] - forecast[:, :, 0, :2] - (forecast[:, :, 2, 3:5] - forecast[:, :, 0, 3:5])
    )
    across = (predicted_push * away[:, None]).sum(-1, keepdims=True)
    state = np.column_stack(
        [x, belief[:, :11], gap.reshape(n, 6), distance, risk, (old - last) * flip / student.LIMIT]
    )
    options = np.concatenate((k, sep.reshape(n, deflect.N, -1), reach, across), -1)
    axes = trajectory.space(o)
    axes[:, 1] = away
    valid = feasible(last, old, actions)
    close = (distance[:, :2].min(1) < 2.1) | (risk[:, :2].max(1) > 0.35)
    valid[:, 1:] &= (permitted(o, belief) & close)[:, None]
    if not (np.isfinite(state).all() and np.isfinite(options).all()):
        raise ValueError("Invalid prediction")
    return state.astype("f"), options.astype("f"), axes, valid, actions


def inputs(a, q, ask, response, *, aligned=False):
    with np.load(a.other, allow_pickle=False) as f:
        other = tipcast.read(f, json.loads(f["othercfg"].tobytes()))
    with np.load(a.source, allow_pickle=False) as f, np.load(a.history, allow_pickle=False) as h:
        if h["contact"].item() != run.digest(a.source):
            raise ValueError("History from unrelated positions")
        ids = q["indices"]
        belief = f["pred"][ids]
        previous = h["previous"][ids]
        past = data.expand(h["past"][ids])
        base = h["base"].item()
    blocks = []
    for start in range(0, len(ids), 192):
        ix = slice(start, start + 192)
        blocks.append(
            encode(
                q["raw"][ix],
                past[ix, 0],
                past[ix, 1],
                belief[ix],
                previous[ix],
                q["prior"][ix],
                ask[ix],
                response,
                other,
                phase=q["tick"][ix] % 3 if aligned else None,
            )[:4]
        )
    x, u, axes, valid = [np.concatenate(rows) for rows in zip(*blocks, strict=True)]
    valid[q["tick"] < 3, 1:] = False
    if x.shape[-1] != INPUTS or u.shape[-1] != OPTIONS:
        raise ValueError("Incompatible crossing features")
    return (
        x,
        u,
        axes,
        valid,
        previous,
        belief[:, 1:3].max(1) < 0.48,
        dict(other=run.digest(a.other), history=run.digest(a.history), base=base),
    )


def supports(row, snaps):
    before, after = snaps.sum((0, 2)).tolist()
    row["snaps"] = [before, after]
    row["afterStroke"] = snaps[:, :, 3:].sum((0, 2)).tolist()
    return (
        trajectory.supports(row)
        and (after - before) * 10 <= row["changed"]
        and all(row["after"]["speedOwn"] >= row[base]["speedOwn"] for base in ("before", "repeat"))
    )


class Stroke(strikepath.Stroke):
    def proposal(self, o, one, three, belief, last, old, request):
        if not permitted(o, belief)[0]:
            return None
        return self.decide(o, one, three, belief, last, old, request)


def reader(f, cfg, estimate, response):
    if tuple(cfg["roles"]) != strikepath.ROLES:
        raise ValueError("Both roles must qualify")
    other = tipcast.read(f, cfg["othercfg"])

    @torch.inference_mode()
    def decide(o, one, three, belief, last, old, ask):
        state, key, axes, valid, plans = encode(o, one, three, belief, last, old, ask, response, other)
        pred = estimate(state, key)
        idx, value = trajectory.rank(
            pred, trajectory.behind(o), cfg["minimum"], cfg["penalty"], axes, valid
        )
        return int(idx[0]), float(value[0]), plans[0, idx[0]]

    return strikepath.ROLES, decide, Stroke
