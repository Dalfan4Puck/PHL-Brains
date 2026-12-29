from __future__ import annotations

import numpy as np
import torch

import phl_brains.ctu.roster.team.value_continuation as future
import phl_brains.ctu.roster.team.value_inputs as vi
from phl_brains.ctu.roster.data import blade, board, body_axes, flat, length

CHANNELS = (
    "goalGain",
    "shotGain",
    "entryGain",
    "controlGain",
    "advanceGain",
    "stealChange",
    "dangerAfterCut",
    "shotAfterCut",
    "riskAtCatch",
    "nearestBlade",
    "pickupGap",
    "futureMargin",
    "forwardRoom",
    "attackRate",
    "arrivalMin",
    "underPressure",
    "exitRoute",
    "courseCover",
)


def _inside(point, margin):
    rows = point.reshape(-1, 2)
    d, n = board(rows)
    return (rows - n * np.maximum(0.0, margin - d)[:, None]).reshape(point.shape)


def recover(p, body, move, side):
    """Reconstruct the frozen menu's landing point.

    The stored option includes unsigned catch x, signed gain, length and
    launch direction. Length fixes the sign except on the centre line.
    Use the predicted wrist direction to break that symmetry.
    """
    signed_z = move[:, 12] * 12.0 * side
    absolute = move[:, 14] * 18.0
    span = move[:, 8] * 16.0
    plus = abs(np.hypot(absolute - p[:, 0], signed_z) - span)
    minus = abs(np.hypot(-absolute - p[:, 0], signed_z) - span)
    right, face = body_axes(body)
    horizontal = face[:, 0] * move[:, 30] + right[:, 0] * move[:, 31]
    use_right = np.where(abs(plus - minus) < 0.002, horizontal >= 0.0, plus < minus)
    return np.stack([np.where(use_right, absolute, -absolute), p[:, 1] + signed_z], -1)


def _intercept(point, catch, travel, pos, vel, mask):
    duration = travel / (1.0 + 0.28 * travel)
    shift = catch - point
    offset = pos - point[:, None]
    relative = shift[:, None] - vel * duration[:, None, None]
    part = (vi.dot(offset, relative) / vi.dot(relative, relative).clip(0.01)).clip(0.0, 1.0)
    d = np.where(mask, length(offset - relative * part[..., None]), 999.0)
    closest = d.argmin(1)
    j = np.arange(len(d))
    return (d[j, closest], closest, part[j, closest])


def scenarios(puck, own, scene, actor, target, moves, age=0):
    """Return three spatial observations and lane context for each proposal."""
    row = np.arange(len(puck))
    team = own[:, 0]
    body, tip, drift, hands = vi.delayed(scene, age)
    body[row, actor] = flat(own[:, 4:7])
    tip[row, actor] = flat(blade(own)[0])
    drift = drift.copy()
    drift[row, actor] = flat(own[:, 11:14])
    pos = flat(puck[:, :3])
    active = scene[..., 0] != 0
    goalies = scene[..., 2] == 1
    skaters = active & ~goalies
    rivals = skaters & (scene[..., 0] != team[:, None])
    if (
        not rivals.any(1).all()
        or not (scene[row, target, 0] == team).all()
        or (not skaters[row, target].all())
        or np.any(target == actor)
    ):
        raise ValueError("Need visible receiver and opposing skater")
    catch = recover(pos, own, moves, team)
    travel = moves[:, 7] * 1.4
    pace = drift[row, actor]
    puck_if_held = _inside(pos + 0.76 * pace, 0.12)
    closest, block, at = _intercept(pos, catch, travel, body, drift, rivals)
    near, poke, reach = _intercept(pos, catch, travel, tip, hands, rivals)
    use_blade = near < closest
    challenger = np.where(use_blade, poke, block)
    intercept = np.where(use_blade, reach, at)
    point = pos + (catch - pos) * intercept[:, None]

    def position(when, index, p):
        time = (when / (1.0 + 0.28 * when))[:, None, None]
        loc = _inside(body + drift * time, 0.55)
        stick = _inside(tip + drift * time, 0.02)
        sign = scene[row, index, 0, None]
        allies = skaters & (scene[..., 0] == sign) & (np.arange(10)[None] != index[:, None])
        opponent = skaters & (scene[..., 0] == -sign)
        keeper = goalies & (scene[..., 0] == -sign)
        motion = drift[row, index] * sign
        reading = future.describe(
            p * sign,
            motion,
            motion,
            loc * sign[:, :, None],
            stick * sign[:, :, None],
            drift * sign[:, :, None],
            allies,
            opponent,
            keeper,
        )
        mark = vi.nearest(length(stick - p[:, None]), opponent)
        return (reading, mark)

    hold, pressure = position(np.ones(len(pos), "f"), actor, puck_if_held)
    receipt, check = position(travel, target, catch)
    loss, _ = position(travel * intercept, challenger, point)
    supply = (catch[:, 1] - pos[:, 1]) * team
    d0 = vi.nearest(length(tip - pos[:, None]), rivals)
    gap = np.minimum(near, closest)
    margin = np.minimum(np.minimum(moves[:, 25], moves[:, 26]) * 5.0, gap)
    support = vi.columns(
        near / 5.0,
        check / 5.0,
        (check - pressure) / 6.0,
        np.tanh(supply / 14.0) * np.tanh(margin / 2.0),
        team * drift[row, target, 1] / 9.0,
        gap / 6.0,
        1.0 / (1.0 + d0),
        np.tanh((check - d0) / 3.0) / (1.0 + d0),
        intercept,
    )
    return (hold, receipt, loss, support)


@torch.inference_mode()
def proposed(models, puck, own, scene, actor, target, moves, age=0):
    if not len(puck):
        return np.zeros((0, len(CHANNELS)), "f")
    keep, catch, cut, geometry = scenarios(puck, own, scene, actor, target, moves, age)
    v = torch.from_numpy(np.concatenate([keep, catch, cut]))
    estimates = torch.stack([m(v) for m in models]).mean(0).sigmoid().numpy()
    carrying, receiving, turnover = np.split(estimates, 3)
    delta = receiving - carrying
    features = vi.columns(
        delta[:, 0] * 9.0,
        delta[:, 1] * 3.0,
        delta[:, 2:6],
        turnover[:, 0] * 8.0,
        turnover[:, 1] * 3.0,
        receiving[:, 6] * 7.0,
        geometry,
    )
    if features.shape[1] != len(CHANNELS) or not np.isfinite(features).all():
        raise ValueError("Malformed reception context")
    return features
