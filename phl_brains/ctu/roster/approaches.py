from __future__ import annotations

from copy import copy
from dataclasses import dataclass

import torch

import phl_brains.ctu.roster.ice as ice
import phl_brains.ctu.roster.navigate as navigate

COUNT = 6


@dataclass
class Menu:
    ids: torch.Tensor
    memory: torch.Tensor
    instructions: torch.Tensor
    paths: torch.Tensor


def distances(x, y):
    rink = navigate.surface(x, y[:, :, :2])
    return navigate.arena(rink)


def select(actions, y, order, original, n=COUNT):
    k = len(y)
    if (
        actions.shape != (k, 9, 4, 5)
        or y.shape != (k, 9, 6)
        or order.shape != (k,)
        or (n < 2)
        or (not 0 <= original < k)
    ):
        raise ValueError("Incorrect route library")
    start = actions[:, 0].flatten(1)
    key = actions[:, 0].mean(1)
    movement = torch.cat(
        [
            key * key.new_tensor([1.0, 0.64, 0.45, 0.78, 0.58]),
            y[:, 2, :2] / 1.6,
            y[:, 5, :2] / 3.0,
            y[:, 7, :2] / 5.5,
            y[:, 2, 3:5],
            y[:, -1, 3:5],
        ],
        1,
    )
    selected = [original]
    separation = None
    possible = torch.ones(k, dtype=torch.bool)
    while len(selected) < n:
        j = selected[-1]
        possible &= (start != start[j]).any(1)
        if not possible.any():
            raise ValueError("Insufficient distinct skating commands")
        gap = (movement - movement[j]).square().sum(1).sqrt()
        separation = gap if separation is None else torch.minimum(separation, gap)
        mixed = order - (0.22 if len(selected) == 1 else 0.69) * separation.clamp(max=2.4)
        selected.append(int(mixed.masked_fill(~possible, torch.inf).argmin()))
    return torch.as_tensor(selected)


def build(nav, history, proposal, cfg, prior, support, original):
    x = history[-1]
    acts = nav.net.u
    y = nav.net.y
    if (
        y.ndim != 3
        or len(y) != len(nav.rep) + 1
        or history.shape != (16, 108)
        or (proposal.shape[:2] != (1, 12))
    ):
        raise ValueError("Missing skating forecast")
    rail, cage = distances(x, y)
    wall = navigate.danger(rail, cfg.space, nav.weights)
    post = navigate.danger(cage, cfg.post, nav.weights)
    stress = wall + post
    shape = torch.cat([x.new_zeros(1), cfg.avoid + 0.009 * (10.0 - nav.plausible)])
    diff = ((acts - acts[:1]).abs() * nav.keys).sum(3).mean(2)
    change = (diff * nav.late).sum(1) / nav.late.sum()
    cost = shape + cfg.safety * stress + 0.62 * change
    ids = select(acts, y, cost, original)
    body = y[ids]
    u = acts[ids]
    xy = body[:, :, :2]
    turn = body[:, :, 2]
    v = body[:, :, 3:5]
    speed = v.norm(dim=-1)
    dt = nav.t
    puck = 2.0 * x[None, 24:26] + 8.0 * dt[:, None] * x[None, 30:32]
    rel = puck[None] - xy
    local = ice.turn(rel, turn.cos(), -turn.sin())
    stick = proposal[0, 3::4, 5:7] * 2.0
    wish = torch.cat([stick, stick[-1:].expand(6, -1)], 0)
    gap = (local - wish[None]).norm(dim=-1)
    state = torch.stack([rail[ids], cage[ids], speed, gap, turn.cos(), turn.sin()], 2)
    prior_keys = acts[:1, 0].expand(len(ids), -1, -1)
    if prior is not None:
        prior_keys = prior[1:2].expand(len(ids), -1, -1)
    joined = torch.cat(
        [body, body - body[:1], state, state - state[:1], local, u.mean(2), u.mean(2) - u[:1].mean(2)], 2
    )
    past = torch.cat(
        [
            u[:, 0].flatten(1),
            prior_keys.flatten(1),
            acts[:1, 0].flatten(1).expand(len(ids), -1),
            proposal[0, 3::4, 5:].flatten()[None].expand(len(ids), -1),
            torch.stack(
                [
                    shape[ids],
                    change[ids],
                    wall[ids],
                    post[ids],
                    cost[ids],
                    x.new_full((len(ids),), support),
                    x.new_full((len(ids),), float(prior is not None)),
                ],
                1,
            ),
        ],
        1,
    )
    return Menu(ids, history[1::2], past, joined)


def adjust(nav, menu, reward):
    """A common offset leaves all comparisons with action zero intact."""
    if reward.shape != menu.ids.shape or not torch.isfinite(reward).all():
        raise ValueError("Unknown preferences")
    weight = reward.new_zeros(len(nav.rep) + 1)
    weight[menu.ids] = reward
    custom = copy(nav)
    custom.plausible = nav.plausible + (weight[1:] - weight[0]) / 0.009
    return custom


def decide(nav, history, other, proposal, cfg, prior, support, alternatives, advisor):
    baseline = nav.plan(history, other, proposal.clone(), cfg, prior, support, alternatives)
    first = baseline[2]["alternative"]
    choices = build(nav, history, proposal, cfg, prior, support, first)
    amount, note = advisor(choices)
    if amount is None or not amount.any():
        return baseline
    updated = adjust(nav, choices, amount)
    result = updated.plan(history, other, proposal, cfg, prior, support, alternatives)
    if nav.inspect:
        nav.latest = updated.latest
    result[2].update(previousSelection=first, approach=note)
    return result
