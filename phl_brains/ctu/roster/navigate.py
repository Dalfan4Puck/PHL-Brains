from __future__ import annotations

from dataclasses import dataclass

import torch

from phl_brains.ctu.roster.ice import turn
from phl_brains.ctu.roster.pressure import state as readings

BLOCK = 4

DT = 0.13333333333333333

N = 36

STEPS = 9


@dataclass(frozen=True)
class Profile:
    safety: float = 2.2
    space: float = 0.89
    post: float = 0.83
    bind: float = 0.48
    body: float = 0.45
    maintain: float = 0.44
    avoid: float = 0.083
    smooth: float = 0.1
    track: bool = False
    protect: float = 0.0
    hands: float = 0.0


def arena(p):
    q = p.abs() - p.new_tensor([9.0, 33.0])
    wall = (
        13.5 - torch.minimum(q.amax(-1), q.new_zeros(1)) - torch.linalg.vector_norm(q.clamp_min(0), dim=-1)
    )
    q = (p.abs() - p.new_tensor([0.0, 40.72])).abs() - p.new_tensor([1.68, 0.86])
    post = q.amax(-1).clamp(max=0.0) + torch.linalg.vector_norm(q.clamp_min(0.0), dim=-1)
    return (wall, post)


def surface(x, local):
    attack = x[52:54]
    center = x[10:12] * x.new_tensor([22.0, 46.0])
    return center + turn(local, attack[1], -attack[0])


def danger(distance, margin, weight):
    loss = (margin - distance).clamp_min(0.0)
    time = 1.0 / DT
    closing = torch.diff(distance, dim=1, prepend=distance[:, :1]) * time
    impact = loss.clamp(max=0.42) * (-closing).clamp(0.0, 9.0) * 0.42
    term = (loss + impact) * weight
    return term.amax(1) + 0.25 * term.mean(1)


def responses(goals, h, ref):
    """Alternative human plans from the same state for a threatened carry."""
    from .goals import OPTIONS

    style = torch.tensor([OPTIONS.index(k) for k in ("retain", "back", "fore", "sweep")])
    n = len(style)
    options, _ = goals.plan(h.expand(n, -1), ref.expand(n, -1, -1), style, style.new_zeros(n))
    return options


def defend(proposal, others, path, opponent, support, level):
    """Choose a small change to the learned carry in a predicted contest.

    Protect a supported puck only. The alternatives are complete
    human motor sequences. The skater and stick share one forecast of
    the defender, so neither a side nor a direction is preassigned.
    """
    from .actions import discretize

    plans = torch.cat([proposal, others], 0)
    xyz = path[:3, :2]
    theta = path[:3, 2]
    local = plans[:, BLOCK - 1 :: BLOCK, 5:7] * 2.0
    tips = xyz[None] + turn(local, theta.cos(), theta.sin())
    targets, likelihood = opponent
    gap = torch.linalg.vector_norm(tips[:, :, None] - targets[None, :3], dim=-1)
    weight = tips.new_tensor([1.0, 0.88, 0.68])
    risk = torch.exp(-0.5 * (gap / 0.97).square()) * likelihood[None, :3] * weight[None, :, None]
    danger = risk.amax(2).mean(1) + 0.44 * risk.amax((1, 2))
    cost = (local - local[:1]).norm(dim=2).mean(1)
    cost += 0.8 * (local[:, 0] - local[:1, 0]).norm(dim=1)
    cost += 0.7 * (plans[:, :BLOCK, 12:] - plans[:1, :BLOCK, 12:]).norm(dim=2).mean(1)
    value = level * support * (danger[0] - danger) - cost
    value[1:] -= 0.025
    k = int(value.argmax())
    if k == 0:
        return (proposal, 0)
    alpha = min(0.82, 0.33 + float(value[k]))
    target = proposal.clone()
    for sl in (slice(5, 9), slice(12, 14)):
        target[0, :, sl] = torch.lerp(proposal[0, :, sl], others[k - 1, :, sl], alpha)
    return (discretize(target), k)


class Navigator:
    def skaters(self, o):
        present = o[:, 30] > 0.5
        pred = o[present, 3:5] * 5.0
        velocity = o[present, 5:7] * 8.0
        time = 0.1 + 0.5 * (1.0 - torch.exp(-self.t / 0.5))
        return pred[None] + time[:, None, None] * velocity[None]

    @torch.inference_mode()
    def plan(self, history, o, proposal, cfg, previous=None, support=0.0, alternatives=None):
        x = history[-1]
        buttons = proposal[0, :, :5]
        now = torch.cat([x[:4], x[5:10]])
        base = torch.cat([buttons, buttons[-1:].expand(N - len(buttons), -1)])
        base = base.reshape(1, STEPS, BLOCK, 5)
        actions = torch.cat([base, self.rep], 0)
        y = self.net(now[None].expand(len(actions), -1), actions)
        positions = y[:, :, :2]
        wall, net = arena(surface(x, positions))
        risk = danger(wall, cfg.space, self.weights) + danger(net, cfg.post, self.weights)
        others = self.skaters(o)
        blade_risk = None
        if cfg.track and self.reader is None:
            raise ValueError("Missing passive player predictor")
        if cfg.track and len(others[0]):
            visible = o[o[:, 30] > 0.5]
            values = readings(history, o)
            paths, hits = self.reader(values)
            near = visible[:, 3:5].norm(dim=1) < 2.65
            others = torch.where(near[None, :, None], paths[:, :, :2].transpose(0, 1), others)
            rivals = near & (visible[:, 23] < 0.5) & (visible[:, 24] < 0.5)
            if rivals.any() and cfg.protect > 0:
                blade_risk = (paths[rivals, :, 2:].transpose(0, 1), hits[rivals].sigmoid().transpose(0, 1))
        if others.numel() and cfg.body:
            bodies = torch.linalg.vector_norm(positions[:, :, None] - others[None], dim=-1).amin(2)
            risk += cfg.body * danger(bodies, 1.22, self.weights)
        change = ((actions - base).abs() * self.keys).sum(3).mean(2)
        diff = (change * self.late).sum(1) / self.late.sum()
        hand = proposal[0, BLOCK - 1 :: BLOCK, 5:7] * 2.0
        angle = y[:, : len(hand), 2]
        tip = positions[:, : len(hand)] + turn(hand[None], angle.cos(), angle.sin())
        slip = torch.linalg.vector_norm(tip - tip[:1], dim=-1).mean(1)
        if blade_risk is not None:
            tip_path, chance = blade_risk
            dist = torch.linalg.vector_norm(tip[:, :, None] - tip_path[None, : len(hand)], dim=-1)
            poke = torch.exp(-0.5 * (dist / 0.86) ** 2) * chance[None, : len(hand)]
            risk += cfg.protect * support * poke.amax((1, 2))
        slowdown = (y[0, :, 3:5].norm(dim=1)[None] - y[:, :, 3:5].norm(dim=2)).clamp_min(0.0)
        bias = torch.cat([self.record.new_zeros(1), cfg.avoid + 0.009 * (10.0 - self.plausible)])
        penalty = diff + cfg.bind * slip + cfg.maintain * slowdown.mean(1) + bias
        if previous is not None:
            flicker = ((actions[:, 0, 0] - previous[1, 0]).abs() * self.keys).sum(1)
            penalty += cfg.smooth * flicker
        score = cfg.safety * risk + penalty
        best = int(score.argmin())
        selected = 0
        if cfg.hands and blade_risk is not None and (alternatives is not None):
            proposal, selected = defend(proposal, alternatives, y[best], blade_risk, support, cfg.hands)
        if self.inspect:
            angle = y[best, :3, 2]
            local = proposal[0, BLOCK - 1 :: BLOCK, 5:7] * 2.0
            traced = positions[best, :3] + turn(local, angle.cos(), angle.sin())
            self.latest = dict(
                body=positions[best].clone(),
                blade=traced.clone(),
                basic=positions[0].clone(),
                candidate=best,
            )
        follow = actions[best] if best else None
        if best:
            proposal[0, :BLOCK, :5] = actions[best, 0]
        return (
            proposal,
            follow,
            dict(
                alternative=best,
                hand=selected,
                prior=round(float(risk[0]), 4),
                risk=round(float(risk[best]), 4),
                limit=round(float(wall[best].min()), 3),
                post=round(float(net[best].min()), 3),
            ),
        )
