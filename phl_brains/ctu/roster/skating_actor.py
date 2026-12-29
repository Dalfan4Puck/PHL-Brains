from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace

import torch
import torch.nn as nn

import phl_brains.ctu.roster.approaches as approaches
import phl_brains.ctu.roster.ice as ice


@dataclass(frozen=True)
class Navigation:
    prior: float = 0.0
    board: float = 0.0
    net: float = 0.0
    inertia: float = 1.0
    extend: bool = False
    pace: float = 1.0
    human: float = 0.0
    velocity: float = 1.0
    advice: str = ""


class Forecast(nn.Module):
    def forward(self, x, actions):
        if self.share == 1.0:
            return self.old(x, actions)
        new = torch.stack([m(x, actions) for m in self.nets]).mean(0)
        if self.share == 0.0:
            return new
        return torch.lerp(new, self.old(x, actions), self.share)


class Reuse:
    """Supply the same physical prediction to both ranking functions."""

    def __init__(self, x, u, y):
        self.x = x
        self.u = u
        self.y = y

    def __call__(self, x, u):
        if not torch.equal(self.x, x) or not torch.equal(self.u, u):
            raise ValueError("Cannot reuse a different route forecast")
        return self.y


def rerank(nav, course, history, proposal, c):
    x = history[-1]
    now = torch.cat([x[:4], x[5:10]])
    keys = proposal[0, :, :5]
    extended = torch.cat([keys, keys[-1:].expand(ice.N - len(keys), -1)])
    jobs = torch.cat([extended.reshape(1, ice.STEPS, ice.BLOCK, 5), nav.rep])
    state = now[None].expand(len(jobs), -1)
    future = nav.net(state, jobs)
    penalty = course.preference(history, future, c.velocity)
    if not torch.isfinite(penalty).all():
        raise ValueError("Invalid route likelihood")
    plan = copy(nav)
    plan.plausible = nav.plausible - penalty[1:] * (c.human / 0.009)
    plan.net = Reuse(state, jobs, future)
    return plan


class Planner:
    def __getattr__(self, key):
        return getattr(self.base, key)

    @torch.inference_mode()
    def plan(self, history, other, proposal, cfg, previous=None, support=0.0, alternatives=None):
        nav = self.base
        c = self.profile
        settings = replace(
            cfg,
            space=cfg.space + c.board,
            post=cfg.post + c.net,
            smooth=cfg.smooth * c.inertia,
            maintain=cfg.maintain * c.pace,
        )
        if previous is not None and c.extend:
            if previous.shape != (ice.STEPS, ice.BLOCK, 5):
                raise ValueError("Bad route history")
            nav = copy(nav)
            carried = torch.cat([previous[1:], previous[-1:]], 0)
            nav.rep = torch.cat([nav.rep, carried[None]], 0)
            nav.plausible = torch.cat([nav.plausible, nav.plausible.median()[None]])
        if self.course is not None:
            nav = rerank(nav, self.course, history, proposal, c)
        if self.advisor is not None:
            if self.course is None:
                raise ValueError("A predicted course is required")
            result = approaches.decide(
                nav, history, other, proposal, settings, previous, support, alternatives, self.advisor
            )
        else:
            result = nav.plan(history, other, proposal, settings, previous, support, alternatives)
        if getattr(nav, "inspect", False):
            self.base.latest = nav.latest
        return result
