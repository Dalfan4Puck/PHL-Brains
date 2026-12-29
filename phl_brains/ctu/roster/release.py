from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

BASE = 737

CASES = 6

CHANNELS = 569

D = 14

IMPORTANCE = (0.13, 0.23, 0.44, 0.2, -0.08)

LENGTH = 12

OPTIONS = ("natural", "retain", "exit", "stride", "sweep", "back", "fore", "release", "shoot")

TIMINGS = (8, 11, 14, 17, 20, 23)


def order(p):
    return (p * p.new_tensor(IMPORTANCE)).sum(-1)


def repeat(x, n=CASES):
    return x[:, None].expand(-1, n, *x.shape[1:])


def features(goals, recordings):
    """Generate only causal, pre-release features of each candidate."""
    count = len(recordings)
    values = recordings[:, :CHANNELS]
    raw = recordings[:, CHANNELS:BASE].reshape(-1, LENGTH, D)
    chance = recordings[:, BASE : BASE + 10]
    clock = recordings[:, BASE + 10 :]
    pose = values[:, 384:492]
    eta = torch.tensor(TIMINGS, device=pose.device).repeat(count)
    shoot = torch.full_like(eta, OPTIONS.index("shoot"))
    plans, key_logits, forecast = goals(repeat(values).flatten(0, 1), repeat(raw).flatten(0, 1), shoot, eta)
    options = plans.view(count, CASES, LENGTH, D)
    before = forecast.sigmoid().reshape(count, CASES, -1)
    t = eta.view(count, CASES, 1)
    prior = clock @ torch.arange(2.5, 25.0, 4.0, device=pose.device)
    estimate = prior[:, None, None]
    distance = (estimate - t) / 8.0
    timing = torch.cat(
        [t / 24.0, distance, distance.abs(), distance.square(), repeat(chance), repeat(clock), before], 2
    )
    simple = torch.cat([pose[:, :43], pose[:, 43:46], pose[:, 49:56], pose[:, -10:]], 1)
    low = repeat(simple)
    body = options[:, :, (1, 4, 7, 11)]
    seen = repeat(raw[:, (1, 4, 7, 11)])
    action = body.flatten(2)
    diff = (body - seen).flatten(2)
    net = pose[:, 49:51][:, None, None]
    tip = body[:, :, :, 5:7] * 2.0
    puck = pose[:, None, None, 24:26] * 2.0
    relspeed = pose[:, None, None, 32:34] * 5.0
    dt = body.new_tensor([2.0, 5.0, 8.0, 12.0])[None, None, :, None] / 30.0
    future = puck + dt * relspeed
    gap = tip - future
    toward = (gap * net).sum(-1)
    across = gap[..., 0] * net[..., 1] - gap[..., 1] * net[..., 0]
    change = tip[:, :, 1:] - tip[:, :, :-1]
    step = (change * net).sum(-1)
    relative = torch.cat([toward, across, gap.norm(dim=-1), step], 2)
    context = repeat(values[:, :384])
    both = torch.cat([low, timing], 2)
    detailed = torch.cat([both, action, diff, relative], 2)
    return dict(pose=both, plans=detailed, context=torch.cat([detailed, context], 2))


@dataclass
class Config:
    features: int
    kind: str = "plans"
    width: int = 48
    dropout: float = 0.2


class Selector(nn.Module):
    def forward(self, x):
        h = self.main(((x - self.mean) / self.std).clamp(-4.0, 4.0))
        diff = h - h.mean(1, keepdim=True)
        return self.classify(torch.cat([h, diff], 2))


class TimingEnsemble(nn.Module):
    @torch.inference_mode()
    def predict(self, goals, h, ref, prob, clock):
        terms = features(goals, torch.cat([h, ref.flatten(1), prob, clock], 1))
        candidates = torch.stack([m(terms[m.cfg.kind]).sigmoid() for m in self.members])
        return candidates.mean(0)
