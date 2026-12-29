from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

import phl_brains.ctu.roster.phrase as phrase
import phl_brains.ctu.roster.response as response

FIELDS = (
    "possession",
    "finish",
    "pace",
    "outside",
    "inside",
    "back",
    "fore",
    "control",
    "gain",
    "wide",
    "crossing",
    "turn",
    "both",
    "board",
    "goalFrame",
    "stopped",
    "release",
    "shot",
    "proximal",
    "supported",
    "guided",
    "carriedWidth",
    "advance",
    "wheel",
    "shaking",
    "span",
    "gap",
)

PROBS = (
    "possession",
    "finish",
    "pace",
    "outside",
    "inside",
    "back",
    "fore",
    "control",
    "gain",
    "wide",
    "crossing",
    "turn",
    "both",
    "board",
    "goalFrame",
    "stopped",
    "release",
    "shot",
    "proximal",
    "supported",
    "guided",
    "carriedWidth",
)

T = 6


def at(k):
    return FIELDS.index(k)


@torch.no_grad()
def features(history, phi, u, intent, forecasts, return_predictions=False):
    n, k = u.shape[:2]
    if (
        history.shape != (n, phrase.STEPS, 108)
        or phi.shape != (n, 2)
        or intent.shape != (n, len(phrase.TAGS) + 7)
        or (len(forecasts) != 2)
    ):
        raise ValueError("Need measured history and two fixed contact forecasts")
    current = history[:, -1]
    initial, intervals, basis = response.inputs(current, phi, u)
    estimates = torch.stack([m(initial, intervals, basis) for m in forecasts])
    scale = current.new_tensor(response.SCALE)
    forecast = estimates.mean(0) / scale
    doubt = (estimates[0] - estimates[1]).abs() / scale
    relative = forecast - forecast[:, :1]
    delta = u[:, :, :4, 5:8] - u[:, :1, :4, 5:8]
    recent = history[:, :, :43]
    memory = torch.cat(
        [recent, 3.6 * torch.diff(recent, dim=1, prepend=recent[:, :1]), history[:, :, 46:57]], 2
    )
    base = torch.cat([initial, intent], 1)
    raw = u[:, :, :4, 5:8] / u.new_tensor([4.0, 55.0, 78.0])
    diff = delta / u.new_tensor([1.0, 4.0, 7.0])
    static = torch.cat([base[:, None].expand(-1, k, -1), raw.flatten(2), diff.flatten(2)], 2)
    steps = torch.cat(
        [
            intervals,
            intervals[..., :21] - intervals[:, :1, :, :21],
            forecast,
            relative,
            doubt,
            basis[..., :5],
        ],
        3,
    )
    features = tuple((v.clamp(-15.0, 15.0) for v in (memory, static, steps)))
    if return_predictions:
        return (features, estimates)
    return features


@dataclass
class Config:
    past: int
    position: int
    interval: int
    width: int = 80
    layers: int = 2
    kind: str = "transformer"
    dropout: float = 0.07


class After(nn.Module):
    def raw(self, h, s, p):

        def norm(v, key):
            return ((v - key[0]) / key[1]).clamp(-6.5, 6.5)

        n, k = s.shape[:2]
        last = self.past(self.before(norm(h, self.motion)))[1][0]
        prev = last[:, None].expand(-1, k, -1).flatten(0, 1)
        state = self.position(norm(s, self.state)).flatten(0, 1)
        x = self.plan(norm(p, self.future)).flatten(0, 1)
        seq = torch.cat([prev[:, None], state[:, None], x], 1) + self.sequence
        if self.cfg.kind == "transformer":
            y = self.net(seq)
        elif self.cfg.kind == "recurrent":
            y = self.net(seq)[0]
        else:
            y = seq + self.net(seq.flatten(1)).reshape_as(seq)
        trace = y[:, 2:]
        aggregate = torch.cat([state, y[:, 0], y[:, 1], trace.mean(1), trace.amax(1)], 1)
        aux = self.support(torch.cat([x, trace], 2)).reshape(n, k, T, -1)
        return (self.predict(aggregate).reshape(n, k, -1), aux)

    def decode(self, out):
        q = len(PROBS)
        return torch.cat([out[..., :q].sigmoid(), out[..., q:] * self.unit + self.bias], -1)

    def forward(self, h, s, p):
        return self.decode(self.raw(h, s, p)[0])
