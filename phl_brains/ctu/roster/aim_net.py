from __future__ import annotations

import torch

import phl_brains.ctu.roster.contact as contact
import phl_brains.ctu.roster.flight as flight

GRID = 15

LABELS = (
    "goal",
    "longGoal",
    "aimed",
    "strike",
    "released",
    "touch",
    "raised",
    "edge",
    "away",
    "lowCentre",
    "raisedEdge",
    "loft",
    "left",
    "right",
    "quick",
    "online",
    "width",
    "forward",
    "speed",
    "timing",
    "blade",
    "impact",
    "speedY",
    "depth",
    "origin",
)

N = 25

NE = 15

NX = 5

NY = 3

X = (-1.3, -0.68, 0.0, 0.68, 1.3)

Y = (0.12, 0.54, 1.12)


def ix(k):
    return LABELS.index(k)


@torch.no_grad()
def features(history, phi, u, eta, models, extends):
    if (
        extends.shape != u.shape[:2]
        or extends[:, 0].any()
        or (not extends[:, 1:].all())
        or torch.any(u[..., :5] != u[:, :1, :, :5])
        or torch.any(u[:, :, 8:] != u[:, :1, 8:])
    ):
        raise ValueError("Invalid shot branch")
    past, static, path = flight.features(history, phi, u, eta, models)
    motion = u[:, :, :8, 5:]
    offset = (motion - motion[:, :1]) / u.new_tensor([1.0, 12.0, 22.0])
    absolute = motion / u.new_tensor([4.0, 55.0, 78.0])
    commit = extends[..., None].float()
    tail = commit[:, :, None, :].expand(-1, -1, flight.H, -1)
    mask = tail * (u.new_tensor(contact.HOPS)[None, None, :, None] > 4)
    base = torch.cat([static, commit, offset.flatten(2), absolute[:, :, 4:].flatten(2)], -1)
    return (past, base.clamp(-12.0, 12.0), torch.cat([path, mask], -1))


class Aim(flight.Forecast):
    def forward(self, observed, static, path):
        raw = self.raw(observed, static, path)[0]
        return torch.cat(
            [raw[..., :NE].sigmoid(), raw[..., NE:N] * self.units + self.bias, raw[..., N:].softmax(-1)], -1
        )
