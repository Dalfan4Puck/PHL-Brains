from __future__ import annotations

import torch

import phl_brains.ctu.roster.flight as flight


class Placement(flight.Forecast):
    def raw(self, observed, static, path):

        def scale(x, s):
            return ((x - s[0]) / s[1]).clamp(-6.0, 6.0)

        n, k = static.shape[:2]
        u = self.motion(scale(path, self.pathNorm)).flatten(0, 1)
        c = self.context(scale(static, self.staticNorm)).flatten(0, 1)
        h = self.human(self.past(scale(observed, self.pastNorm)) + self.earlier)[1][0]
        b = self.read(torch.cat([h[:, None].expand(-1, k, -1).flatten(0, 1), c], 1))
        seq = self.encoder(torch.cat([c[:, None], b[:, None], u], 1) + self.time)
        travel = seq[:, 2:]
        weights = self.impact(travel).squeeze(-1) + self.impact_bias
        local = (weights.softmax(-1)[..., None] * travel).sum(1)
        read = torch.cat([c, seq[:, 0], travel.mean(1), travel.amax(1), local], 1)
        y = self.out(read).reshape(n, k, -1)
        aux = self.aux(torch.cat([u, travel], -1)).reshape(n, k, flight.H, -1)
        split = len(flight.EVENTS) + len(flight.REAL)
        return (y[..., :split], aux, y[..., split:-2], y[..., -2:], weights.reshape(n, k, -1))

    def forward(self, observed, static, path):
        data, _, location, _, _ = self.raw(observed, static, path)
        n = len(flight.EVENTS)
        p = data[..., :n].sigmoid()
        q = data[..., n:] * self.units + self.bias
        on = (location.softmax(-1) * (self.centers.abs() <= 1.67)).sum(-1)
        extra = (location.softmax(-1) * (self.centers.abs() <= 2.12)).sum(-1)
        projected = p[..., flight.index("strike")] * on * (1.0 - 0.5 * p[..., flight.index("high")])
        p[..., 0] = 0.64 * p[..., 0] + 0.36 * projected
        p[..., flight.index("aimed")] = (
            0.56 * p[..., flight.index("aimed")] + 0.44 * p[..., flight.index("strike")] * extra
        )
        return torch.cat([p, q], -1)
