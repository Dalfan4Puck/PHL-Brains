from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from phl_brains.ctu.roster.actions import discretize

D = 14

LENGTH = 12


@dataclass
class MotionConfig:
    width: int = 128
    depth: int = 3
    heads: int = 4
    dropout: float = 0.105
    hidden: int = 384
    blocks: int = 4
    method: str = "kinetic"


class Layer(nn.Module):
    def forward(self, x, c):
        u, v = self.gate(c).chunk(2, 1)
        h = self.norm(x) * (1.0 + u) + v
        return x + self.output(F.silu(self.lift(h)))


class Field(nn.Module):
    def forward(self, c, z, t):
        a = t * self.frequency
        h = self.condition(torch.cat([c, torch.sin(a), torch.cos(a)], 1))
        x = self.embed(z.flatten(1))
        for layer in self.layers:
            x = layer(x, h)
        return (self.out(x) + self.short(h)).float().view(-1, LENGTH, D)


class Motion(nn.Module):
    def condition(self, x, o):
        a = self.sensor.encode(x, o)
        h = self.context(torch.cat(a, 1))
        z = self.center(h).float().reshape(-1, LENGTH, D)
        return (h, z, a)

    def integrate(self, h, z, noise, steps):
        v = noise
        for i in range(steps):
            t = torch.full_like(v[:, 0, :1], float(i) / steps)
            v = v + self.field(h, v, t) / steps
        return z + self.scale.action_space(v).float()

    def forward(self, x, o, noise, steps=8):
        h, z, _ = self.condition(x, o)
        delta = self.integrate(h, z, noise, steps)
        return discretize(self.scale.decode(delta, x))

    @torch.no_grad()
    def plans(self, x, o, noise, steps=8):
        h, z, a = self.condition(x, o)
        n = noise.shape[1]
        h = h.repeat_interleave(n, 0)
        motion = self.integrate(h, z.repeat_interleave(n, 0), noise.flatten(0, 1), steps)
        base = self.scale.base(x)
        plan = base[:, None] + motion.reshape(-1, n, LENGTH, D) * self.scale.scale
        return (discretize(base + z * self.scale.scale), discretize(plan), self.sensor.decode(x, *a))
