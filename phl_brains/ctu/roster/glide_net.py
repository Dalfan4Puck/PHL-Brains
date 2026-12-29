from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

import phl_brains.ctu.roster.ice as ice


@dataclass
class Config:
    width: int = 88
    memory: int = 32


class Skate(nn.Module):
    def run(self, x, u):
        if x.shape != (len(x), 9) or u.shape != (len(x), ice.STEPS, ice.BLOCK, 5):
            raise ValueError("Expected body state and a full plan")
        n = len(x)
        v = x[:, :2]
        omega = x[:, 2] * 3.0
        stamina = x[:, 3:4]
        prev = x[:, 4:9]
        hidden = x.new_zeros(n, self.config.memory)
        p = torch.zeros_like(v)
        theta = torch.zeros_like(omega)
        series = []
        charge = []
        active = []
        for j in range(ice.STEPS):
            cmd = u[:, j]
            flags = cmd[:, 0, 2:]
            speed = v.norm(dim=1, keepdim=True)
            speedFeatures = torch.cat([speed, (speed - 0.75).clamp_min(0.0)], 1)
            extra = torch.cat([speedFeatures, cmd[:, :1, 0] - prev[:, :1], flags[:, 1:2] - prev[:, 3:4]], 1)
            state = torch.cat([v, omega[:, None] / 3.0, stamina, prev, cmd.flatten(1), extra], 1)
            encoded = self.embed(state)
            if self.remember is not None:
                hidden = self.remember(encoded, hidden)
            prediction = self.step(torch.cat([encoded, hidden], 1))
            delta = prediction[:, :7] * self.scale
            w = (omega + delta[:, 2]).clamp(-6.0, 6.0)
            spin = (omega + w) * (0.5 * ice.DT) + delta[:, 3]
            new = v + delta[:, :2]
            displacement = (v + new) * (4.0 * ice.DT) + delta[:, 4:6]
            p = p + ice.turn(displacement, theta.cos(), theta.sin())
            theta = theta + spin
            v = ice.turn(new, spin.cos(), -spin.sin())
            omega = w
            stamina = (stamina + delta[:, 6:7]).clamp(0.0, 1.0)
            signal = prediction[:, 7:10]
            prev = torch.cat([cmd[:, -1, :2], signal.sigmoid()], 1)
            series.append(torch.cat([p, theta[:, None], v, omega[:, None]], 1))
            charge.append(stamina[:, 0])
            active.append(signal)
        return (torch.stack(series, 1), torch.stack(charge, 1), torch.stack(active, 1))

    def forward(self, x, u):
        return self.run(x, u)[0]
