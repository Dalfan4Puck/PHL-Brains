from __future__ import annotations

import torch


@torch.inference_mode()
def embedding(net, x, o):
    h, z, state = net.condition(x, o)
    raw = net.sensor.decode(x, *state)
    part = raw[:, 1:6, :9].flatten(1).clamp(-8.0, 8.0) * 0.25
    events = raw[:, 2:6, -8:].flatten(1).clamp(-9.0, 9.0) * 0.25
    return (torch.cat([h, x[:, -1], part, events], 1), net.scale.decode(z, x))
