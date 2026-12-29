from __future__ import annotations

import torch

N = 13

OPPOSITE = (0, 3, 7, 9, 13, 14, 18, 20, 22, 24, 31, 32, 35, 36)

SWAP = (0, 1, 3, 2, 4, 6, 5, 8, 7, 10, 9, 12, 11)


def mirror(x):
    v = x.clone()
    v[:, OPPOSITE] *= -1
    v[:, [29, 30]] = v[:, [30, 29]]
    return v


@torch.no_grad()
def forecast(nets, x):
    combined = torch.cat((x, mirror(x)))
    scores = torch.stack([m(combined).sigmoid() for m in nets]).mean(0)
    yes, no = scores.chunk(2)
    return 0.5 * (yes + no[:, [*SWAP, *[i + N for i in SWAP], 2 * N]])
