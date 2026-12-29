from __future__ import annotations

import torch


def adjusted(logits, transform):
    return [z * a + b for z, (a, b) in zip(logits, transform)]


def average(parts):
    return [torch.stack(z).mean(0) for z in zip(*parts)]
