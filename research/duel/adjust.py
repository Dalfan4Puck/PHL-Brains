"""Choose a small change to the neural wrist request from the estimated value of the next touch."""

import numpy as np
import torch
from torch import nn
from research.mentor import student


# Gradual offsets to the existing request, in degrees, in a common hand.
# Use small angles as well as changes large enough to take the far side.
OPTIONS = np.array(
    [
        (0, 0),
        (4, 0),
        (-4, 0),
        (0, 6),
        (0, -6),
        (4, 6),
        (4, -6),
        (-4, 6),
        (-4, -6),
        (9, 0),
        (-9, 0),
        (0, 13),
        (0, -13),
        (8, 10),
        (8, -10),
        (-8, 10),
        (-8, -10),
    ],
    "f",
)


def features(a, o, prior, request):
    h = o[:, 10]
    f = student.flip(h)
    delta = (request[:, 5:] - prior[:, 5:]) * f
    wish = request[:, 6:] * f[:, 1:]
    tip = student.angles(o[:, 24:26] * f[:, :2])
    desired = student.angles(o[:, 15:17] * f[:, :2])
    more = []
    for t in (0.04, 0.09, 0.16, 0.26):
        shift = (o[:, 15:17] - o[:, 24:26] + (o[:, 19:21] - o[:, 27:29]) * t) * f[:, :2]
        yaw = np.deg2rad(wish[:, 1])
        tang = shift[:, 0] * np.cos(yaw) - shift[:, 1] * np.sin(yaw)
        radial = shift[:, 0] * np.sin(yaw) + shift[:, 1] * np.cos(yaw)
        puck = o[:, 15:17] + t * (o[:, 19:21] - o[:, 3:5])
        enemy = o[:, 86:88] + (t + 0.1) * o[:, 84:86] - o[:, 3:5] * t
        more.extend(
            [radial.clip(-1, 1), tang.clip(-1, 1), np.linalg.norm(puck - enemy, axis=1).clip(0, 5)]
        )
    return np.column_stack(
        [
            a,
            request[:, 0] * h,
            request[:, 1:5],
            request[:, 5:] * f,
            delta,
            (tip - wish).clip(-35, 35),
            (desired - wish).clip(-35, 35),
            (desired - tip).clip(-35, 35),
            *more,
        ]
    ).astype("f")


class Judge(nn.Module):
    def __init__(self, inputs, width=144):
        super().__init__()
        self.cfg = dict(inputs=inputs, width=width)
        self.layers = nn.Sequential(
            nn.Linear(inputs, width),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, len(OPTIONS) * 3),
        )

    def forward(self, x):
        return self.layers(x).chunk(3, dim=-1)


def read(f, meta):
    models = []
    for i, conf in enumerate(meta["nets"]):
        net = Judge(**conf)
        net.load_state_dict({k: torch.from_numpy(f[f"judge{i}." + k]) for k in net.state_dict()})
        models.append(net.eval())
    return Refine(models, f["wmu"], f["wsd"], meta)


def action(result, gain=1.0, sharp=1.0, penalty=0.04, threshold=0.015):
    value, favorable, pi = result
    # The learned action value and the ranking task vote. Abstaining is
    # one of the alternatives and is represented by zero displacement.
    vec = torch.as_tensor(OPTIONS, device=value.device)
    size = (vec / 10).square().sum(1)
    score = value + 0.12 * favorable.sigmoid() + 0.11 * pi.softmax(-1) - penalty * size
    score = score - score[:, :1]
    probs = torch.softmax(score * (sharp / 0.085), -1)
    confidence = ((score[:, 1:].amax(-1, keepdim=True) - threshold) / 0.21).clamp(0, 1)
    return gain * confidence * (probs @ vec) / 3


class Refine:
    def __init__(self, nets, mu, sd, meta):
        self.nets, self.mu, self.sd, self.meta = nets, mu, sd, meta

    def move(self, x, o, prior, request, belief, prob):
        inp = features(x, o, prior, request)
        y = torch.from_numpy(((inp - self.mu) / self.sd).clip(-6, 6))
        result = tuple(torch.stack(q).mean(0) for q in zip(*(m(y) for m in self.nets)))
        a = action(result, **self.meta["settings"]).numpy()
        # Weight the two skills by the inferred possession. They have
        # separate ablations, neither arm sees the true owner.
        atk = float(belief[0, 1])
        them = float(prob)
        risk = float(belief[0, 10])
        last = float(belief[0, 7])
        gain = self.meta["attack"] * atk * min(1.0, risk * 2.8 + last * 0.76)
        gain += self.meta["chase"] * min(1.0, them + (1.0 - atk) * (risk + last) * 0.36)
        return a * min(gain, 1.6)
