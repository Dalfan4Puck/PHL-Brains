"""Learn a second skating and wrist proposal for plays with little recovery time."""

import torch
from . import teach, intercept


def late(d):
    o = d["o"]
    exposure, attack = intercept.label(o)
    urgent = exposure * (0.54 + 0.46 * attack)
    # Include some other orientations as negative examples for the learned gate.
    hands = intercept.clearing(o, d["spin"], d["previous"], d["future"])
    feet = torch.cat(
        [
            intercept.route(o[s], d["spin"][s], d["route"][s])
            for s in torch.arange(len(o), device=o.device).split(2688)
        ]
    )
    weight = d["weight"] * (0.26 + 0.89 * urgent + 0.53 * (o[:, 17] < 4.2))
    return d["x"], feet, torch.cat((hands, exposure[:, None], attack[:, None]), 1), weight


if __name__ == "__main__":
    a = teach.parser().parse_args()
    a.long = True
    teach.learn(a, late, info={"backcheck": True})
