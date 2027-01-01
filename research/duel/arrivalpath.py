"""Learn a controllable approach to loose pucks from displacement during successful pickups."""

import json
import numpy as np
import torch
from torch import nn

from . import catchup as travel, contrast, rally, spar, stridepath as paths

VERSION = "approach-line-1"
ROUTE_STEPS = 1450
SEED = 361921


def active(x):
    distance = x[..., -14] * 4
    return (x[..., 0] > 0.62) & (x[..., 29] < 1.35) & (distance > 2.7) & (distance < 10)


def boards(x):
    return active(x) & (x[..., 34] * 5 < 4)


def reward(outcome):
    # Positive floor keeps the two courses close if nobody wins it from this view.
    own = outcome[:, paths.FIELDS.index("own")]
    touch = outcome[:, paths.FIELDS.index("touched")]
    return 0.04 + 0.08 * touch + own.clamp(0, 0.4)


class Course(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(spar.INPUT, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(128, 96),
            nn.SiLU(),
            nn.Linear(96, 12),
        )

    def forward(self, z):
        return self.layers(z).reshape(-1, 2, 3, 2)


def advantage(predicted, guide, scale):
    """Compare moves at fixed times. Subtract the control to remove shared forecast error."""
    action = (predicted - predicted[:, :1]) / scale
    target = guide[:, 1] - guide[:, 0]
    cost = (action - target[:, None]).square().sum(-1)
    loss = (cost * cost.new_tensor([0.15, 0.35, 0.5])).sum(-1)
    return loss[:, :1] - loss


class Arrival(travel.Pursuit):
    def __init__(self):
        super().__init__()
        self.lanes = nn.ModuleList(Course() for _ in range(travel.TRIALS))

    def select(self, x):
        options = self.options[None].expand(len(x), -1, -1)
        z = self.inputs(x)
        _, actual, _ = self.forecast(x, options)
        payoff = torch.stack(
            [
                advantage(move, lane(z), self.scale[:, :2])
                for move, lane in zip(actual, self.lanes, strict=True)
            ]
        )
        conservative = payoff.mean(0) - 0.6 * payoff.std(0, unbiased=False)
        value, choice = conservative.max(-1)
        return torch.where(active(x) & (value > 0.012), choice, 0)

    def decide(self, x, allowed):
        out = x.new_zeros(1, contrast.COUNT)
        if not (allowed[0] and allowed[1] and bool(active(x)[0])):
            return out
        return out.scatter_(1, self.axis[self.select(x)][:, None], 1.0)


def restore(meta):
    if (
        meta.get("algorithm") != VERSION
        or meta.get("routeSteps") != ROUTE_STEPS
        or meta.get("routeSeed") != SEED
        or meta.get("seedFit") != travel.SEED
    ):
        raise ValueError("Unrecognized pickup weights")
    travel.restore(meta)
    return Arrival()


def policy():
    # Initialize the same four travel networks as for pursuit before creating any new layers.
    torch.manual_seed(travel.SEED)
    return Arrival()


def fit(net, data, device, updates):
    subset = active(data["x"])
    if not subset.any():
        raise ValueError("No pickup examples")
    x, _, game, truth, mask, y, _ = travel.view({k: q[subset] for k, q in data.items()}, device)
    target = ((truth[:, :, :2] - travel.coast(x)[:, :, :2]) / net.scale[:, :2]).clamp(-3, 3)
    z = net.inputs(x)
    w = reward(y)
    group, index = torch.unique(game, return_inverse=True)
    for j, network in enumerate(net.lanes):
        torch.manual_seed(SEED + 3023 * j)
        network.train()
        opt = torch.optim.AdamW(network.parameters(), lr=0.0022, weight_decay=0.1)
        freq = 0.20 + 0.80 * torch.empty(len(group), device=device).exponential_()[index]
        pick = torch.multinomial(freq, updates * 320, replacement=True)
        for i, rows in enumerate(pick.reshape(updates, 320)):
            if i == int(updates * 0.7):
                opt.param_groups[0]["lr"] = 0.00055
            ordinary, winning = network(z[rows]).unbind(1)
            loss = (ordinary - target[rows]).square() + (w[rows, None, None] / 0.10) * (
                winning - target[rows]
            ).square()
            error = (loss * mask[rows, :, None]).mean()
            opt.zero_grad(set_to_none=True)
            error.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 1.25)
            opt.step()
        print("route", j + 1, round(float(error.detach()), 5), flush=True)
    net.eval()


def qualifies(result):
    e = result["effect"]
    forecasts = result["forecast"]
    return (
        sum(forecasts["chosen"]) < sum(forecasts["blind"])
        and e["margin"]["supported"] >= 250
        and e["margin"]["corrected"] > 0
        and e["own"]["corrected"] > 0
        and e["loose"]["corrected"] <= 0
        and e["original"]["corrected"] >= 0
    )


def learn(a):
    data, later, cfg = travel.banks(a)
    net = policy().to(a.device)
    travel.fit(net, data, a.device, 10 if a.preview else travel.UPDATES)
    fit(net, data, a.device, 10 if a.preview else ROUTE_STEPS)
    answer, choice = travel.evaluate(net, later, a.device, condition=active)
    wall = (
        travel.evaluate(net, later, a.device, condition=boards)[0] if boards(later["x"]).any() else None
    )
    use = not a.preview and qualifies(answer)
    net.cpu()
    sample = torch.from_numpy(later["x"][active(later["x"])])
    with torch.inference_mode():
        actual = np.concatenate([net.select(rows).numpy() for rows in sample.split(768)])
    if not np.array_equal(actual, choice):
        raise ValueError("CPU decision changed")
    meta = dict(
        cfg[1]["config"],
        algorithm=VERSION,
        mode="feet",
        votes=travel.TRIALS,
        stepsFit=10 if a.preview else travel.UPDATES,
        seedFit=travel.SEED,
        routeSeed=SEED,
        routeSteps=10 if a.preview else ROUTE_STEPS,
        version=paths.VERSION,
        eligible=use,
    )
    with a.report.open("x", encoding="utf8") as f:
        json.dump(dict(sets=cfg, model=meta, result=answer, nearWall=wall), f, allow_nan=False, indent=2)
    for report in (answer, wall):
        if report:
            print("eligible", use, report["n"], report["recommendations"])
            for k in ("own", "margin", "loose", "original"):
                print(k, report["effect"][k])
    if use:
        rally.save(a.player, net, meta)


if __name__ == "__main__":
    learn(travel.arguments(__doc__))
