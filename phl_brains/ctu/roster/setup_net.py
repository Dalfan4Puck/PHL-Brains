from __future__ import annotations

import torch
import torch.nn.functional as F

import phl_brains.ctu.roster.response as response

EVENTS = (
    "sooner",
    "early",
    "shotRequest",
    "swing",
    "release",
    "aimed",
    "hard",
    "fromEight",
    "away",
    "lowCentre",
    "goal",
    "touch",
    "held",
    "support",
    "pace",
    "wall",
    "post",
    "stopped",
    "firstControl",
    "firstTouch",
    "earlyAim",
)

N = 21


def ix(k):
    return EVENTS.index(k)


def context(history, phi, suggestions, intent, state, forecast):
    n = len(phi)
    if (
        history.shape != (n, 13, 108)
        or suggestions.shape != (n, 2, 12, 8)
        or phi.shape != (n, 2)
        or (intent.shape != (n, 19))
        or (state.shape != (n, 19))
        or (forecast.shape != (n, 2, 2, 6, 21))
        or torch.any(suggestions[:, 0, :, :5] != suggestions[:, 1, :, :5])
    ):
        raise ValueError("Need a matched pre-shot comparison")
    h = history[:, -1]
    steps = suggestions[:, :, :4]
    measured = steps / steps.new_tensor([1.0, 1.0, 1.0, 1.0, 1.0, 4.0, 50.0, 75.0])
    delta = (steps[:, :, :, 5:] - steps[:, :1, :, 5:]) / steps.new_tensor([1.0, 4.0, 8.0])
    turns = torch.diff(steps[:, :, :, 6:8], dim=2, prepend=phi[:, None, None].expand(-1, 2, -1, -1))
    observed = torch.cat([history[:, ::3, :43], history[:, ::3, 46:63]], 2)
    prior = torch.cat([observed, torch.diff(observed, dim=1, prepend=observed[:, :1])], 2)
    common = torch.cat(
        [
            h,
            phi / 65.0,
            intent,
            state[:, 10:15],
            state[:, 15:17].clamp(0.0, 1.0),
            (state[:, 15:16] > 0).float(),
            torch.log1p(100.0 * state[:, :11].clamp_min(0.0)),
            F.one_hot(state[:, 18].long(), 15).float(),
        ],
        1,
    )
    p = torch.cat(
        [common[:, None].expand(-1, 2, -1), measured.flatten(2), delta.flatten(2), turns.flatten(2) / 10.0],
        2,
    )
    f = forecast / forecast.new_tensor(response.SCALE)
    mean = f.mean(1)
    path = torch.cat([mean, f[:, 0] - f[:, 1], mean - mean[:, :1]], 3)
    out = (prior, p, path)
    if any((not torch.isfinite(v).all() for v in out)):
        raise ValueError("Nonfinite proposal features")
    return tuple((v.clamp(-12.0, 12.0) for v in out))


def incoming(entry):
    return context(
        *(
            torch.as_tensor(getattr(entry, name))[None]
            for name in ("history", "phi", "suggestions", "intent", "state", "forecast")
        )
    )


@torch.inference_mode()
def predict(nets, entry):
    values = incoming(entry)
    out = torch.stack([m(*values)[0] for m in nets])
    if not torch.isfinite(out).all():
        raise ValueError("Invalid setup forecast")
    return out
