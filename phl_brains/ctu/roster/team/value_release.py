from __future__ import annotations

import numpy as np
import torch

import phl_brains.ctu.roster.team.value_fit as fit
import phl_brains.ctu.roster.team.value_inputs as vi
import phl_brains.ctu.roster.team.value_nets as nets
from phl_brains.ctu.roster.data import flat, length

POINTS = np.array(
    [
        [-0.11034424602985382, -0.8565477728843689, -1.2131342887878418],
        [-0.11034424602985382, -0.8565477728843689, 1.2131342887878418],
        [-0.11034424602985382, 0.8565477728843689, -1.2131342887878418],
        [-0.11034424602985382, 0.8565477728843689, 1.2131342887878418],
        [0.11034424602985382, -0.8565477728843689, -1.2131342887878418],
        [0.11034424602985382, -0.8565477728843689, 1.2131342887878418],
        [0.11034424602985382, 0.8565477728843689, -1.2131342887878418],
        [0.11034424602985382, 0.8565477728843689, 1.2131342887878418],
        [-0.33603039383888245, -1.8261768817901611, -0.5784600973129272],
        [-0.33603039383888245, -1.8261768817901611, 0.5784600973129272],
        [-0.33603039383888245, 1.8261768817901611, -0.5784600973129272],
        [-0.33603039383888245, 1.8261768817901611, 0.5784600973129272],
        [0.33603039383888245, -1.8261768817901611, -0.5784600973129272],
        [0.33603039383888245, -1.8261768817901611, 0.5784600973129272],
        [0.33603039383888245, 1.8261768817901611, -0.5784600973129272],
        [0.33603039383888245, 1.8261768817901611, 0.5784600973129272],
        [-0.5784600973129272, -0.33603039383888245, -1.8261768817901611],
        [-0.5784600973129272, -0.33603039383888245, 1.8261768817901611],
        [-0.5784600973129272, 0.33603039383888245, -1.8261768817901611],
        [-0.5784600973129272, 0.33603039383888245, 1.8261768817901611],
        [0.5784600973129272, -0.33603039383888245, -1.8261768817901611],
        [0.5784600973129272, -0.33603039383888245, 1.8261768817901611],
        [0.5784600973129272, 0.33603039383888245, -1.8261768817901611],
        [0.5784600973129272, 0.33603039383888245, 1.8261768817901611],
        [-0.8565477728843689, -1.2131342887878418, -0.11034424602985382],
        [-0.8565477728843689, -1.2131342887878418, 0.11034424602985382],
        [-0.8565477728843689, 1.2131342887878418, -0.11034424602985382],
        [-0.8565477728843689, 1.2131342887878418, 0.11034424602985382],
        [0.8565477728843689, -1.2131342887878418, -0.11034424602985382],
        [0.8565477728843689, -1.2131342887878418, 0.11034424602985382],
        [0.8565477728843689, 1.2131342887878418, -0.11034424602985382],
        [0.8565477728843689, 1.2131342887878418, 0.11034424602985382],
        [-1.2131342887878418, -0.5784600973129272, -0.8565477728843689],
        [-1.2131342887878418, -0.5784600973129272, 0.8565477728843689],
        [-1.2131342887878418, 0.5784600973129272, -0.8565477728843689],
        [-1.2131342887878418, 0.5784600973129272, 0.8565477728843689],
        [1.2131342887878418, -0.5784600973129272, -0.8565477728843689],
        [1.2131342887878418, -0.5784600973129272, 0.8565477728843689],
        [1.2131342887878418, 0.5784600973129272, -0.8565477728843689],
        [1.2131342887878418, 0.5784600973129272, 0.8565477728843689],
        [-1.8261768817901611, -0.11034424602985382, -0.33603039383888245],
        [-1.8261768817901611, -0.11034424602985382, 0.33603039383888245],
        [-1.8261768817901611, 0.11034424602985382, -0.33603039383888245],
        [-1.8261768817901611, 0.11034424602985382, 0.33603039383888245],
        [1.8261768817901611, -0.11034424602985382, -0.33603039383888245],
        [1.8261768817901611, -0.11034424602985382, 0.33603039383888245],
        [1.8261768817901611, 0.11034424602985382, -0.33603039383888245],
        [1.8261768817901611, 0.11034424602985382, 0.33603039383888245],
    ],
    dtype="<f4",
)


def logistic(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35.0, 35.0)))


@torch.inference_mode()
def probabilities(model, origin, velocity, side, scene, actor, age, delay):
    models, transform = model
    x, details = vi.flight(origin, velocity, side, scene, actor, age, delay)
    logits = torch.stack([m(torch.from_numpy(x)) for m in models]).mean(0)
    (calibrated,) = fit.adjusted([logits], transform)
    p = nets.Launch.probabilities(calibrated).numpy()
    ok = details["reachable"]
    valid = (
        logistic((vi.X_CLEAR - abs(details["x"])) / 0.12)
        * logistic((vi.Y_CLEAR - details["y"]) / 0.095)
        * ok
    )
    clear = 1.0 - p[:, 2]
    no_keeper = ~details["has"]
    p[no_keeper, 0] = (valid * clear)[no_keeper]
    p[no_keeper, 1] = p[no_keeper, 0]
    p[no_keeper, 3] = 0.0
    p[~ok, :2] = 0.0
    details["onNet"] = valid
    return (p, details)


def offers(model, rows, side, scene, actor, age):
    """Use these same batched features for learning and live decisions.

    rows are tactics.Shot.record arrays, with each actor's delayed scene.
    The raw release predictor's success chance stays separate from the
    conditional chance of scoring a particular realized launch.
    """
    rows = np.asarray(rows, dtype="f")
    side = np.asarray(side, dtype="f")
    age = np.broadcast_to(np.asarray(age, dtype="f"), (len(rows),))
    delay = rows[:, 1]
    velocity, origin, spread = (rows[:, 2:5], rows[:, 5:8], rows[:, 8:11])
    offsets_ = POINTS if np.any(spread > 0.0) else np.zeros((1, 3), "f")
    n = len(offsets_)
    sample = (velocity[:, None] + spread[:, None] * offsets_[None]).reshape(-1, 3)

    def repeat(a):
        return np.repeat(a, n, axis=0)

    p, extra = probabilities(
        model,
        repeat(origin),
        sample,
        repeat(side),
        repeat(scene),
        repeat(actor),
        repeat(age),
        repeat(delay),
    )
    y = p.reshape(len(rows), n, -1).mean(1)
    extra = {k: np.asarray(v, dtype="f").reshape(-1, n).mean(1) for k, v in extra.items()}
    nominal, geom = vi.flight(origin, velocity, side, scene, actor, age, delay)
    velocity_error = length(spread)
    angular = velocity_error / length(velocity).clip(1.0)
    return dict(
        conditional=y,
        shotValue=rows[:, 0] * y[:, 0],
        onNet=extra["onNet"],
        clear=extra["clearance"],
        reachable=extra["reachable"],
        nominal=nominal,
        x=geom["x"],
        height=geom["y"],
        eta=geom["eta"],
        uncertainty=angular,
        speed=length(flat(velocity)),
    )
