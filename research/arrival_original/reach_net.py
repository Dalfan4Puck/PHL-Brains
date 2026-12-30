"""Predict wrist targets from the incoming play, without the previous wrist command."""
import numpy as np


def features(obs):
    x = obs
    h = x[:, 10]
    # Reflect the lateral axis into a common hand. All inputs are in the standard 152 fields.
    vr, vf = x[:, 3] * h, x[:, 4]
    r, f = x[:, 15] * h, x[:, 16]
    dr, df = x[:, 19] * h - vr, x[:, 20] - vf
    low = x[:, 18]
    # The 43-column training slice ends with threat and nearest teammate's blade.
    threat, ally = x[:, -2:].T if x.shape[1] == 43 else x[:, 42:44].T
    w = x[:, 36]
    z = [vr / 6, vf / 7, x[:, 2] / 8, x[:, 6], x[:, 7], x[:, 8], x[:, 9],
         r / 3, f / 4, x[:, 17] / 5, low / .25, dr / 9, df / 9,
         x[:, 21] / 6, x[:, 22] / 14, x[:, 23] / 10, x[:, 37] * h, x[:, 38],
         np.exp(-w / 2), x[:, 39] / 8, np.exp(-threat / 3), np.exp(-ally / 3),
         x[:, 30] * h / np.maximum(x[:, 32], 1), x[:, 31] / np.maximum(x[:, 32], 1),
         np.exp(-x[:, 32] / 7), np.exp(-x[:, 35] / 7)]
    for t in (0., .10, .23, .39):
        a, b = r + t * dr, f + t * df
        d = np.maximum(.25, np.hypot(a + .5, b - .3))
        z.extend((a / 2, b / 2, (a + .5) / d, (b - .3) / d, d / 3))
    base = np.clip(np.stack(z, 1), -3, 3).astype(np.float32)
    # Blade position can tell us the pickup is over. Do not let it copy itself
    # as the answer to the quite different question of where to move the stick.
    extra = np.stack([x[:, 29] / 2, x[:, 40], np.exp(-x[:, 29]), np.exp(-x[:, 17] / 3)], 1)
    return base, np.column_stack([base, extra.clip(-3, 3)]).astype(np.float32)


def forward(x, weights, prefix):
    for i in range(3):
        x = x @ weights[f"{prefix}{i}w"] + weights[f"{prefix}{i}b"]
        if i < 2:
            x = x / (1 + np.exp(-x.clip(-40, 40)))
    return x


class Arrival:
    """A small learned head on a shared player. It has no access to the host."""
    def __init__(self, model, weights):
        self.model = model
        with np.load(weights, allow_pickle=False) as z:
            self.w = {k: z[k] for k in z}
        # The wrapped player already reset once when it was constructed.
        # Only Shift should call reset again, keeping the published RNG stream.
        self.blend = np.zeros((4, 1), dtype="f")

    def reset(self):
        self.model.reset()
        self.blend = np.zeros((4, 1), dtype="f")

    def step(self, obs, roles):
        moves = self.model.step(obs, roles)
        base, context = features(obs)
        strength = forward(context, self.w, "use")
        weight = 1 / (1 + np.exp(-strength.clip(-30, 30)))
        self.blend = (.4 * self.blend + .6 * weight) * (roles > 0)[:, None]
        aim = forward(base, self.w, "aim") * np.array([20., 45.], dtype="f") + [35, 10]
        aim[:, 1] *= obs[:, 10]
        # The same soft mixture for every skater. No scripted actions or intercept trigger.
        old = moves[:, 6:8]
        old += self.blend * (aim.clip([-25, -92.5], [80, 92.5]) - old)
        return moves
