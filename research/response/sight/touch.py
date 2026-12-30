"""Causal contact readout from visible motion. No simulator channels at play time."""

from . import weights
from ..release import Aligned
import numpy as np

WINDOW = 8


def describe(x, prev, have):
    # x in the skater's hand-relative axes. Bring the old puck into
    # today's frame before asking how it accelerated through contact.
    px, pz, ph, bx, bz, bh, ux, uz, vy, sx, sz, rx, rz, spin, wall = np.moveaxis(x[..., :15], -1, 0)
    old_x = prev[..., 6] + prev[..., 11]
    old_z = prev[..., 7] + prev[..., 12]
    sn = spin / 30.0
    cs = np.sqrt(np.maximum(0.0, 1.0 - sn * sn))
    delta_x = (ux + rx - (cs * old_x - sn * old_z)) * have
    delta_z = (uz + rz - (cs * old_z + sn * old_x)) * have
    delta_y = (vy - prev[..., 8]) * have
    xg, zg, hg = px - bx, pz - bz, ph - bh
    gap = np.sqrt(xg * xg + zg * zg + hg * hg)
    slip = np.hypot(ux, uz)
    rel = np.hypot(ux - sx, uz - sz)
    acceleration = np.hypot(delta_x, delta_z)
    tan = (xg * (uz - sz) - zg * (ux - sx)) / np.maximum(0.07, gap)
    radial = (xg * (ux - sx) + zg * (uz - sz)) / np.maximum(0.07, gap)
    return np.stack(
        [
            xg,
            zg,
            hg,
            gap,
            px,
            pz,
            ph,
            bh,
            ux,
            uz,
            vy,
            sx,
            sz,
            delta_x,
            delta_z,
            delta_y,
            np.log1p(20 * acceleration),
            np.log1p(10 * np.abs(delta_y)),
            slip,
            rel,
            tan,
            radial,
            spin,
            wall,
            have,
        ],
        -1,
    ).astype("f")


def pressure(a):
    # Nearest opponent as supplied by the sandbox, including its delay.
    d, body, near, speed = np.moveaxis(a, -1, 0)
    freq = np.clip((6.0 - d) / 3.0, 0, 1)
    return np.stack(
        [
            np.maximum(0.0, 4.0 - d),
            np.maximum(0.0, 5.0 - body),
            np.maximum(0.0, 6.0 - near),
            freq * speed / 6.0,
        ],
        axis=-1,
    ).astype("f")


def inputs(o, last_heading):
    h = o[10]
    spin = (
        0.0
        if last_heading is None
        else np.clip(30 * (last_heading[0] * o[14] - last_heading[1] * o[13]), -5.8, 5.8)
    )
    return np.array(
        [
            h * o[15],
            o[16],
            o[18],
            h * o[24],
            o[25],
            o[26],
            h * (o[19] - o[3]),
            o[20] - o[4],
            o[21],
            h * (o[27] - o[3]),
            o[28] - o[4],
            h * o[3],
            o[4],
            h * spin,
            min(6.0, o[36]),
        ],
        "f",
    )


class Touch:
    def __init__(self, path, refit=False):
        f = weights(path, "touch2.npz", refit)
        self.mu, self.scale = f["mu"], f["scale"]
        self.layers = [(f[f"w{k}"], f[f"b{k}"]) for k in range(4)]
        self.reset()

    def reset(self):
        self.prev = self.heading = None
        self.history = np.zeros((WINDOW, len(self.mu)), "f")

    def push(self, o):
        s = inputs(o, self.heading)
        a = describe(s, self.prev if self.prev is not None else s, float(self.prev is not None))
        a = np.r_[a, pressure(o[[88, 89, 82, 83]])]
        self.prev = s
        self.heading = o[13:15].copy()
        self.history[1:] = self.history[:-1]
        self.history[0] = np.clip((a - self.mu) / self.scale, -6.0, 6.0)
        h = self.history.ravel()
        for k, (w, b) in enumerate(self.layers):
            h = h @ w + b
            if k < 3:
                h = h / (1 + np.exp(-np.clip(h, -30.0, 30.0)))
        return 1 / (1 + np.exp(-np.clip(h, -30.0, 30.0)))


class Pressure(Aligned):
    """Check current possession before trusting proximity or requesting a shot.

    Observations are private copies. No changes to the shared sensor model or
    the scorer. This controller selects a single skater at 30 Hz.
    """

    def __init__(self, controller, folder, refit=False):
        self.tactile = Touch(folder / "touch2.npz", refit)
        super().__init__(controller, folder, feedback=True)

    def clear(self):
        super().clear()
        self.tactile.reset()
        self.readings = []
        self.sense = np.zeros(6, "f")

    def update_carrier(self, estimate):
        """Optional input for the skating model, before selecting the next command."""

    def step(self, obs, roles):
        active = np.flatnonzero(roles)
        if len(active) != 1:
            raise ValueError("Expected exactly one skater")
        i = active[0]
        self.sense = self.tactile.push(obs[i])
        self.readings.append(self.sense)
        self.update_carrier(self.sense)
        view = obs.copy()
        view[i, 40] = float(obs[i, 40] and self.sense[0] >= 0.50)
        return super().step(view, roles)

    def consider(self, o, command):
        if not o[40] or self.sense[0] < 0.65 or self.sense[2] < 0.60:
            return None
        return super().consider(o, command)
