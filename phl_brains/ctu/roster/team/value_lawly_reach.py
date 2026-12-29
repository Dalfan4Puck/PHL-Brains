from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

import phl_brains.ctu.roster.team.guard as guard
import phl_brains.ctu.roster.team.train_guard as train_guard
import phl_brains.ctu.roster.team.value_lawly_cover as original

LEFT = 7

M = 65

MOVES = (7, 8, 13)

PRIOR = 0.48

RIGHT = 8

RISK = 0.65

STAY = 13

TIMES = np.array(
    [
        0.0,
        0.019999999552965164,
        0.03999999910593033,
        0.05999999865889549,
        0.07999999821186066,
        0.09999999403953552,
        0.11999999731779099,
        0.14000000059604645,
        0.1599999964237213,
        0.17999999225139618,
        0.19999998807907104,
        0.2199999988079071,
        0.23999999463558197,
        0.25999999046325684,
        0.2800000011920929,
        0.29999998211860657,
        0.3199999928474426,
        0.3400000035762787,
        0.35999998450279236,
        0.3799999952316284,
        0.3999999761581421,
        0.41999998688697815,
        0.4399999976158142,
        0.4599999785423279,
        0.47999998927116394,
        0.5,
        0.5199999809265137,
        0.5399999618530273,
        0.5600000023841858,
        0.5799999833106995,
        0.5999999642372131,
        0.6200000047683716,
        0.6399999856948853,
        0.6599999666213989,
        0.6800000071525574,
        0.699999988079071,
        0.7199999690055847,
        0.7400000095367432,
        0.7599999904632568,
        0.7799999713897705,
        0.7999999523162842,
        0.8199999928474426,
        0.8399999737739563,
        0.85999995470047,
    ],
    dtype="<f4",
)


def mirror(x):
    return train_guard.mirror(torch.from_numpy(x)).numpy()


def orient(x):
    """Treat each direction as a rightward action on a canonical rink."""
    return np.concatenate((mirror(x), x))


def local(x, a):
    forward = x[:, [22, 23]]
    right = forward[:, ::-1] * np.array([1.0, -1.0], "f")
    axes = np.stack((right, forward), 1)
    return np.einsum("nij,n...j->n...i", axes, a)


def basis(x):
    vel = local(x, x[:, [20, 21]])
    dx, dz = vel.T
    down = x[:, 27]
    return np.column_stack(
        (
            np.ones_like(dx),
            dx,
            dz,
            np.abs(dx),
            np.abs(dz),
            x[:, 24],
            x[:, 25] - 0.5,
            down,
            dx * down,
            dz * down,
            x[:, 28],
            x[:, 26],
        )
    ).astype("f")


def approach(x, trajectory):
    """Expected puck offset from goalie along the blade plane and in front."""
    gap = local(x, x[:, [9, 10]] * np.array([7.0, 9.0], "f"))
    pace = local(x, x[:, [3, 4]] * 20.0)
    track = gap[:, None, :] + pace[:, None, :] * (-np.expm1(-0.3 * TIMES) / 0.3)[None, :, None]
    offset = track - trajectory
    side = offset[:, :, 0]
    front = offset[:, :, 1]
    row = np.arange(len(x))

    def crossing(dist):
        j = np.argmin(np.abs(front - dist), axis=1)
        return (side[row, j], j)

    intercept, first = crossing(0.1)
    blade, last = crossing(0.95)
    norm = np.hypot(side, front)
    close = norm.argmin(1)
    displacement = trajectory[row, first, 0]
    far = trajectory[row, first, 1]
    return (
        np.column_stack(
            (
                intercept,
                np.abs(intercept),
                blade,
                np.abs(blade),
                TIMES[first],
                norm[row, close],
                side[row, close],
                TIMES[close],
                displacement,
                far,
            )
        )
        .clip(-5.0, 5.0)
        .astype("f")
    )


def expand(x, prior, table):
    paired = orient(x)
    approach_path = np.einsum("nb,ktbd->nktd", basis(paired), table)
    summaries = [approach(paired, approach_path[:, j]) for j in range(2)]
    p = np.concatenate((prior[:, :, original.REVERSE], prior), 0)
    p_scope = p[:, :, [STAY, RIGHT, LEFT, guard.HOLD]].reshape(len(p), -1)
    state = np.column_stack([paired, p_scope, *summaries])
    if state.shape != (len(p), M) or not np.isfinite(state).all():
        raise ValueError("Invalid goalie projection")
    return (torch.from_numpy(state), torch.from_numpy(p[:, :, [STAY, RIGHT]].copy()))


class Pair(nn.Module):
    """Shared left/right proposal, with an explicit comparator on the same pose."""

    def forward(self, z, prior):
        return self.net(z).reshape(-1, 2, 2) + PRIOR * original.logits(prior)


@torch.inference_mode()
def advantage(models, x, base, table):
    pair, conditional = expand(x, base, table)
    scores = torch.stack([m(pair, conditional).sigmoid() for m in models]).numpy()
    q = scores[:, : len(x), 0]
    r = scores[:, len(x) :, 0]
    before = 0.5 * (q[:, :, 0] + r[:, :, 0])
    after = np.stack((q[:, :, 1], r[:, :, 1]), 2)
    delta = before[:, :, None] - after
    return (delta.mean(0) - RISK * delta.std(0), np.concatenate((after, before[:, :, None]), 2))


def selected(adjusted, margin):
    move = np.take(np.array(MOVES[:2]), adjusted.argmax(1))
    move[adjusted.max(1) <= margin] = STAY
    return move


class Reader:
    @torch.inference_mode()
    def propose(self, frame, k, incumbent):
        if not original.support(frame.f, frame.b[k]):
            return None
        x = original.initial(frame, k)[None]
        base = original.prior(incumbent, torch.from_numpy(x)).numpy()
        merit, risks = advantage(self.models, x, base, self.table)
        i = int(selected(merit, self.margin)[0])
        return dict(
            action=i,
            name=original.LABELS[i],
            original=bool(i == STAY),
            merit=float(0.0 if i == STAY else merit.max()),
            risk=risks[:, 0].mean(0),
            sigma=risks[:, 0].std(0),
            order=MOVES,
        )
