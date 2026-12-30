"""Same observable signals for both humans and bots. No input to the player."""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np

from phl_brains.ctu import geometry, tracking

HZ = 30
FREE = 10                    # Empty samples required before the crossing.
WINDOW = 15                  # Last sample on which a pickup may begin.
PROOF = 3                    # tracking.spells needs three clear observations.
SKATERS = (0, 1, 2, 3, 5, 6, 7, 8)


@dataclass
class Play:
    label: str
    group: str
    puck: np.ndarray         # t, xyz vxyz
    body: np.ndarray         # t, 10, 13  (as in research.replays)
    flags: np.ndarray        # t, 10, 7
    hand: np.ndarray         # 10
    roles: np.ndarray        # 10
    side: int = -1           # both for real games
    goal: int = 0
    touch: np.ndarray | None = None


def human(game):
    """Keep clock and lineup discontinuities out of the windows."""
    roles = np.array([1, 1, 2, 2, 3] * 2)
    for k, sl in enumerate(game.stretches()):
        yield Play(f"{game.id}/{k}", game.id, game.puck[sl], game.body[sl],
                   game.flag[sl], game.hand[k], roles, touch=game.touch[sl])


def recorded(folder):
    """Read only numeric frames and the lineup from an already unpacked public tape."""
    folder = Path(folder)
    r = json.loads((folder / "score.json").read_bytes())
    if r["format"] != "teamplay.research.v1":
        raise ValueError("Expected a teamplay recording")
    with np.load(folder / "tape.npz", allow_pickle=False) as z:
        f, b = z["f"], z["b"]
    if f.shape != (len(b), 12) or b.shape[1:] != (10, 48) or len(b) < 2:
        raise ValueError("Bad recording shape")
    hand = b[0, :, 1].copy()
    b = b[1:]
    active = b[..., :1] != 0
    body = np.concatenate((b[..., [4, 6, 11, 13]], geometry.body_axes(b)[1],
                           b[..., 17:18], *geometry.blade(b)), -1) * active
    flags = b[..., [19, 20, 21, 3, 36, 37, 35]] * active
    sides = {s // 5 for s in r["controlled"]}
    if len(sides) != 1 or not sides <= {0, 1}:
        raise ValueError("A candidate side is required")
    return Play(folder.name, r["start"], f[1:, 4:10], body, flags, hand,
                np.asarray(r["roles"]), sides.pop(), int(r["goal"]))


def norm(x):
    return np.linalg.norm(x, axis=-1)


def ownership(p, b, flag, roles):
    """Reproduce tracking.track, which reports totals but omits the owner series."""
    gap = norm(b[..., 7:10] - p[:, None, :3])
    gap[:, roles == 0] = np.inf
    slip = norm(b[..., 2:4] - p[:, None, [3, 5]])
    first, second = np.partition(gap, 1, axis=1)[:, :2].T
    i = gap.argmin(1)
    t = np.arange(len(p))
    ok = (np.isin(roles[i], [1, 2]) & (first < 0.88) & (second - first > 0.12)
          & (slip[t, i] < 8) & (flag[t, i, 3] < 0.5) & (p[:, 1] < 0.5))
    runs, owner = tracking.spells(np.where(ok, i, -1), gap)
    return owner, gap, runs


def approaches(play):
    """One row per skater crossing inwards, including missed attempts and moving passes.

    Distances to bodies are horizontal. A shot, a goalie save and a teammate's
    arrival do not give possession to the skater being followed. Entry at t is
    eligible with t-10:t loose. The outcome can begin at t through t+15 inclusive.
    """
    p, b = [np.rint(z.astype(float) * 1000) / 1000 for z in (play.puck, play.body)]
    if len(p) < FREE + WINDOW + PROOF:
        return
    owner, gap, runs = ownership(p, b, play.flags, play.roles)
    dist = norm(b[..., :2] - p[:, None, [0, 2]])
    dist[:, play.roles == 0] = np.inf
    busy = np.r_[0, np.cumsum(owner >= 0)]
    for i in SKATERS:
        if not play.roles[i]:
            continue
        rivals = slice(5, 10) if i < 5 else slice(0, 5)
        mates = [j for j in SKATERS if i != j and i // 5 == j // 5]
        entries = 1 + np.flatnonzero((dist[1:, i] <= 3) & (dist[:-1, i] > 3))
        for stamp in entries:
            t = int(stamp)
            if t < FREE or t + WINDOW + PROOF > len(p) or busy[t] != busy[t - FREE]:
                continue
            rival = dist[t, rivals].min()
            until = t + WINDOW + 1
            won = np.flatnonzero(owner[t:until] == i)
            close = np.flatnonzero(gap[t:until, i] < 0.50)
            x = b[t, i]
            delta = p[t, [0, 2]] - x[:2]
            right = x[[5, 4]] * [1, -1]
            speed = norm(p[t, [3, 5]])
            side = float(delta @ right) * play.hand[i]
            reach = b[t:until, i]
            d = p[t:until, [0, 2]] - reach[:, [7, 9]]
            across = (d * reach[:, [5, 4]] * [1, -1]).sum(-1)
            hold = next((end - a for a, end, j in runs if j == i and t <= a < until), 0)
            yield dict(play=play.label, group=play.group, slot=i, frame=t,
                       open=bool(rival >= 5), nearest=bool(dist[t, mates].min() >= dist[t, i]),
                       height=float(p[t, 1]), puck_speed=float(speed), speed=float(norm(x[2:4])),
                       ahead=float(delta @ x[4:6]), side=float(side),
                       closing=float((x[2:4] - p[t, [3, 5]]) @ delta / max(norm(delta), .001)),
                       wall=float(geometry.board(p[t:t + 1, [0, 2]])[0][0]),
                       rival=float(rival), blade_gap=float(gap[t, i]),
                       blade_y=float(x[8]), high_all=bool((reach[:, 8] > .15).all()),
                       across=float(abs(across[0])), across_5=float(abs(across[5])),
                       best_gap=float(gap[t:until, i].min()),
                       near=int(close[0]) if len(close) else None,
                       control=int(won[0]) if len(won) else None, held=int(hold))
