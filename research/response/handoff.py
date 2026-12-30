"""An optional, learned handoff from the catch planner to the neural carrier.

The network sees one current proposal, the last applied wrist and local motion.
Prediction 6 measures a half-second proximity spell at 30 Hz. A high score
cannot prove that a physical touch has occurred. In the 1v1 study the primary
player still loses some good pickups. Keep this experimental.
"""

import io
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import team
from .course import Cover
from .incoming import InPlay, Receive
from .motion import from_eye
from .together import Join

WEIGHT = ("keep1.npz", 578086, "0ace3207adc28ec7484e416206b50a309f11d2599d6db8a43fcb62da91a42e23")
DIMS = (86, 128, 128, 80, 10)


def load(folder, *, custom=None):
    """Require exact public weights unless a local refit was explicitly requested."""
    name, size, key = WEIGHT
    file = Path(folder) / name if custom is None else Path(custom)
    if file.stat().st_size > 2000000:
        raise ValueError("Expected a small four-network ensemble")
    data = file.read_bytes()
    if custom is None and (len(data) != size or sha256(data).hexdigest() != key):
        raise ValueError("Unexpected keep1.npz, get the weights from handoff-1")
    expected = {"mean": (86,), "std": (86,)}
    for n, (a, b) in enumerate(zip(DIMS[:-1], DIMS[1:], strict=True)):
        expected[f"w{n}"] = (4, b, a)
        expected[f"b{n}"] = (4, b)
    with np.load(io.BytesIO(data), allow_pickle=False) as f:
        if sorted(f.files) != sorted(expected):
            raise ValueError("Different carry model")
        net = {k: f[k] for k in expected}
    for k, v in net.items():
        if v.dtype != np.float32 or v.shape != expected[k] or not np.isfinite(v).all():
            raise ValueError("Bad carry tensor " + k)
    if np.any(net["std"] <= 0.0):
        raise ValueError("Empty feature scale")
    return net


def actions(x, p, cmd, old, hand, spin, dh):
    """Features in the local stick hand frame. Columns 5-7 are the wrist controls."""

    def mirror(a):
        return a * np.column_stack((hand, np.ones((len(hand), 4)), hand, np.ones(len(hand)), hand))

    u = mirror(cmd)
    before = mirror(old)
    use = u[:, 5:]
    last = before[:, 5:]
    delta = use - last
    angle = np.deg2rad(use[:, 1])
    yaw = np.deg2rad(use[:, 2])
    projected = np.column_stack(
        (
            -0.50 + 2.49 * np.cos(angle) * np.sin(yaw),
            0.30 + 2.49 * np.cos(angle) * np.cos(yaw),
            np.maximum(0.028, 1.35 - 2.49 * np.sin(angle)),
        )
    )
    a = x[:, :2]
    b = x[:, 2:4]
    travel = x[:, 23:25]
    rel = x[:, 18:20]
    raised = projected[:, 2]
    return np.column_stack(
        [
            x,
            p,
            u,
            last,
            delta,
            abs(delta),
            projected,
            projected[:, :2] - a,
            projected[:, :2] - b,
            projected[:, :2] - a - 0.10 * travel,
            dh,
            np.sum(rel * travel, axis=1),
            np.sum(rel * x[:, 27:29], axis=1),
            np.linalg.norm(projected[:, :2] - a, axis=1),
            spin * rel[:, 0],
            spin * rel[:, 1],
            rel[:, 0] * delta[:, 2],
            x[:, 23] * delta[:, 2],
            raised * np.abs(delta[:, 2]),
        ]
    ).astype("f")


def estimate(net, x):
    z = ((x - net["mean"]) / net["std"]).clip(-4.5, 4.5)
    for l in range(4):
        z = z @ net[f"w{l}"].transpose(0, 2, 1) + net[f"b{l}"][:, None]
        if l < 3:
            z = z / (1.0 + np.exp(-z.clip(-32, 32)))
    p = 1.0 / (1.0 + np.exp(-z[:, 0].clip(-32, 32)))
    return p.mean(0) - 0.25 * p.std(0)


def handoff(p, live):
    """Take or continue a carry, with separate thresholds to avoid chattering.
    Scores 5/6 are shorter/longer retention, 7 a takeover and 8 a held lateral transfer.
    """
    return bool(
        (p[6] > 0.72 or (p[5] > 0.88 and p[8] > 0.18) or (live and p[6] > 0.54 and p[5] > 0.68))
        and p[7] < 0.16
    )


class _Choice:
    def __init__(self, base, folder, net):
        self.net = net
        super().__init__(base, folder)

    def clear(self):
        super().clear()
        self.signals = []
        self.eligible = self.chosen = 0
        self.live = False
        self.in_stroke = False
        self.bh = None

    def step(self, obs, roles):
        o = obs[int(np.flatnonzero(roles)[0])]
        self.dh = 0.0 if self.bh is None else 30.0 * (o[26] - self.bh)
        self.bh = o[26]
        if not (o[40] and o[2] > 1.35) or self.in_stroke:
            self.live = False
        return super().step(obs, roles)

    def adjust(self, o, u):
        if self.firm < 7 or o[2] <= 1.35 or not o[40] or self.in_stroke or self.heading is None:
            self.live = False
            return super().adjust(o, u)
        h = o[10]
        spin = float(np.clip(30.0 * (self.heading[0] * o[14] - self.heading[1] * o[13]), -5.8, 5.8))
        candidate = self.base.own.copy()
        x = actions(
            from_eye(o, spin),
            o[[18, 21]][None],
            candidate[None],
            np.r_[np.zeros(5), self.prev][None],
            np.array([h]),
            np.array([spin * h]),
            np.array([self.dh]),
        )
        p = estimate(self.net, x)
        self.eligible += 1
        self.live = handoff(p, self.live)
        self.signals.append([p[6], p[5], p[8], int(self.live), p[7], o[0], o[29], o[2]])
        if self.live:
            self.chosen += 1
            u[5:8] = candidate[5:8]
            self.trace = None
            self.goal = None
            self.watch = 0
            self.pending = None
            return
        return super().adjust(o, u)


class _SaveOrder:
    def step(self, obs, roles):
        out = super().step(obs, roles)
        self.own = out[int(np.flatnonzero(roles)[0])].copy()
        return out


class _SoloOrder(_SaveOrder, Cover):
    pass


class _TeamOrder(_SaveOrder, team._Seat):
    pass


class Solo(_Choice, Receive):
    """Receive first. Share the wrist with Night 2 in settled carries."""


class Carrier(_Choice, Join):
    """Team's selected wrist. Keep the regular Read approach for this comparison."""


def solo(base, folder, net):
    return InPlay(Solo(_SoloOrder(base), folder, net), folder)


def team_factory(folder, brain, *, custom=None):
    """Use the shared inference of all skaters and one seat-local hand at a time.
    This does not change team.factory or the reference used in the public exam.
    """
    net = load(folder, custom=custom)
    base = team.training_factory(folder, brain)

    def make(seed=0):
        player = base(seed)
        hands = [InPlay(Carrier(_TeamOrder(), folder, net), folder) for _ in range(4)]
        return team.Team(player.actor, hands, name="Read with neural carries")

    return make
