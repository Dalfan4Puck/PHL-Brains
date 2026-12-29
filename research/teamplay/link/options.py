"""Forecast human passing options, individual shooting, possession and pressure from observed geometry."""

from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from examples.release import _read

DIGEST = "e70dfee1945efc87bd880415e18af5b938fe8242812335eeddb750d18407f79c"
NAMES = (
    "current",
    "retained",
    "pass",
    "shot",
    "turnover",
    "rival",
    "teammate",
    "last",
    "quick_pass",
    "quick_shot",
    "on_target",
    "mate1",
    "mate2",
    "mate3",
)


def signature():
    shapes = {
        k: ("<f4", (n,)) for k, n in zip(("m", "s", "p", "t", "weight"), (86, 86, 31, 31, 14), strict=True)
    }
    for key, dims in [
        ("body", (86, 152, 96, 48)),
        ("teammate", (79, 96, 64, 24)),
        ("actor", (96, 128, 96, 11)),
        ("recipient", (120, 80, 48, 1)),
    ]:
        for i, (a, b) in enumerate(zip(dims[:-1], dims[1:], strict=True)):
            shapes[f"{key}.{2 * i}.weight"] = ("<f4", (b, a))
            shapes[f"{key}.{2 * i}.bias"] = ("<f4", (b,))
    return shapes


def load(path=None):
    """Read the shipped parameters, or a local numeric file made by the trainer."""
    file = Path(path) if path is not None else Path(__file__).with_name("options.npz")
    if not 0 < file.stat().st_size < 500_000:
        raise ValueError("Unexpected parameter file size")
    with ZipFile(file) as archive:
        if (
            len(archive.infolist()) != len(signature())
            or sum(i.file_size for i in archive.infolist()) > 400_000
        ):
            raise ValueError("Unexpected parameter archive")
    params = _read(file, DIGEST if path is None else sha256(file.read_bytes()).hexdigest(), signature())
    if any(np.any(params[k] <= 0) for k in ("s", "t", "weight")):
        raise ValueError("Invalid scaling")
    return params


def make(x):
    x = np.asarray(x, "f")
    n = len(x)
    if x.shape != (n, 152) or not np.isfinite(x).all():
        raise ValueError("Expected N by 152 finite observations")
    sign = x[:, 10]
    side = x[:, 13]
    front = x[:, 14]

    def distance(x):
        return np.sqrt((x * x).sum(-1))

    def dot(a, b):
        return (a * b).sum(-1)

    right = np.column_stack([front, -side])
    face = np.column_stack([side, front])
    stick = x[:, 24:26]
    puck = x[:, 15:17]
    velo = x[:, 3:5]
    v = x[:, 19:21]
    goal = x[:, 30:32]
    net = goal - puck
    gap = stick - puck

    def norm(a):
        return a / np.maximum(0.15, distance(a)[..., None])

    closing = x[:, 23]
    sp = distance(v - velo)
    players = x[:, 44:].reshape(n, 9, 12)
    mates = players[:, :3]
    rivals = players[:, 3:7]
    man = rivals[:, 0]
    goalie = players[:, 7]
    active = mates[:, :, 2] < 110

    def lng(p):
        return np.log1p(np.maximum(0.0, p))

    def forward(v):
        return dot(v, face)

    def bear(v):
        return v[:, 0] * sign

    context = [
        x[:, 2:11],
        abs(x[:, 11]),
        x[:, 12:15],
        bear(puck),
        puck[:, 1],
        x[:, 17:24],
        sp,
        closing,
        forward(v),
        forward(velo),
        bear(stick),
        stick[:, 1],
        *x[:, 26:30].T,
        bear(gap),
        gap[:, 1],
        np.clip(x[:, 32], 0, 25),
        x[:, 32] / 20,
        abs(dot(right, net)),
        abs(dot(right, norm(net))),
        dot(norm(net), norm(puck)),
        dot(norm(net), norm(v)),
        dot(norm(net), norm(velo)),
        dot(norm(net), norm(x[:, 27:29])),
        dot(norm(net), gap),
        dot(norm(goal), norm(gap)),
        x[:, 36:41],
        x[:, 41:43].clip(0, 15),
    ]
    for ob in (man, rivals[:, 1], goalie):
        shift = ob[:, :2] - puck
        delta = ob[:, 4:6] - v
        tail = ob[:, 6:8] - puck
        eta = (-dot(shift, delta) / (0.3 + dot(delta, delta))).clip(0.0, 0.7)
        context.extend(
            [
                ob[:, 0:3].clip(-18, 18),
                ob[:, 4:6],
                distance(tail).clip(0, 12),
                distance(shift).clip(0, 12),
                dot(norm(shift), norm(net)),
                forward(shift).clip(-20, 20),
                eta,
                distance(shift + delta * eta[:, None]).clip(0, 10),
            ]
        )
    context.extend([dot(right, goalie[:, :2] - goal).clip(-6, 6), distance(goalie[:, :2] - goal).clip(0, 12)])
    raw = np.column_stack(context).clip(-40, 85).astype("f")
    disk = puck[:, None]
    g = net[:, None]
    delta = mates[:, :, :2] - disk
    speed = mates[:, :, 4:6]
    to_net = goal[:, None] - mates[:, :, :2]
    blade = mates[:, :, 6:8] - disk
    approx = delta + 0.37 * speed
    bearing = norm(approx)
    lateral = dot(approx, right[:, None])
    across = dot(approx, face[:, None])

    def close(c):
        # How close is a defender to a point on the proposed lane?
        pos = approx[:, :, None] * c + disk[:, None]
        opp = rivals[:, None, :, :2] + rivals[:, None, :, 4:6] * (0.10 + c * 0.64)
        stick = rivals[:, None, :, 6:8] + rivals[:, None, :, 4:6] * (0.10 + c * 0.64)
        body = distance(opp - pos)
        blade = distance(stick - pos)
        f = np.where(rivals[:, None, :, 2] < 110, np.minimum(body, blade), 120)
        return f.min(-1).clip(0, 10)

    ux = to_net - 0.50 * speed
    rival_pos = rivals[:, None, :, :2]
    opponent = distance(mates[:, :, None, :2] - rival_pos)
    free = np.where(rivals[:, None, :, 2] < 110, opponent, 120).min(-1)
    z = [
        distance(delta),
        lng(distance(approx)),
        distance(blade),
        lateral,
        abs(lateral),
        across,
        dot(norm(delta), norm(g)),
        dot(bearing, norm(g)),
        dot(bearing, norm(puck)[:, None]),
        dot(bearing, norm(velo)[:, None]),
        dot(bearing, norm(v)[:, None]),
        dot(bearing, norm(gap)[:, None]),
        dot(bearing, norm(x[:, 27:29])[:, None]),
        dot(speed, bearing),
        dot(speed, face[:, None]),
        dot(speed, right[:, None]),
        distance(speed),
        mates[:, :, 10],
        mates[:, :, 11],
        distance(to_net),
        distance(ux),
        abs(dot(ux, right[:, None])),
        dot(ux, face[:, None]),
        distance(g) - distance(ux),
        abs(dot(right[:, None], norm(g)) - dot(right[:, None], norm(ux))),
        distance(goalie[:, None, :2] - mates[:, :, :2]),
        free.clip(0, 15),
        close(0.25),
        close(0.5),
        close(0.75),
        close(1.0),
    ]
    other = np.stack(z, -1).astype("f").clip(-55, 95)
    other[~active] = 0.0
    return raw, other, active


def outcome(y):
    # Independent multi-label predictions. Completion events can follow a release within the same window.
    return np.column_stack(
        [
            y[:, 0],
            y[:, 1],
            y[:, 3],
            y[:, 5] > 0,
            y[:, 6],
            y[:, 7],
            y[:, 8],
            y[:, 13],
            y[:, 2],
            y[:, 4] > 0,
            y[:, 5] > 1,
            y[:, 9:12],
        ]
    ).astype("f")


def logits(weights, inputs):
    me, peers, mask = inputs

    def run(a, name):
        for i in (0, 2, 4):
            a = a @ weights[name + "." + str(i) + ".weight"].T + weights[name + "." + str(i) + ".bias"]
            if i < 4:
                a *= 1.0 / (1.0 + np.exp(-np.clip(a, -35.0, 35.0)))
        return a

    focal = ((me - weights["m"]) / weights["s"]).clip(-5.0, 5.0)
    nodes = ((peers - weights["p"]) / weights["t"]).clip(-5.0, 5.0)
    h = run(focal, "body")
    emb = run(
        np.concatenate([np.broadcast_to(h[:, None], (*nodes.shape[:2], h.shape[1])), nodes], -1), "teammate"
    )
    masked = emb * mask[:, :, None]
    top = np.where(mask[:, :, None], emb, -200).max(1)
    top = np.where(mask.any(1)[:, None], top, 0.0)
    together = np.column_stack([h, masked.sum(1) / 3.0, top])
    actor = run(together, "actor")
    dest = run(
        np.concatenate([np.broadcast_to(together[:, None], (*nodes.shape[:2], together.shape[1])), emb], -1),
        "recipient",
    )[:, :, 0]
    return np.column_stack([actor, np.where(mask, dest, -22)]) - np.log(weights["weight"])


def prob(weights, x):
    """Fourteen scores in NAMES order. Only compare receivers on scenes with teammates."""
    y = logits(weights, make(x))
    return 1.0 / (1.0 + np.exp(-np.clip(y, -35.0, 35.0)))
