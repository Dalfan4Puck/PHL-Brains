"""Proposal network for skating back into the play after a stall."""

from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256

import numpy as np

from examples.release import _read
from . import traffic as t, FEATURES

INITIAL = (0.0,) * 19
DIGEST = "ff1ad0a2204c59af69d4c989a90321954e2d13778099d483251f66ab87ca6858"


def signature():
    sizes = {"mu": ("<f4", (146,)), "sd": ("<f4", (146,)), "menu": ("|i1", (112, 32, 5))}
    for i, a, b in ((0, 146, 208), (2, 208, 208), (4, 208, 168), (6, 168, 144)):
        sizes[f"{i}.weight"] = ("<f4", (b, a))
        sizes[f"{i}.bias"] = ("<f4", (b,))
    return sizes


def features(z, intent):
    # first 41 facts in skater coordinates, angular velocity, recent speed and five keys
    # then the nearest rival, nearest teammate, defending goalie and own goalie.
    def polar(a, b):
        d = np.hypot(a, b)
        return [
            np.clip(a, -13, 13),
            np.clip(b, -13, 13),
            np.log1p(d),
            a / np.maximum(0.1, d),
            b / np.maximum(0.1, d),
            np.exp(-0.33 * d),
        ]

    u = z[:, 3]
    v = z[:, 4]
    w = z[:, 41]
    x = z[:, 11]
    y = z[:, 12]
    r = z[:, 13]
    f = z[:, 14]
    px = z[:, 15]
    pf = z[:, 16]
    vr = z[:, 19]
    vf = z[:, 20]
    dist = z[:, 17]
    close = z[:, 39]
    wall = z[:, 36]
    gap = z[:, 29]
    t = np.minimum(0.85, 0.05 + 0.10 * dist)
    eta = np.minimum(0.8, dist / np.maximum(z[:, 2], 1))
    relative = np.hypot(vr - u, vf - v)
    a = np.clip((px * (u - vr) + pf * (v - vf)) / (0.1 + relative**2), 0.0, 0.85)
    nearest = np.hypot(px + a * (vr - u), pf + a * (vf - v))
    ex = px + vr * t
    ef = pf + vf * t
    ax = np.where(y > 0, z[:, 30], z[:, 33])
    af = np.where(y > 0, z[:, 31], z[:, 34])
    velocity_x = u * f - v * r
    velocity_z = u * r + v * f
    m = np.abs(y) - 40.8
    columns = [
        z[:, 2:11],
        z[:, 41:48],
        z[:, 42] - z[:, 2],
        x,
        y,
        r,
        f,
        velocity_x,
        velocity_z,
        np.abs(x),
        m,
        np.maximum(abs(x) - 1.8, abs(m) - 0.88),
        *polar(ax, af),
        np.clip(wall, 0, 8),
        z[:, 37:40],
        wall - 0.5 * close,
        abs(w),
        w * v,
        np.sign(x) * velocity_x,
        relative,
        z[:, 18],
        z[:, 22:24],
        np.clip(gap, 0, 6),
        z[:, 40],
        vr,
        vf,
        *polar(px, pf),
        *polar(ex, ef),
        *polar(px + eta * (vr - u), pf + eta * (vf - v)),
        a,
        nearest,
        z[:, 24:26],
    ]
    for j in range(4):
        bx, bf, ux, uf, lx, lf, bd, fall = z[:, 48 + 8 * j : 56 + 8 * j].T
        speed = np.hypot(ux - u, uf - v)
        s = np.clip((bx * (u - ux) + bf * (v - uf)) / (0.10 + speed**2), 0.1, 0.8)
        cx = bx + s * (ux - u)
        cf = bf + s * (uf - v)
        q = np.exp(-0.18 * np.hypot(bx, bf))
        active = np.hypot(bx, bf) < 50.0
        block = np.hypot(cx, cf)
        columns.extend(
            [
                active,
                ux * q,
                uf * q,
                (lx - bx) * q,
                (lf - bf) * q,
                fall * q,
                s * q,
                np.clip(bd, 0.0, 12.0),
                np.clip(bd - dist, -8, 8),
                *polar(bx, bf),
                cx * q,
                cf * q,
                np.exp(-0.65 * block),
            ]
        )
    return np.column_stack([*columns, intent]).astype("f").clip(-80, 80)


@lru_cache(1)
def bank():
    return load(Path(__file__).with_name("lanes.npz"), DIGEST)


def digest(file):
    path = Path(file)
    if path.stat().st_size > 1_000_000:
        raise ValueError("Expected a small numeric Lanes model")
    return sha256(path.read_bytes()).hexdigest()


def load(file, expected):
    """Load only the known numeric layers. Print and retain the local digest when comparing fits."""
    path = Path(file)
    if digest(path) != expected:
        raise ValueError("Unexpected weight digest")
    with ZipFile(path) as z:
        if (
            z.namelist() != [k + ".npy" for k in signature()]
            or sum(v.file_size for v in z.infolist()) > 1_000_000
        ):
            raise ValueError("Wrong skating model layout")
    model = _read(path, expected, signature())
    m = model["menu"]
    if not np.isin(m[..., :2], [-1, 0, 1]).all() or not np.isin(m[..., 2:], [0, 1]).all():
        raise ValueError("Illegal skating keys")
    if (model["sd"] < 1e-5).any() or any(np.abs(q).max() > 1e4 for q in model.values()):
        raise ValueError("Invalid skating weights")
    u = model["menu"][:, ::4].astype("f")
    paths = np.concatenate([t.menu(), np.concatenate([u, u[:, -1:]], axis=1)])
    paths.flags.writeable = False
    return model, paths


def human(obs, previous, spin, recent, network=None):
    m, contest = network if network is not None else bank()
    r = obs[44:].reshape(9, 12)[[3, 0, 7, 8]]
    z = r[:, [0, 1, 4, 5, 6, 7, 9, 10]].copy()
    empty = r[:, 2] > 99
    z[empty, 0] = 101.0
    z[empty, 1] = 101.0
    row = np.r_[obs[:41], spin, recent, previous, z.ravel()].reshape(1, 80).astype("f")
    intent = np.array([[0.48, float(2.7 < obs[17] < 7.6), min(0.97, 0.57 + obs[2] * 0.05), 0.0]], "f")
    f = features(row, intent)
    # Use the missing-player mask from training for empty slots.
    x = ((f - m["mu"]) / m["sd"]).clip(-5, 5)
    x[:, -76:-4].reshape(-1, 4, 18)[:, empty, :] = 0.0
    for j in [0, 2, 4, 6]:
        x = x @ m[f"{j}.weight"].T + m[f"{j}.bias"]
        if j < 6:
            x *= t.sigmoid(x)
    q = x[0, :112]
    q = q - q.max()
    first = x[0, 112:132].reshape(4, 5)[0]
    top = np.argsort(-q, kind="stable")[:21]
    idx = np.r_[np.arange(37), top + 37]
    prior = np.r_[np.full(37, -2.2), np.clip(q[top], -5.0, 0.0)]
    return contest[idx], idx, first, prior


def choose(obs, previous, w, recent, deep, network=None):
    """Compare Relay forecasts for 37 escape routes and 21 human alternatives."""
    u, idx, human_step, prior = human(obs, previous, w, recent, network)
    ct = t.forecast(obs, u, previous=previous[:2], spin=w)
    v = ct["values"]
    score = v.mean(0) - 0.55 * v.std(0)
    if deep:
        return int(idx[np.argmax(score + 0.027 * prior)])
    p = ct["positions"]
    raw = ct["clear"]
    nose = ct["face"]
    f = np.array([-obs[13], obs[14]])

    def glob(a):
        return a[0] * t.right_axis(f) + a[1] * f

    # Estimate where the play is moving. Replay targets are never available here.
    origin = obs[11:13]
    puck = origin + glob(obs[15:17])
    look = t.TIME[:, None]
    tau = 0.76 * (1 - np.exp(-look / 0.76))
    aim = puck[None] + tau * glob(obs[19:21])
    err = aim[None] - p
    goal = t.length(err)
    north = err / goal[..., None].clip(0.1)
    step = t.length(aim - origin) - goal
    gain = 0.43 * step[:, 4] + 0.57 * step[:, -1]
    toward = (north * nose).sum(2)
    d = obs[44:].reshape(9, 12)
    live = d[:, 2] < 10
    body = t.net(p)[0]
    contacts = np.maximum(0.0, 1.15 - body)
    pressure = np.zeros_like(contacts)
    for a in d[live]:
        other = origin + glob(a[:2]) + (0.1 + tau) * glob(a[4:6])
        near = t.length(other[None] - p)
        pressure += np.clip(1.69 - near, 0.0, 1.5)
    weights = np.linspace(0.4, 1, 9)
    risk = (contacts + pressure) * weights[None]
    # Penalize a high speed path through the net.
    shell = t.net(raw)[0]
    touch = np.maximum(0.0, 0.35 - shell) * weights[None]
    cost = 0.65 * risk.mean(1) + 0.61 * risk.max(1) + 0.37 * touch.max(1)
    seam = (np.abs(u[:, 0] - previous) * [0.14, 0.23, 0.09, 0.08, 0.08]).sum(-1)
    favor = (np.abs(u[:, 0] - human_step) * [0.15, 0.17, 0.09, 0.11, 0.10]).sum(-1)
    total = score + 0.48 * gain + 0.61 * toward[:, -1] + 0.088 * prior - cost - seam - favor
    return int(idx[np.argmax(total)])


def intervene(x, old, h, keys, stop, *, network=None):
    eligible = not (
        stop or x["fallen"] or x["close_control"] or x["puck.distance"] < 2.65 or x["stick.gap"] < 1.68
    )
    gap = min(x[y + ".distance"] for y in ["rival1", "mate1", "our_goalie", "goalie"])
    cage = np.hypot(max(0.0, abs(x["x"]) - 1.68), max(0.0, abs(abs(x["z"]) - 40.72) - 0.86))
    hazard = cage < 0.97 or gap < 1.14 or x["wall.distance"] < 0.64
    delay = old[0] + 1 if eligible and hazard and x["speed"] < 1.6 else 0.0
    active = False
    age = int(old[1])
    pick = int(old[2])
    elapsed = int(old[3])
    if eligible and (delay >= 5 or age > 0):
        if age == 0 or elapsed >= (28 if age <= 28 else 8):
            step = (0.03, 0.03, 0.04)[round(30 * x["time"]) % 3]
            spin = np.clip((h[0] * x["attack_ahead"] - h[1] * x["attack_right"]) / step, -5.5, 5.5)
            inputs = np.array([x[k] for k in FEATURES], "f")
            recent = np.hypot(x["x"] - old[9], x["z"] - old[10]) * 6.0
            pick = choose(
                inputs,
                np.asarray(old[4:9], "f"),
                spin,
                recent,
                age == 0 or (delay >= 8 and age > 35),
                network,
            )
            elapsed = 0
        keys = (network if network is not None else bank())[1][pick, elapsed // 4].copy()
        active = True
        elapsed += 1
        age += 1
        if age >= 80 or (age >= 33 and gap > 2.2 and cage > 1.48 and x["speed"] > 4.25):
            elapsed = 0
            age = 0
            delay = 0.0
    else:
        age = 0
        elapsed = 0
    return (
        keys,
        active,
        (
            float(delay),
            float(age),
            float(pick),
            float(elapsed),
            *map(float, keys),
            *old[11:19],
            x["x"],
            x["z"],
        ),
    )
