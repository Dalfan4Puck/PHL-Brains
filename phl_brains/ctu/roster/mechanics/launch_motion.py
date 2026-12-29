from __future__ import annotations

import numpy as np

import phl_brains.ctu.roster.mechanics.hand_menu as hand_menu
import phl_brains.ctu.roster.mechanics.measures as measures
import phl_brains.ctu.roster.mechanics.motions as motions
import phl_brains.ctu.roster.team.giving as giving
from phl_brains.ctu.roster.data import body_axes, flat, length, vector

N = 40

WEIGHT = np.array(
    [
        0.6700000166893005,
        0.6600000262260437,
        0.550000011920929,
        0.03999999910593033,
        0.07999999821186066,
        0.23999999463558197,
        0.18000000715255737,
        3.200000047683716,
        3.200000047683716,
        0.6600000262260437,
        0.699999988079071,
        0.699999988079071,
        0.38999998569488525,
        3.5,
        3.5,
        0.7599999904632568,
        1.2999999523162842,
        1.2999999523162842,
        0.5600000023841858,
        0.41999998688697815,
        0.47999998927116394,
        2.25,
    ],
    dtype="<f4",
)

WHEN = np.array(
    [
        [
            1.0,
            2.0,
            3.0,
            4.0,
            5.0,
            6.0,
            7.0,
            8.0,
            9.0,
            10.0,
            11.0,
            12.0,
            13.0,
            14.0,
            15.0,
            16.0,
            17.0,
            18.0,
            19.0,
            20.0,
            21.0,
            22.0,
            23.0,
            24.0,
            25.0,
            26.0,
            27.0,
            28.0,
            29.0,
            30.0,
            31.0,
            32.0,
            33.0,
            34.0,
            35.0,
            36.0,
            37.0,
            38.0,
            39.0,
            40.0,
        ]
    ],
    dtype="<f4",
)


def nearest(lib, obs, target, exclude, count):
    err = ((lib["context"] - obs) ** 2 * WEIGHT).sum(-1)
    v = lib["result"]
    k = length(v)
    dot = v @ target / k.clip(1.0)
    err += 1.9 * (1.0 - dot) + 0.52 * np.maximum(0.0, 1.0 - k / 23.0)
    err[lib["source"] == exclude] = 1000000.0
    selected = []
    for flag in (1, 0):
        a = np.where(lib["kind"] == flag, err, 10000000.0)
        v = np.argpartition(a, count)[:count]
        selected.append(v[np.argsort(a[v], kind="stable")])
    ids = np.stack(selected, axis=1).reshape(-1)[:count]
    if np.any(err[ids] > 100000.0):
        raise ValueError("Not enough independent shooting examples")
    return ids


def human(lib, ids, initial):
    raw = lib["pose"][ids]
    follow = raw[:, 2:] - raw[:, :-2]
    interp = np.repeat(raw[:, :13], 4, axis=0)
    speed = np.repeat(follow, 4, axis=0)
    mode = np.arange(len(interp)) % 4
    rate = np.array([1.0, 1.0, 1.23, 0.89], "f")[mode, None]
    anticip = np.array([0.0, 0.61, 0.86, 0.54], "f")[mode, None, None]
    interp[:, :, 1:] += anticip * speed[:, :, 1:]
    points = hand_menu.retime(interp, rate * WHEN * 0.3)
    weight = np.array([0.92, 0.5, 0.81, 0.26], "f")[mode, None]
    offset = initial - interp[:, 0]
    points += offset[:, None] * (1.0 - weight * motions.smooth(WHEN / 16.0))[..., None]
    return points


def invent(poses, g, search):
    t = WHEN
    swing = search[:, 0:1] * 6.0 + 8.0
    snap = search[:, 1:2] * 6.0 + 12.0
    early = motions.smooth(t / swing)
    forward = motions.smooth((t - swing) / snap)
    stop = motions.smooth((t - swing - snap) / 11.0)
    first = search[:, 2:5] * np.array([1.8, 14.0, 26.0], "f")
    second = search[:, 5:8] * np.array([3.0, 23.0, 55.0], "f")
    after = np.column_stack((np.zeros(len(search), "f"), search[:, 8] * 10.0, search[:, 9] * 17.0))
    d = (
        first[:, None] * (early - forward)[..., None]
        + second[:, None] * forward[..., None]
        + after[:, None] * stop[..., None]
    )
    source = poses[np.arange(len(d)) % len(poses)]
    relative = (np.arange(len(d)) % 3 != 0)[:, None, None]
    return np.where(relative, source + d * 0.51, g[None, None] + d)


def propose(z, keys, lib, innovations, count=16, exclude=-1, goal=None):
    f, b = (z[:12], z[12:60])
    h = b[1]
    begin = motions.grip(z) * np.array([h, 1.0, h], "f")
    obs = giving.context(f, b, begin)
    if goal is None:
        goal = np.array([0.0, measures.PLANE * b[0]], "f")
    v = vector(goal - flat(f[4:7]), *body_axes(b))
    ids = nearest(lib, obs, v / max(0.1, length(v)), exclude, count)
    conventional = human(lib, ids, begin)
    new = invent(conventional, begin, innovations)
    quiet = np.broadcast_to(begin, (1, N, 3))
    points = np.concatenate((quiet, conventional, new), axis=0).astype("f")
    points = np.clip(points, *motions.LIMITS)
    points[:, :, 0] = np.rint(points[:, :, 0])
    last = begin
    for n in range(N):
        points[:, n] = np.clip(points[:, n], last - motions.RATE, last + motions.RATE)
        last = points[:, n]
    moves = np.empty((len(points), N, 8), "f")
    moves[:, :, :5] = keys
    moves[:, :, 5:] = points * np.array([h, 1.0, h], "f")
    return (moves, ids)
