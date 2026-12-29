from __future__ import annotations

import numpy as np

import phl_brains.ctu.roster.team.game as game
from phl_brains.ctu.roster.data import blade, board, body_axes, flat, length, unit
from phl_brains.ctu.roster.team.value_flight import plane

FLOOR = 0.076

FRONT = 39.846

X_CLEAR = 1.4032000000000002

Y_CLEAR = 1.57


def dot(a, b):
    return (a * b).sum(-1)


def columns(*arrays):
    return np.concatenate([a if a.ndim == 2 else a[:, None] for a in arrays], -1).astype("f").clip(-5, 5)


def delayed(scene, age):
    """Dead-reckon public bodies, limiting extrapolation of a rotating blade."""
    dt = (np.asarray(age, dtype="f").reshape(-1, 1, 1) + game.DELAY) / 30.0
    v = scene[..., 5:7]
    hand = scene[..., 11:13] - v
    tip = scene[..., 9:11] + dt * v + (0.47 * dt).clip(0.0, 0.06) * hand.clip(-12.0, 12.0)
    return (scene[..., 3:5] + dt * v, tip, v, v + 0.18 * hand.clip(-12.0, 12.0))


def nearest(gap, mask, cap=12.0):
    return np.where(mask, gap, cap).min(-1).clip(0.0, cap)


def line_gap(p, target, speed, delay, loc, motion, mask):
    """Closest moving interception on each proposed path.

    p[N,2], target[N,K,2]. Speeds and delays are either scalars or [N,K].
    Motion extrapolation decays on long paths. The result is a predictor
    input, never a rule declaring that a lane is usable.
    """
    r = target - p[:, None]
    duration = length(r) / np.maximum(speed, 1.0)
    h = duration[..., None, None]
    start = loc[:, None] - p[:, None, None]
    wait = np.asarray(delay, dtype="f")
    start = start + motion[:, None] * wait[..., None, None] * 0.85
    rel = r[:, :, None] - motion[:, None] * (h / (1.0 + 0.35 * h))
    t = (dot(start, rel) / dot(rel, rel).clip(0.01)).clip(0.0, 1.0)
    return nearest(length(start - rel * t[..., None]), mask[:, None])


def local(f, own, scene, actor, age):
    """Build a self vector and unordered contextual tokens for both teams."""
    actor = np.asarray(actor, dtype=int)
    j = np.arange(len(f))
    side, hand = (own[:, 0], own[:, 1])
    if np.any(np.abs(side) != 1) or np.any(own[:, 2] != 0) or np.any(np.abs(hand) != 1):
        raise ValueError("Need active skaters")
    if not np.all(scene[j, actor, 0] == side):
        raise ValueError("Actor not visible")
    spin = np.stack([side * hand, side], -1)
    pos, tip, vel, grip = (a * spin[:, None] for a in delayed(scene, age))
    face = scene[..., 7:9] * spin[:, None]
    present = (scene[..., 0] != 0) & (np.arange(scene.shape[1])[None, :] != actor[:, None])
    ally = present & (scene[..., 0] == side[:, None])
    goalie = scene[..., 2] > 0.5
    mates = ally & ~goalie
    rival = present & ~ally
    foes = rival & ~goalie
    keeper = rival & goalie
    p = flat(f[:, 4:7]) * spin
    pv = flat(f[:, 7:10]) * spin
    m = flat(own[:, 4:7]) * spin
    mv = flat(own[:, 11:14]) * spin
    right, forward = (v * spin for v in body_axes(own))
    b, v = blade(own)
    stick = flat(b) * spin
    bv = flat(v) * spin
    along = np.stack([right, forward], 1)

    def egocentric(v):
        return dot(v[:, None], along)

    dz, away = (FRONT - p[:, 1], FRONT + p[:, 1])
    net = np.zeros_like(p)
    net[:, 1] = FRONT
    d = length(net - p)
    face_goal = dot(unit(net - p), forward)
    wall, normal = board(m)
    wall_next = board(m + 0.55 * mv)[0]
    puck_wall = board(p)[0]
    back = np.abs(pos[:, :, 0])
    mark = length(pos - p[:, None])
    poke = length(tip - p[:, None])
    race = length(pos + 0.34 * vel - (p + 0.34 * mv)[:, None])
    poke_next = length(tip + 0.25 * grip - (p + 0.25 * mv)[:, None])
    runway = length(pos + 0.56 * vel - (m + 0.56 * mv)[:, None])
    command = unit(net - p)
    front_id = dot(pos - p[:, None], command[:, None]) > 0.0
    nearest_id = np.where(foes, np.minimum(mark, poke), 100000.0).argmin(-1)
    threat = np.where(foes.any(-1, keepdims=True), tip[j, nearest_id] - p, 0.0)
    loc = 0.7 * tip + 0.3 * pos
    target = loc + vel * (length(loc - p[:, None]) / 23.0).clip(0.1, 0.8)[..., None]
    choices = np.concatenate([net[:, None], target], 1)
    pace = np.full(choices.shape[:2], 18.0, dtype="f")
    pace[:, 0] = 27.0
    lanes = line_gap(p, choices, pace, 0.17, pos, vel, rival)
    sticks = line_gap(p, choices, pace, 0.17, tip, grip, rival)
    open_ice = np.minimum(lanes[:, 1:], sticks[:, 1:])
    body_shot = line_gap(p, net[:, None], 27.0, 0.17, pos, vel, foes)[:, 0]
    stick_shot = line_gap(p, net[:, None], 27.0, 0.17, tip, grip, foes)[:, 0]
    after = p + 0.5 * mv
    carry_shot = line_gap(after, net[:, None], 27.0, 0.67, pos, vel, foes)[:, 0]
    press = length(pos[:, None] - pos[:, :, None])
    pressure = nearest(press, rival[:, None])
    check = nearest(press, ally[:, None])
    arrive = length((pos + 0.5 * vel)[:, None] - target[:, :, None])
    available = nearest(arrive, rival[:, None])
    gidx = keeper.argmax(-1)
    gpos = np.where(keeper.any(-1, keepdims=True), pos[j, gidx] - net, 0.0)
    gvel = np.where(keeper.any(-1, keepdims=True), vel[j, gidx], 0.0)
    self_obs = columns(
        p / [20.0, 41.0],
        abs(p[:, 0]) / 20.0,
        dz / 40.0,
        d / 40.0,
        8.0 / (4.0 + d),
        8.0 / (4.0 + length(net + p)),
        np.exp(-0.5 * (p[:, 0] / 6.0) ** 2),
        dz / (d + 0.1),
        face_goal,
        command,
        wall / 10.0,
        wall_next / 10.0,
        puck_wall / 10.0,
        dot(normal, mv) / 9.0,
        forward,
        mv / 9.0,
        length(mv) / 9.0,
        dot(mv, command) / 9.0,
        dot(mv, forward) / 9.0,
        pv / 16.0,
        length(pv) / 16.0,
        f[:, 5],
        f[:, 8] / 8.0,
        egocentric(pv - mv) / 10.0,
        egocentric(p - m) / 2.0,
        egocentric(stick - m) / 2.0,
        egocentric(p - stick),
        length(b - f[:, 4:7]),
        b[:, 1],
        egocentric(bv - mv) / 12.0,
        v[:, 1] / 8.0,
        own[:, 35] * hand / 4.0,
        own[:, 15] / 4.0,
        own[:, 17],
        own[:, 20],
        scene[j, actor, 13] - 1.0,
        nearest(mark, foes) / 6.0,
        nearest(poke, foes) / 6.0,
        nearest(race, foes) / 6.0,
        nearest(poke_next, foes) / 6.0,
        nearest(runway, rival) / 6.0,
        egocentric(unit(threat)),
        (foes & (poke < 3.0)).sum(-1) / 2.0,
        (foes & front_id).sum(-1) / 4.0,
        (mates & front_id).sum(-1) / 3.0,
        mates.sum(-1) / 3.0,
        foes.sum(-1) / 4.0,
        np.where(mates, open_ice, 0.0).max(-1) / 6.0,
        np.where(mates, available, 0.0).max(-1) / 6.0,
        body_shot / 5.0,
        stick_shot / 5.0,
        carry_shot / 5.0,
        keeper.any(-1),
        gpos / 3.0,
        gvel / 5.0,
        (net[:, 1] - after[:, 1]) / 40.0,
        away / 40.0,
    )

    def wrap(a):
        return a if a.ndim == 3 else a[..., None]

    rel = pos - p[:, None]
    toward = unit(rel)
    goal = net[:, None] - pos
    own_motion = mv[:, None]
    rel_v = vel - own_motion
    tokens = np.concatenate(
        [
            wrap(a)
            for a in [
                ally,
                goalie,
                scene[..., 13] == game.D,
                scene[..., 1] * hand[:, None],
                pos / [20.0, 41.0],
                back / 20.0,
                vel / 9.0,
                face,
                rel / 15.0,
                rel_v / 10.0,
                (tip - pos) / 2.3,
                (grip - vel) / 6.0,
                mark / 15.0,
                poke / 15.0,
                race / 15.0,
                1.0 / (1.0 + mark),
                1.0 / (1.0 + poke),
                1.0 / (1.0 + race),
                1.0 / (1.0 + poke_next),
                toward,
                dot(toward, rel_v) / 9.0,
                dot(toward, forward[:, None]),
                dot(toward, face),
                dot(vel, unit(goal)) / 9.0,
                length(goal) / 35.0,
                8.0 / (4.0 + length(goal)),
                lanes[:, 1:] / 6.0,
                sticks[:, 1:] / 6.0,
                pressure / 7.0,
                check / 7.0,
                available / 7.0,
                front_id,
                dot(toward, command[:, None]),
                (target - p[:, None]) / 18.0,
                (d[:, None] - length(target - net[:, None])) / 15.0,
                length(vel) / 9.0,
            ]
        ],
        -1,
    )
    tokens = np.where(present[..., None], tokens, 0.0).astype("f").clip(-5.0, 5.0)
    return dict(x=self_obs, tokens=tokens, valid=present, mates=mates)


def flight(origin, velocity, side, scene, actor, age, delay):
    """Inputs conditional on an estimated release, with a delayed keeper."""
    n = len(origin)
    row = np.arange(n)
    own = np.arange(scene.shape[1])[None, :] == np.asarray(actor)[:, None]
    active = (scene[..., 0] != 0) & ~own
    enemy = active & (scene[..., 0] != side[:, None])
    keeper = enemy & (scene[..., 2] == 1)
    foe = enemy & ~keeper
    others = active & ~keeper
    body, tip, drift, wrist = delayed(scene, age)
    x, y, eta, reachable = plane(origin, velocity, side)
    z = FRONT - origin[:, 2] * side
    v = flat(velocity)
    speed = length(v)
    time = np.asarray(delay, dtype="f").reshape(n)
    centre = np.stack([np.zeros(n, dtype="f"), side * FRONT], 1)
    end = np.stack([x, side * FRONT], 1)
    begin = flat(origin)
    p = end[:, None, :]

    def near(pos, motion, mask):
        return line_gap(begin, p, speed[:, None], time[:, None], pos, motion, mask)[:, 0]

    b = near(body, drift, foe)
    k = near(tip, wrist, foe)
    c = near(body, drift, others)
    d = near(tip, wrist, others)
    has = keeper.any(-1)
    idx = keeper.argmax(-1)
    goal = np.where(has[:, None], body[row, idx], centre)
    move = np.where(has[:, None], drift[row, idx], 0.0)
    depth = (FRONT - goal[:, 1] * side).clip(-5.0, 10.0)
    ray = x - velocity[:, 0] * depth / np.maximum(0.1, velocity[:, 2] * side)
    now = ray - goal[:, 0]
    guess = now - move[:, 0] * (time + eta).clip(0.0, 0.48) * 0.71
    lane = np.minimum(b, k)
    width = abs(x)
    high = y.clip(FLOOR)
    centreline = dot(unit(centre - begin), unit(v))
    features = columns(
        abs(begin[:, 0]) / 16.0,
        z / 32.0,
        length(begin - centre) / 30.0,
        centreline,
        speed / 28.0,
        velocity[:, 2] * side / 28.0,
        velocity[:, 1] / 10.0,
        origin[:, 1],
        eta / 1.3,
        time / 0.4,
        reachable,
        width / 3.0,
        (X_CLEAR - width).clip(-2.0, 2.0),
        high / 2.0,
        (Y_CLEAR - high).clip(-2.0, 2.0),
        (y < 0.0).astype("f"),
        np.minimum(width, 2.0) * high.clip(0.0, 2.0),
        np.exp(-0.5 * ((width - 1.1) / 0.42) ** 2),
        np.exp(-0.5 * ((high - 1.18) / 0.45) ** 2),
        width < 0.5,
        has,
        abs(goal[:, 0]) / 2.0,
        depth / 3.0,
        abs(move[:, 0]) / 5.0,
        move[:, 1] * side / 5.0,
        abs(now) / 2.0,
        abs(guess) / 2.0,
        now * move[:, 0] / 5.0,
        np.sign(begin[:, 0]) * x / 2.0,
        np.sign(x) * goal[:, 0] / 2.0,
        b / 4.0,
        k / 4.0,
        c / 4.0,
        d / 4.0,
        1.0 / (1.0 + lane),
        1.0 / (1.0 + c),
        1.0 / (1.0 + d),
    )
    return (features, dict(x=x, y=high, eta=eta, reachable=reachable, has=has, clearance=lane))
