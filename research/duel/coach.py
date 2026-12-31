"""Offline supervision. Compare short skating arcs to moving puck, skater and net.
The approximation supplies soft targets only. The matches always use CTU.
"""

import torch
from .actor import ACTIONS


def vec(o, i):
    return torch.stack((o[:, i] * o[:, 10], o[:, i + 1]), -1)


def norm(x, z):
    return (x * x + z * z + 1e-6).sqrt()


def angles(x, z):
    dx = x + 0.5
    dz = z - 0.30
    pitch = torch.rad2deg((norm(dx, dz) / 2.5).clamp(0.15, 1).acos())
    return pitch, torch.rad2deg(torch.atan2(dx, dz)).clamp(-92, 92)


def playing(o, spin, prior, future, run=False):
    """Fit an intercept one stick response ahead. Set the blade down early.
    The teacher sees a mixture of observed and estimated future displacement.
    """
    disk = vec(o, 15)
    v = vec(o, 3)
    h = o[:, 10]
    closing = (disk * (v - vec(o, 19))).sum(1) / o[:, 17].clamp(min=0.25)
    # The last few cm move faster than the rest of the shaft.
    lead = (0.88 + 0.016 * closing).clamp(0.72, 1.25)
    if run:
        # A contested puck often needs a catch rather than a full-speed hit.
        lead = (0.74 + 0.008 * closing).clamp(0.68, 0.93)
    w = disk + lead[:, None] * (future[:, 0] - 0.1 * v)
    if run:
        # In a losing race, put the blade through the far edge. If we have
        # time get on the side of the puck that blocks the opponent's next push.
        to = vec(o, 33) - disk
        to = to / to.norm(dim=1, keepdim=True).clamp_min(0.5)
        opp = vec(o, 80) + 0.1 * vec(o, 84)
        beaten = ((to * opp).sum(1) - 0.3).clamp(0, 1)
        place = disk - opp
        place = place / place.norm(dim=1, keepdim=True).clamp_min(0.5)
        # Extend farther into a backcheck. Bend the path to soften a head-on catch.
        force = (1.7 - 0.43 * o[:, 17]).clamp(0, 1)
        step = (1.0 - beaten) * force
        w = w + step[:, None] * (0.10 * place + 0.04 * to)
        w = w + 0.13 * beaten[:, None] * disk / o[:, 17:18].clamp_min(1)
    angle = spin * lead * 0.092
    x = w[:, 0] * angle.cos() - w[:, 1] * angle.sin()
    z = w[:, 1] * angle.cos() + w[:, 0] * angle.sin()
    pitch, yaw = angles(x, z)
    floor = 31.55 - (o[:, 4].clamp(0, 9) * 0.245) + 0.9 * (yaw.abs() / 80).square()
    pitch = torch.maximum(pitch, floor)
    # A miss behind the hip is a poor reason to swing across the player's legs.
    near = (1.35 - 0.37 * o[:, 17]).clamp(0, 1)
    pitch = torch.lerp(pitch, pitch.clamp(max=60), near * (0.5 - z).clamp(0, 1))
    gain = 0.41 + 0.39 * (1.6 - 0.32 * o[:, 17]).clamp(0, 1)
    if run:
        gain = gain * 0.91
    target = torch.stack(((pitch - prior[:, 6]) * gain / 10, (yaw - prior[:, 7] * h) * gain / 15), -1)
    return target.clamp(-1.12, 1.12)


def skating(o, spin, future, run=False):
    """Compare all legal first key sets, including glide turns, reverse and brake.
    A second choice after 200 ms allows recovery after a short reaching move.
    """
    a = torch.as_tensor(ACTIONS, device=o.device)
    after = a[[0, 1, 2, 4, 6, 7, 8, 10, 13, 15, 17]]

    def init(v):
        return v[:, None, None]

    def xy(i):
        return [init(v) for v in vec(o, i).unbind(-1)]

    vx, vz = xy(3)
    rx, rz = xy(80)
    ux, uz = xy(84)
    px, pz = xy(15)
    gx, gz = xy(33)
    nx, nz = xy(37)
    wall = init(o[:, 36])
    goal = norm(gx - px, gz - pz)
    ex, ez = (gx - px) / goal, (gz - pz) / goal
    behind = ((px * ex + pz * ez - 0.25) * 0.85).clamp(0, 1)
    x = z = yaw = init(torch.zeros_like(spin))
    turn = init(spin)
    bar = init(o[:, 5])
    sprint = init(o[:, 6] > 0.5)
    stretch = 0.55 + 0.45 * behind
    # Forecast speed of the puck carrier, rather than the instantaneous
    # sideways component of a moving stick, for the defender's follow-through.
    if run:
        tx = ux * 0.70 + 0.3 * init(future[:, -1, 0]) / 0.9
        tz = uz * 0.70 + 0.3 * init(future[:, -1, 1]) / 0.9
    loss = 0.0
    reached = torch.zeros_like(x)
    dt = 0.05
    for i in range(1, 19):
        if i == 1 or i == 5:
            key = a[None, :, None, :] if i == 1 else after[None, None, :, :]
            k, drive, want, slide, brake = key.unbind(-1)
            down = slide > 0.5
            idle = k == 0
            reverse = drive < 0
            sprint = (want > 0.5) & (bar > torch.where(sprint, 0.0, 0.25))
            # Don't spend a tiny sprint on a head-on interception when already moving fast.
            if i == 1:
                loss = (
                    loss
                    + 0.028 * want * (~sprint)
                    + 0.07 * sprint * (init(o[:, 5]) < 0.39) * (1 - behind)
                )
                loss = loss + 0.038 * reverse + 0.024 * brake + 0.008 * slide + 0.006 * k.abs()
            if i == 1 and run:
                loss = (
                    loss - 0.098 * want * (sprint | init(o[:, 6] > 0.5)) - 0.039 * drive + 0.036 * brake
                )
        against = k * turn < 0
        over = turn.abs() > torch.where(down, 3.1, 1.5)
        add = k * torch.where(
            against, torch.where(down, 16.8, 8.0), torch.where(over, 0.0, torch.where(down, 5.5, 2.08))
        )
        turn = turn + dt * (
            add - turn * torch.where(idle, 3.12, torch.where(over & ~against, 2.5, 0.29))
        )
        yaw = yaw + dt * turn
        sn, cs = yaw.sin(), yaw.cos()
        on = vx * sn + vz * cs
        off = vx * cs - vz * sn
        fast = (drive > 0) & sprint
        gain = torch.where(
            drive * on < 0,
            5.0,
            torch.where(
                on.abs() >= 7.5,
                fast.float(),
                torch.where(fast, (9.65 - 3.06 * on).clamp(min=4), torch.where(sprint, 3.0, 2.0)),
            ),
        )
        lossbar = dt * torch.where(sprint, 0.714, -0.1)
        bar = (bar - lossbar).clamp(0, 1)
        sprint = sprint & (bar > 0)
        coast = 1 - dt * (0.17 + brake * 2.5)
        on = torch.where(down, on * coast, on + dt * (drive * gain - (0.086 + 2.5 * brake) * on))
        off = torch.where(
            down,
            off * coast,
            torch.where(brake > 0.5, off * (1 - 2.5 * dt), off - off.clamp(-12.5 * dt, 12.5 * dt)),
        )
        vx, vz = on * sn + off * cs, on * cs - off * sn
        x, z = x + dt * vx, z + dt * vz
        if i not in (4, 8, 12, 18):
            continue
        t = i * dt
        j = (4, 8, 12, 18).index(i)
        dpx, dpz = [init(v) for v in future[:, j + 1].unbind(-1)]
        bx, bz = px + dpx - x, pz + dpz - z
        body = norm(rx + ux * (t + 0.1) - x, rz + uz * (t + 0.1) - z)
        right = bx * cs - bz * sn + 0.50
        front = bx * sn + bz * cs - 0.30
        # Distance outside a playable half-disc and cost of having to turn for it.
        rad = norm(right, front)
        extra = (rad - 2.17).relu()
        hip = (0.25 - front).relu()
        gap = norm(extra, hip)
        inside = (1.35 - rad).relu()
        aligned = 1 - front / rad
        touch = torch.exp(-1.7 * gap - 0.52 * inside - 0.45 * aligned)
        # Cost of diving through a player or into the boards and losing the return lane.
        crash = (1.42 - body).relu()
        fence = (x * nx + z * nz - wall + 0.56).relu()
        danger = (bx * ex + bz * ez).clamp(0, 4)
        away = (bx * vx + bz * vz) / norm(bx, bz)
        # A good early challenge can outweigh a worse position after the puck changes hands.
        weight = (0.12, 0.28, 0.35, 0.48)[j]
        cost = gap + 0.17 * aligned + 0.35 * inside + 0.24 * danger + 0.54 * crash + 0.78 * fence
        if run:
            miss = norm(tx - vx, tz - vz)
            # Keep moving after the challenge. Enter alongside the puck with
            # a playable lane, not nose-to-nose with the opposing body.
            land = norm(bx + 0.48 * cs - 1.80 * sn, bz - 0.48 * sn - 1.80 * cs)
            momentum = (miss - 0.8).relu()
            cost = (
                0.67 * gap
                + 0.20 * land
                + 0.13 * aligned
                + 0.24 * inside
                + 0.12 * danger
                + 0.96 * crash
                + 1.25 * fence
            )
            cost = (
                cost
                + 0.187 * momentum * (1.0 - 0.5 * behind)
                + 0.16 * norm((bx + 0.24 * (tx - vx)), (bz + 0.24 * (tz - vz)))
            )
            touch = touch * (1 - 0.32 * (miss / 9).clamp(0, 1))
        intercept = touch * (1.0 + 0.72 * stretch)
        loss = loss + weight * ((1 - reached * 0.77) * cost - intercept * (1 - reached))
        if i == 18:
            loss = loss - 0.073 * away.clamp(-4, 8) * (1 - reached) * (
                0.45 + 0.55 * (gap / 2).clamp(0, 1)
            )
        if run and i == 18:
            loss = (
                loss
                - 0.059 * away.clamp(-3, 9) * (1 - reached)
                + 0.054 * (norm(vx, vz) - norm(tx, tz)).abs() * (1 - behind)
            )
        reached = torch.maximum(reached, touch)
    # Soft minimum over plausible follow-throughs. Use a relative temperature
    # so confidence depends on how much the keys actually change the approach.
    value = 0.045 * torch.logsumexp(-loss / 0.045, dim=-1)
    best = value.amax(-1, keepdim=True)
    temp = (0.23 * value.std(-1, keepdim=True)).clamp(0.025, 0.12)
    return ((value - best) / temp).softmax(-1)
