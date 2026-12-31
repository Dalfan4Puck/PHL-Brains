"""Estimate the skating line over a longer chase, including a second steering decision.
Teacher for a learned backcheck. All future trajectories here are training labels.
"""

import torch
from . import coach, actor


def label(o):
    # Distance by which the other body is nearer our goal along its route.
    me = coach.vec(o, 33)
    v = coach.vec(o, 84)
    body = coach.vec(o, 80) + 0.1 * v
    line = torch.nn.functional.normalize(me - body, dim=1)
    on = (v * line).sum(1)
    lead = (body * line).sum(1)
    exposure = ((lead + 0.10) / 0.92).clamp(0, 1)
    attack = (on / 4 + 0.20).clamp(0.15, 1.0)
    return exposure, attack


def clearing(o, spin, prior, future):
    """Touch to the open side when the puck is at the end of our reach."""
    normal = coach.playing(o, spin, prior, future, True)
    h = o[:, 10]
    v = coach.vec(o, 3)
    tip = coach.vec(o, 24)
    disk = coach.vec(o, 15)
    # In a late contest, first reach toward the predicted puck.
    # Aim through its outer edge when a soft catch is no longer available.
    d = disk + future[:, 0] - 0.10 * v
    foe = coach.vec(o, 80) + 0.20 * coach.vec(o, 84) - 0.10 * v
    turn = spin * 0.09
    x = d[:, 0] * turn.cos() - d[:, 1] * turn.sin()
    z = d[:, 1] * turn.cos() + d[:, 0] * turn.sin()
    lane = x - (foe[:, 0] * turn.cos() - foe[:, 1] * turn.sin())
    speed = (coach.vec(o, 19) - v).norm(dim=1)
    push = (0.46 + speed * 0.10).clamp(0.4, 1.0)
    here = (1.18 - 1.55 * (disk - tip).norm(dim=1)).clamp(0, 1.0)
    # Cross the puck from the nearest side, avoid dragging the blade over the disk.
    guide = lane * 0.74 + (x - tip[:, 0]) * 0.65
    x = x + 0.22 * here * push * torch.tanh(guide * 3)
    z = z + 0.35 * (1.0 - here)
    radius = torch.hypot(x + 0.5, z - 0.3)
    pitch, yaw = coach.angles(x, z)
    pitch = torch.maximum(pitch, 31.35 - 0.255 * o[:, 4].clamp(0, 9))
    pitch = torch.where(radius > 1.9, pitch.clamp(max=36), pitch)
    act = torch.stack(((pitch - prior[:, 6]) * 0.071, (yaw - prior[:, 7] * h) * 0.050), dim=1)
    return torch.lerp(normal, act.clamp(-1.10, 1.10), 0.89)


def route(o, spin, target):
    def col(t):
        return t[:, None, None]

    def pos(i):
        return [col(t) for t in coach.vec(o, i).unbind(1)]

    vx, vz = pos(3)
    rx, rz = pos(80)
    ux, uz = pos(84)
    gx, gz = pos(33)
    nx, nz = pos(37)
    wall = col(o[:, 36])
    turn = col(spin)
    x = z = angle = col(torch.zeros_like(spin))
    bar = col(o[:, 5])
    sprint = col(o[:, 6] > 0.5)
    choices = torch.as_tensor(actor.ACTIONS, device=o.device)
    after = choices[[0, 1, 2, 3, 4, 5, 6, 8, 13, 15, 17]]
    loss = arrived = torch.zeros_like(x)
    dt = 0.075
    urgency = col(label(o)[1])
    for i in range(1, 29):
        if i in (1, 5, 13):
            if i == 1:
                moves = choices[None, :, None]
            elif i == 5:
                moves = after[None, None, :]
            else:
                moves = choices[1].reshape(1, 1, 1, 5)
            k, drive, want, slide, brake = moves.unbind(-1)
            down = slide > 0.5
            idle = k == 0
            dash = (want > 0.5) & (bar > torch.where(sprint, 0.0, 0.25))
            if i == 1:
                loss = loss + 0.028 * k.abs() + 0.052 * brake + 0.028 * slide + 0.062 * (drive < 0)
                loss = loss + 0.058 * (want > 0.5) * ~dash - 0.072 * dash * urgency
            sprint = dash
        against = turn * k < 0
        over = turn.abs() > torch.where(down, 3.1, 1.5)
        a = torch.where(
            against, torch.where(down, 16.8, 8.0), torch.where(over, 0.0, torch.where(down, 5.6, 2.08))
        )
        turn = turn + dt * (
            a * k - turn * torch.where(idle, 3.12, torch.where(over & ~against, 2.5, 0.29))
        )
        angle = angle + dt * turn
        sn, cs = angle.sin(), angle.cos()
        on = vx * sn + vz * cs
        off = vx * cs - vz * sn
        fast = (drive > 0) & sprint
        power = torch.where(
            drive * on < 0,
            5.0,
            torch.where(
                on.abs() >= 7.5,
                fast.float(),
                torch.where(fast, (9.65 - 3.06 * on).clamp(min=4), torch.where(sprint, 3.0, 2.0)),
            ),
        )
        bar = (bar - dt * torch.where(sprint, 0.714, -0.1)).clamp(0, 1)
        sprint = sprint & (bar > 0)
        coast = 1 - dt * (0.17 + brake * 2.5)
        on = torch.where(down, on * coast, on + dt * (drive * power - (0.086 + 2.5 * brake) * on))
        off = torch.where(
            down,
            off * coast,
            torch.where(brake > 0.5, off * (1 - 2.5 * dt), off - off.clamp(-12.5 * dt, 12.5 * dt)),
        )
        vx, vz = on * sn + off * cs, on * cs - off * sn
        x, z = x + dt * vx, z + dt * vz
        if i % 4:
            continue
        j = i // 4 - 1
        t = i * dt
        px, pz = [col(u) for u in target[:, j].unbind(-1)]
        bx, bz = px - x, pz - z
        gap = torch.hypot(bx, bz).clamp(min=0.1)
        r = bx * cs - bz * sn + 0.50
        f = bx * sn + bz * cs - 0.30
        rad = torch.hypot(r, f).clamp(min=0.1)
        miss = torch.hypot((rad - 2.18).relu(), (0.2 - f).relu())
        available = torch.exp(-1.3 * miss - 0.42 * (1.1 - rad).relu() - 0.25 * (1 - f / rad))
        body = torch.hypot(x - rx - (t + 0.1) * ux, z - rz - (t + 0.1) * uz)
        fence = (x * nx + z * nz - wall + 0.68).relu()
        bump = (1.36 - body).relu()
        toward = (vx * bx + vz * bz) / gap
        # A player sprinting toward the net can stop the play without following
        # the exact route of a deke. Keep that shorter inside line available.
        netx, netz = gx - px, gz - pz
        depth = (netx * bx + netz * bz) / torch.hypot(netx, netz).clamp(min=0.4)
        base = 0.63 * miss + 0.29 * gap + 0.23 * depth.clamp(-1, 6) + 0.21 * (1 - f / rad)
        cost = base + 0.97 * fence + 1.34 * bump - 2.40 * available - 0.038 * toward.clamp(-7, 10)
        weight = (0.10, 0.14, 0.19, 0.23, 0.22, 0.18, 0.14)[j]
        loss = loss + weight * (1 - 0.90 * arrived) * cost
        arrived = torch.maximum(arrived, available)
    value = 0.077 * torch.logsumexp(-loss / 0.077, dim=-1)
    return (
        (value - value.amax(1, keepdim=True)) / (value.std(1, keepdim=True) * 0.135).clamp(0.035, 0.14)
    ).softmax(1)
