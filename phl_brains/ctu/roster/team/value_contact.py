from __future__ import annotations

import numpy as np

import phl_brains.ctu.roster.team.value_inputs as vi
import phl_brains.ctu.roster.team.value_space as space
from phl_brains.ctu.roster.data import board, body_axes, flat, length, unit

CHANNELS = (
    "heading",
    "crossing",
    "wind",
    "angled",
    "pulse",
    "lateral",
    "arrival",
    "closing",
    "back",
    "lead",
    "side",
    "rise",
    "sweep",
    "reach",
    "shift",
    "gap",
    "offset",
    "turn",
    "lean",
    "moment",
    "stance",
    "escape",
    "control",
    "wrist",
    "stickTiming",
    "bodyClear",
    "bodyTiming",
    "stopping",
    "bracing",
    "rim",
    "intoRim",
    "driftToRim",
    "follow",
    "speedRoom",
    "check",
    "poke",
    "nextCheck",
    "nextPoke",
    "separation",
    "pressure",
    "cycle",
    "block",
    "counter",
    "backcheck",
)


def timing(offset, v):
    """Closest point of a free puck trajectory relative to the receiver."""
    when = (-vi.dot(v, offset) / vi.dot(v, v).clip(0.2)).clip(-0.25, 0.4)
    return (length(offset + v * when[:, None]), when)


def descriptors(puck, body, scene, receiver, moves, age=0):
    """Causal estimates of the incoming puck in the receiver's body axes.

    Flight uncertainty, a moving defender and the rounded boards may matter
    after a clean initial touch. Extrapolation is deliberately short.
    """
    if len(body) == 0:
        return np.zeros((0, len(CHANNELS)), "f")
    row = np.arange(len(body))
    side = body[:, 0]
    pos, tip, drift, hands = vi.delayed(scene, age)
    front = scene[row, receiver, 7:9]
    right = front[:, ::-1] * np.array([1.0, -1.0], "f") * scene[row, receiver, 1, None]
    own_right, own_front = body_axes(body)
    p = flat(puck[:, :3])
    q = space.recover(p, body, moves, side)
    eta = moves[:, 7] * 1.4
    velocity = 16.0 * (moves[:, 30, None] * own_front + moves[:, 31, None] * own_right)
    drag = (0.3 * vi.dot(q - p, unit(velocity)) / length(velocity).clip(0.2)).clip(0.0, 0.8)
    factor = np.maximum(np.exp(-0.3 * eta), 1.0 - drag)
    incoming = velocity * factor[:, None]
    skating = drift[row, receiver]
    relative = incoming - skating
    local_speed = length(relative)
    future = (eta / (1.0 + 0.28 * eta))[:, None, None]
    future_pos = pos + future * drift
    future_tip = tip + future * drift + 0.11 * (hands - drift)
    lead = q - future_pos[row, receiver]
    movement = q - future_tip[row, receiver]
    orientation = tip[row, receiver] - pos[row, receiver]
    slip = hands[row, receiver] - skating
    edge = board(q)
    how_close, when = timing(movement, relative)
    risk, body_time = timing(lead, relative)
    rival = scene[..., 0] == -side[:, None]
    next_spot = q + 0.37 * skating
    move_on = 0.34 * drift
    away = vi.nearest(length(future_pos - q[:, None]), rival)
    poke = vi.nearest(length(future_tip - q[:, None]), rival)
    away_next = vi.nearest(length(future_pos + move_on - next_spot[:, None]), rival)
    poke_next = vi.nearest(length(future_tip + move_on - next_spot[:, None]), rival)
    trip = q + 0.24 * incoming
    cover = vi.nearest(length(future_tip + 0.21 * drift - trip[:, None]), rival)
    distance = board(next_spot)[0]
    margin = np.minimum(away, poke)
    close = np.minimum(away_next, poke_next)
    cross = 1.0 / (1.0 + margin)
    turn = vi.dot(unit(orientation), unit(lead))
    target_front = vi.dot(front, unit(lead))
    read = vi.columns(
        vi.dot(front, unit(relative)),
        vi.dot(right, unit(relative)),
        vi.dot(front, skating) / 9.0,
        vi.dot(right, skating) / 9.0,
        vi.dot(front, relative) / 15.0,
        vi.dot(right, relative) / 15.0,
        length(incoming) / 17.0,
        local_speed / 15.0,
        vi.dot(unit(skating), unit(incoming)),
        vi.dot(front, lead) / 2.0,
        vi.dot(right, lead) / 2.0,
        vi.dot(front, movement) / 2.0,
        vi.dot(right, movement) / 2.0,
        length(lead) / 3.0,
        length(movement) / 3.0,
        how_close / 2.0,
        abs(length(lead) - 1.9),
        turn,
        target_front,
        vi.dot(unit(orientation), unit(relative)),
        vi.dot(right, orientation) / 2.0,
        vi.dot(front, orientation) / 2.0,
        vi.dot(slip, unit(relative)) / 3.0,
        length(slip) / 3.0,
        when / 0.3,
        risk / 2.0,
        body_time / 0.3,
        local_speed**2 / 225.0,
        local_speed * np.maximum(0.0, 1.0 - turn) / 15.0,
        edge[0] / 8.0,
        vi.dot(incoming, edge[1]) / 15.0,
        vi.dot(skating, edge[1]) / 9.0,
        distance / 8.0,
        (distance - edge[0]) / 3.0,
        away / 6.0,
        poke / 6.0,
        away_next / 6.0,
        poke_next / 6.0,
        (close - margin) / 3.0,
        cross,
        1.0 / (1.0 + close),
        cover / 6.0,
        local_speed * cross / 10.0,
        vi.dot(unit(lead), unit(skating)),
    )
    if read.shape[1] != len(CHANNELS) or not np.isfinite(read).all():
        raise ValueError("Invalid reception geometry")
    return read.astype("f")
