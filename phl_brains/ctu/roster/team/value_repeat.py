from __future__ import annotations

import numpy as np

import phl_brains.ctu.roster.team.value_arm_data as arm
import phl_brains.ctu.roster.team.value_contact as contact
import phl_brains.ctu.roster.team.value_inputs as vi
import phl_brains.ctu.roster.team.value_mixed as mixed
import phl_brains.ctu.roster.team.value_release as release
import phl_brains.ctu.roster.team.value_space as space

PASS = 104

SHOT = 60

VIEW = 87


def paths(frame, scene, i, menu, pointer, spatial, age):
    if menu is None or not len(menu.options):
        return np.zeros((0, PASS), "f")
    n = len(menu.options)
    body = np.repeat(frame.b[None, i], n, 0)
    puck = np.repeat(frame.f[None, 4:10], n, 0)
    players = np.broadcast_to(scene, (n, *scene.shape))
    target = np.array([m.receiver for m in menu.options], int)
    high = np.array([hasattr(m, "high") for m in menu.options], "f")
    table = np.repeat(menu.state[None], n, 0)
    features = space.proposed(spatial, puck, body, players, np.full(n, i), target, menu.moves, age)
    movement = contact.descriptors(puck, body, players, target, menu.moves, age)
    extra = mixed.descriptors(table, menu.moves, pointer[0, target], high, features)
    return np.concatenate([extra, movement], 1)


def flights(frame, scene, i, offers, launch, age):
    if not len(offers):
        return np.zeros((0, SHOT), "f")
    rows = np.stack([p.record(frame.f[4:7]) for p in offers])
    body = np.repeat(frame.b[None, i], len(rows), 0)
    puck = np.repeat(frame.f[None, 4:10], len(rows), 0)
    players = np.broadcast_to(scene, (len(rows), *scene.shape))
    result = release.offers(launch, rows, body[:, 0], players, np.full(len(rows), i), age)
    return arm.shot_features(rows, body, puck, result)


def features(frame, scene, i, menu, shots, spatial, launch, intent, pointer, future, age=0.0, x=None):
    if x is None:
        x = vi.local(frame.f[None], frame.b[None, i], scene[None], [i], [age])["x"]
    view = arm.context(x, intent, future)
    passes = paths(frame, scene, i, menu, pointer, spatial, age)
    releases = flights(frame, scene, i, shots, launch, age)
    operators = np.asarray([0, 1, 2] + [3] * len(passes) + [4] * len(releases), np.int64)
    moves = np.zeros((len(operators), PASS), "f")
    moves[operators == 3] = passes
    moves[operators == 4, :SHOT] = releases
    if view.shape != (1, VIEW) or not np.isfinite(moves).all():
        raise ValueError("Changed branch features")
    return dict(view=view[0], moves=moves, operation=operators)
