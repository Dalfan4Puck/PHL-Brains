"""How likely is a goal right now, for each of the 16 swings that Drive considers?

Drive's networks already know a lot about a swing. A straight-line layer on top of them says where the puck leaves the stick, when,
how fast and in which direction. Similar swings from the game show how far off that can be. Each of these possible flights has to
hit the net and pass the goalie. Only current sensors go in, and the goalie is the one the skater sees, 0.1 s old.
"""

import numpy as np

from examples.drive import choose
from examples.drive.features import features
from examples.pulse import release
from examples.release import moving
from phl_brains import FIELDS
from phl_brains.ctu.tracking import HALF, HEIGHT

from . import goalie as house

AT = {name: i for i, name in enumerate(FIELDS)}
LAG, SIMILAR, STEEP = .1, 200, 1.5          # the age of his picture, how many measured swings to compare with, widest angle


def rink(o):
    """The side from which the blade comes, the puck in rink axes, and a turn from the skater's axes to the rink's."""
    right, ahead = o[..., AT["attack_right"]], o[..., AT["attack_ahead"]]

    def turn(r, a):
        return r * ahead - a * right, r * right + a * ahead

    x, out = turn(o[..., AT["goal.right"]] - o[..., AT["puck.right"]], o[..., AT["goal.ahead"]] - o[..., AT["puck.ahead"]])
    return np.where(o[..., AT["goal.right"]] < o[..., AT["puck.right"]], 1., -1.), -x, out, turn


def sees(o):
    """The goalie in the skater's picture: sideways, out, and both speeds."""
    _, x, out, turn = rink(o)
    to = turn(o[..., AT["goalie.right"]] - o[..., AT["puck.right"]], o[..., AT["goalie.ahead"]] - o[..., AT["puck.ahead"]])
    vx, toward = turn(o[..., AT["goalie.vr"]], o[..., AT["goalie.vf"]])
    return np.stack([x + to[0], out - to[1], vx, -toward], -1)


def plain(o):
    """Thirteen numbers about skater, puck and blade, mirrored so that the blade always comes from the same side."""
    side, x, out, turn = rink(o)
    pairs = [turn(o[..., AT[a]], o[..., AT[b]]) for a, b in (
        ("vr", "vf"), ("puck.vr", "puck.vf"), ("puck.right", "puck.ahead"), ("stick.right", "stick.ahead"))]
    angle = np.arctan2(-x, out)
    return np.stack([v for a, b in pairs for v in (side * a, b)] + [
        side * o[..., AT["attack_right"]], o[..., AT["attack_ahead"]], np.minimum(out, 25) / 10, side * angle, np.abs(angle)], -1)


def deep(net, x):
    """The last hidden layer of one of Drive's networks."""
    z = np.clip((x - net["mu"]) / net["sd"], -5, 5)
    for i in (0, 2, 4):
        z = z @ net[f"{i}.weight"].T + net[f"{i}.bias"]
        z = z / (1 + np.exp(-np.clip(z, -36, 36)))
    return z


def one(nets, i):
    return {k: v[i] for k, v in nets.items()} if isinstance(nets, dict) else nets[i]


def layers(player, obs, arms, spin):
    """Starts x swings x inputs, one array for each pair of networks."""
    o = obs.astype("f")
    strike, power = features(o, arms, spin), release.inputs(o, arms, spin)
    state = np.repeat(plain(obs.astype(float))[:, None], arms.shape[1], 1)
    return [np.concatenate([deep(net, strike), deep(one(player.base.nets, i), power), state], -1).astype("f")
            for i, net in enumerate(player.strike)]


def forecast(w, known):
    """Degrees off the net's centre, ticks to the last touch, speed, rise, where it leaves the stick compared with the puck now
    (sideways, out), its height there, and the chance of a shot at all."""
    return np.mean([z @ w[f"{i}.w"] + w[f"{i}.c"] for i, z in enumerate(known)], 0)


def like(y, out):
    """Swings are similar when these are close."""
    return np.stack([y[..., 0] / 6, y[..., 7] * 3, y[..., 2] / 5, y[..., 1] / 4, np.broadcast_to(np.minimum(out, 14) / 3, y.shape[:-1])], -1)


def flights(y, miss, side, x, out):
    """Every way in which a swing may turn out: ticks, then where the puck leaves, its aim on the line, speed, rise and height."""
    aim, tick, speed, rise, across, back, height = np.moveaxis(y[..., None, :7] + miss, -1, 0)
    px, pout = x + side * across, np.maximum(out + back, .3)
    angle = np.radians(side * aim) + np.arctan2(-px, pout)
    to = np.where(np.abs(angle) < STEEP, px + pout * np.tan(np.clip(angle, -STEEP, STEEP)), 99.)
    return np.clip(tick, 5, 40) / 100, px, pout, to, np.maximum(speed, 6), rise, np.clip(height, .03, 1.5)


def chance(w, obs, known, keeper=None, lag=LAG, allowed=None):
    """Starts x swings: the chance to hit the open net, and the chance of a goal with the goalie in it.
    allowed(i) can name the measured swings that may be used for start i. We need it to test on games left out."""
    side, x, out, _ = rink(obs)
    y = forecast(w, known)
    empty, full = np.zeros(y.shape[:2]), np.zeros(y.shape[:2])
    for i in range(len(y)):
        rows = slice(None) if allowed is None else allowed(i)
        far = ((w["like"][rows][None].astype("f") - like(y[i], out[i])[:, None]) ** 2).sum(-1)
        near = np.argpartition(far, SIMILAR, 1)[:, :SIMILAR]
        t, px, pout, aim, speed, rise, height = flights(y[i], w["miss"][rows][near].astype(float), side[i], x[i], out[i])
        _, end = house.fly(np.hypot(aim - px, pout), speed, rise, height)
        good = w["shot"][rows][near] & (np.abs(aim) < HALF) & (end < HEIGHT)
        empty[i] = full[i] = good.mean(-1)
        if keeper is not None:
            he = house.later(keeper[i], (px, pout), t + lag, w)
            full[i] = (good * house.beaten(*house.beside(he, (px, pout), aim, speed, rise, height), w["rule"])).mean(-1)
    return empty, full


def best(w, player, x, old):
    """From the sensors and the wrist of one skater: the best of Drive's 16 swings, 13 x 3, and its chance of a goal."""
    obs = np.array([x[k] for k in FIELDS], float)
    obs[157:] = old[7], old[3], old[4]
    spin = np.array([30 * (old[0] * x["attack_ahead"] - old[1] * x["attack_right"])], "f")
    paths, o = choose.offer(obs)[None], obs[None]
    order, _ = choose.top(moving.predict(release.inputs(o.astype("f"), paths, spin), player.base.nets), o, paths)
    arms = paths[:, order[0]]
    keeper = sees(o) if 0 < x["goalie.distance"] < 100 else None
    full = chance(w, o, layers(player, o, arms, spin), keeper)[1][0]
    return arms[0, int(full.argmax())], float(full.max())
