"""Forecast where a 1.2 second skating plan goes in traffic.

Numeric NumPy inference for the two original Relay 8 traffic networks.
See TRAFFIC.md for input coordinates, timings and limitations.
"""

from functools import lru_cache
from pathlib import Path
import numpy as np
from phl_brains.ctu.geometry import flat, length, body_axes, board, blade
from examples.release import _read

TIME = np.arange(1, 10, dtype="f") * (4.0 / 30.0)
DIGEST = "6aae720040e6cb22eeba21cf836ca0634f00a0b8b0a0df9069e59cc62f823b82"
UNIT = (0.18 + TIME**1.35 * 2.1).astype("f")
N = 9
WIDTH = 62
OUTPUT = (
    "across",
    "ahead",
    "side",
    "nose",
    "vx",
    "vz",
    "speed",
    "distance",
    "room",
    "miss",
    "board",
    "net",
    "contact",
    "pinned",
    "slow",
    "free",
    "moving",
    "clear",
    "stagger",
)


def right_axis(front):
    return np.stack((front[..., 1], -front[..., 0]), -1)


def net(p):
    """Signed clearance and direction to a rectangular net envelope."""
    away = p.copy()
    away[..., 1] -= np.where(away[..., 1] >= 0, 40.72, -40.72)
    h = np.abs(away) - np.array([1.68, 0.86], "f")
    protrude = np.maximum(h, 0.0)
    g = length(protrude)
    distance = h.max(-1).clip(max=0.0) + g
    normal = np.stack([h[..., 0] > h[..., 1], h[..., 0] <= h[..., 1]], axis=-1)
    r = np.where(g[..., None] < 0.001, normal, protrude / g[..., None].clip(0.001))
    return distance, np.where(away < 0, r, -r)


def scene(delayed):
    """Take positions and velocities from an N x 10 x 48 delayed CTU roster."""
    if delayed.ndim != 3 or delayed.shape[1:] != (10, 48) or not np.isfinite(delayed).all():
        raise ValueError("Expected a batch of ten-player poses")
    rows = np.concatenate(
        [
            delayed[..., :3],
            flat(delayed[..., 4:7]),
            flat(delayed[..., 11:14]),
            body_axes(delayed)[1],
            flat(blade(delayed)[0]),
        ],
        -1,
    )
    return np.where((delayed[..., 0] != 0)[..., None], rows, 0.0).astype("f")


def features(b, seen, actor, keys, path, look, age):
    """Predict relative geometry along candidate paths, including blockers."""
    if not np.isfinite(age) or age < 0.099999:
        raise ValueError("Other skaters must be at least 100 ms old")
    if keys.ndim != 4 or not np.issubdtype(actor.dtype, np.integer):
        raise ValueError("Expected an integer roster index per batch row and a batch of plans")
    a, h = keys.shape[:2]
    if b.shape != (a, 48) or actor.shape != (a,) or not np.isin(actor, np.arange(10)).all() or not a or not h:
        raise ValueError("Invalid actor batch")
    if path.shape != (a, h, N, 2) or look.shape != path.shape or seen.ndim != 3 or seen.shape[2] < 11:
        raise ValueError("Expected matching paths and directions")
    if keys.shape != (a, h, N, 5) or seen.shape[:2] != (a, 10):
        raise ValueError("Inconsistent roster")
    nose = body_axes(b)[1]
    right = right_axis(nose)
    origin = flat(b[:, 4:7])[:, None, None]
    speed = flat(b[:, 11:14])[:, None, None]

    def head(z, v):
        return np.concatenate([np.broadcast_to(v, (a, h, 1, v.shape[-1])), z], 2)

    p = head(path, origin)
    facing = head(look, nose[:, None, None])
    control = head(keys, b[:, None, None, [36, 37, 19, 20, 21]])
    vel = head(np.diff(p, axis=2) * 7.5, speed)
    desire = facing * control[..., 1:2] + right_axis(facing) * control[..., :1]
    t = np.r_[0.0, TIME].astype("f")

    def dot(x, y):
        return (x * y).sum(-1)

    def local(x):
        return dot(x, right[:, None, None]), dot(x, nose[:, None, None])

    active = (seen[..., 0] != 0) & (actor[:, None] != np.arange(10))
    dt = t[None, :, None, None] + np.float32(age)
    people = seen[:, None, :, 3:5] + dt * seen[:, None, :, 5:7]
    dist = people[:, None] - p[..., None, :]
    r = np.where(active[:, None, None], dot(dist, dist), 8.0e3)
    # Well separated players have effectively zero influence. The second
    # player can still close the first escape route in a crowded spot.
    order = np.argsort(r, axis=-1)

    def skater(k):
        j = order[..., k]
        other = seen[np.arange(a)[:, None, None], j]
        shift = people[np.arange(a)[:, None, None], np.arange(N + 1)[None, None], j] - p
        radius = length(shift)
        unit = shift / radius[..., None].clip(0.10)
        v = other[..., 5:7]
        fade = (
            np.exp(-np.maximum(0.0, radius - 0.7) * 0.59) * (other[..., 0] != 0) * (actor[:, None, None] != j)
        )
        axis = other[..., 7:9]
        close = dot(unit, vel - v)
        time = (dot(shift, vel - v) / (dot(vel - v, vel - v) + 0.03)).clip(0.0, 0.65)
        near = length(shift + (v - vel) * time[..., None])
        blade = other[..., 9:11] - other[..., 3:5]
        values = [
            1.0,
            *local(unit),
            *local(v / 8.0),
            dot(facing, unit),
            dot(desire, unit),
            dot(axis, unit),
            close / 7.0,
            (other[..., 0] == b[:, None, None, 0]),
            other[..., 2],
            np.exp(-1.7 * near),
            time * 2.0,
            dot(right_axis(unit), vel - v) / 8.0,
            dot(blade, unit) / 2.0,
            dot(facing, axis),
        ]
        return [fade * x for x in values]

    def hard(d, v):
        fade = np.exp(-0.57 * d.clip(0.0, 100.0))
        vals = [*local(v), dot(facing, v), dot(desire, v), dot(vel, v) / 8.0]
        return [d / 3.0, fade] + [x * fade for x in vals]

    rail, axis = board(p.reshape(-1, 2))
    x = [
        *local((p - origin) / 5.0),
        *local(facing),
        *local(vel / 9.0),
        length(vel) / 9.0,
        *np.moveaxis(control, -1, 0),
        b[:, None, None, 15] / 3.0,
        b[:, None, None, 17],
        t[None, None],
        *hard(rail.reshape(p.shape[:-1]), axis.reshape(p.shape)),
        *hard(*net(p)),
        *skater(0),
        *skater(1),
        length(vel - speed) / 10.0,
    ]
    z = np.stack(np.broadcast_arrays(*x), -1)
    if z.shape != (a, h, N + 1, WIDTH) or not np.isfinite(z).all():
        raise ValueError("Wrong geometry " + str(z.shape))
    return z.astype("f").clip(-3.5, 3.5)


def signature():
    """Fixed layer sizes. Files are arrays of numbers with no executable objects."""
    sizes = {"menu": (37, 9, 5)}
    for p in ("a", "b"):

        def layer(name, shape):
            sizes[p + "." + name + ".weight"] = shape
            sizes[p + "." + name + ".bias"] = (shape[0],)

        for entry in ("x", "initial"):
            layer(entry + ".0", (56, 62))
            layer(entry + ".1", (56,))
            if entry == "x":
                layer("x.3", (56, 56))
        layer("links", (56, 56))
        if p == "a":
            for param in ("weight", "bias"):
                for loc in ("ih", "hh"):
                    sizes[f"a.history.{param}_{loc}_l0"] = (168, 56) if param == "weight" else (168,)
        else:
            for n in (0, 2, 4):
                layer("history." + str(n), (56, 56, 3))
        layer("results.0", (112, 168))
        layer("results.2", (19, 112))
    return {k: ("<f4", shape) for k, shape in sizes.items()}


@lru_cache(1)
def parameters():
    return _read(Path(__file__).with_name("traffic.npz"), DIGEST, signature())


def menu():
    """37 legal keyboard proposals from the original recovery library, each nine four-decision steps."""
    return parameters()["menu"].copy()


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x.clip(-40.0, 40.0)))


def silu(x):
    return x * sigmoid(x)


def predict(x, *, part="a"):
    """Return normalized motion and event probabilities. See OUTPUT and TRAFFIC.md."""
    if part not in ("a", "b") or x.ndim != 4 or x.shape[-2:] != (N + 1, WIDTH) or not np.isfinite(x).all():
        raise ValueError("Use a finite feature batch from features() and model a or b")
    par = parameters()

    def get(k):
        return par[part + "." + k]

    def dense(z, k):
        return z @ get(k + ".weight").T + get(k + ".bias")

    def normalized(z, k):
        d = z - z.mean(-1, keepdims=True)
        u = d / np.sqrt((d * d).mean(-1, keepdims=True) + np.float32(1.0e-5))
        return u * get(k + ".weight") + get(k + ".bias")

    def group(z, k):
        return silu(normalized(dense(z, k + ".0"), k + ".1"))

    z = x.astype("f", copy=False).reshape(-1, 10, 62)
    state = group(z[:, 0], "initial")
    v = dense(group(z[:, 1:], "x"), "x.3")
    anchor = np.broadcast_to(dense(state, "links")[:, None], v.shape)
    if part == "a":
        raw = v @ get("history.weight_ih_l0").T + get("history.bias_ih_l0")
        history = []
        for i in range(N):
            q = state @ get("history.weight_hh_l0").T + get("history.bias_hh_l0")
            r, keep = np.split(sigmoid(raw[:, i, :112] + q[:, :112]), 2, axis=1)
            proposal = np.tanh(raw[:, i, 112:] + r * q[:, 112:])
            state = proposal + keep * (state - proposal)
            history.append(state)
        ctx = np.stack(history, 1)
    else:
        ctx = v + anchor
        for n, dilation in [(0, 1), (2, 2), (4, 2)]:
            pad = np.pad(ctx, ((0, 0), (2 * dilation, 0), (0, 0)))
            weights = get(f"history.{n}.weight")
            stack = np.concatenate([pad[:, dilation * j : dilation * j + N] for j in range(3)], -1)
            w = np.ascontiguousarray(weights.transpose(0, 2, 1).reshape(56, 168))
            ctx = stack @ w.T + get(f"history.{n}.bias")
            if n != 4:
                ctx = silu(ctx)
    y = dense(silu(dense(np.concatenate([ctx, v, anchor], axis=-1), "results.0")), "results.2")
    y[..., 10:] = sigmoid(y[..., 10:])
    return y.reshape(*x.shape[:2], N, len(OUTPUT))


def utility(z):
    """Original preference for mobile, unblocked routes. This is not a goal probability."""
    if z.shape[-2:] != (N, len(OUTPUT)):
        raise ValueError("Expected one or more 9-step forecasts")
    speed, distance, room, error = np.moveaxis(z[..., 6:10], -1, 0)
    rail, cage, body, pinned, slow, free, moving, clear, down = np.moveaxis(z[..., 10:], -1, 0)
    move = 0.39 * speed + 0.25 * distance + 0.37 * room + 0.18 * moving - 0.10 * error
    useful = 0.27 * free + 0.52 * clear
    stuck = 0.45 * pinned + 0.31 * slow + 0.16 * rail + 0.27 * cage + 0.19 * down
    trapped = body * (1.0 - 0.84 * moving) * 0.14
    clock = np.array([0.025, 0.04, 0.058, 0.075, 0.097, 0.119, 0.148, 0.193, 0.245], "f")
    return ((move + useful - stuck - trapped) * clock).sum(-1)


def adjusted(path, front, z):
    """Map the learned relative position residual back into rink coordinates."""
    if path.shape != z.shape[:-1] + (2,) or front.shape != (len(z), 2):
        raise ValueError("Expected shape (batch,2) for the current facing")
    right = right_axis(front)
    delta = z[..., :1] * right[:, None, None] + z[..., 1:2] * front[:, None, None]
    return path + delta * UNIT[None, None, :, None]


def visible(obs, prev, spin):
    """Rebuild the parts of the public view used by the two traffic networks.

    Coordinates point in the team's attacking direction. Yaw of other people
    is absent from the compact inputs. Use their delayed blade and velocity as
    a facing estimate, with no hidden poses or future commands.
    """
    from phl_brains.sensors import PEOPLE
    from . import FEATURES

    obs = np.asarray(obs, dtype="f")
    if obs.shape != (len(FEATURES),) or not np.isfinite(obs).all() or not np.isfinite(spin):
        raise ValueError("Expected one valid skater row and a finite yaw rate")
    if obs[10] not in (-1, 1) or abs(float(np.hypot(obs[13], obs[14])) - 1.0) > 0.01:
        raise ValueError("Only active skaters have a view")
    if np.shape(prev) != (2,) or not np.isin(prev, [-1, 0, 1]).all():
        raise ValueError("Previous controls must be one strafe and one drive")
    p = obs[11:13]
    r, f = obs[13:15]
    right = np.array([f, r], "f")
    front = np.array([-r, f], "f")
    own = np.zeros((1, 48), "f")
    own[0, :2] = [1, obs[10]]
    own[0, [4, 6]] = p
    own[0, [11, 13]] = right * obs[3] + front * obs[4]
    own[0, 15] = spin
    own[0, 17] = obs[5]
    own[0, 19:22] = obs[6:9]
    own[0, 36:38] = prev[:2]
    angle = np.arctan2(-r, f) / 2.0
    own[0, [8, 10]] = np.sin(angle), np.cos(angle)
    persons = obs[44:].reshape(9, 12)
    out = np.zeros((1, 10, 11), "f")
    for j, (name, peer) in enumerate(zip(PEOPLE, persons, strict=True), 1):
        if peer[2] >= 119.9:
            continue
        person = out[0, j]
        person[0] = 1 if name.startswith("mate") or name == "our_goalie" else -1
        person[2] = float("goalie" in name)
        person[3:5] = p + peer[0] * right + peer[1] * front
        person[5:7] = peer[4] * right + peer[5] * front
        person[9:11] = p + peer[6] * right + peer[7] * front
        aim = person[9:11] - person[3:5] + 0.11 * person[5:7]
        person[7:9] = aim / np.maximum(0.1, length(aim))
    return own, out


@lru_cache(1)
def skating():
    from examples.flow import weights

    return weights("skate")


def forecast(obs, candidates, *, previous=(0.0, 0.0), spin=0.0):
    """Score candidate sequences of 9 x 5 skating controls in the compact view.

    Each row of a candidate lasts four controller decisions. Pass the previous
    strafe and drive and estimate spin as the signed change in heading per second.
    The returned positions are metres in the same team coordinates as x and z.
    """
    from examples.flow import forecast as movement

    obs = np.asarray(obs, dtype="f")
    own, people = visible(obs, previous, spin)
    u = np.asarray(candidates, dtype="f")
    if (
        u.ndim != 3
        or u.shape[1:] != (N, 5)
        or not len(u)
        or not np.isin(u[:, :, :2], [-1, 0, 1]).all()
        or not np.isin(u[:, :, 2:], [0, 1]).all()
    ):
        raise ValueError("Expected a set of 9 by 5 legal movement plans")
    count = len(u)
    rb = obs[13]
    fb = obs[14]
    phase = round(30 * float(obs[0])) % 3
    q = np.broadcast_to(np.array([obs[3], obs[4], spin, obs[5], *previous[:2], *obs[6:9]], "f"), (count, 9))
    path = np.zeros((count, N, 2), "f")
    face = np.zeros_like(path)
    heading = np.full(count, np.arctan2(-rb, fb), "f")
    p = np.broadcast_to(obs[11:13], (count, 2)).copy()
    for i in range(N):
        a = np.broadcast_to(u[:, i, None], (count, 4, 5))
        q, step, turn = movement.update(skating(), q, np.full(count, (phase + i) % 3), a)
        co, si = np.cos(heading), np.sin(heading)
        p[:, 0] += co * step[:, 0] + si * step[:, 1]
        p[:, 1] += co * step[:, 1] - si * step[:, 0]
        heading += turn
        path[:, i] = p
        face[:, i, 0] = np.sin(heading)
        face[:, i, 1] = np.cos(heading)
    x = features(own, people, np.array([0]), u[None], path[None], face[None], 0.10)
    pred = np.stack([predict(x, part=k)[0] for k in ("a", "b")])
    values = utility(pred)
    avg = pred.mean(0)
    corrected = adjusted(path[None], body_axes(own)[1], avg[None])[0]
    return dict(clear=path, face=face, estimates=avg, positions=corrected, values=values)
