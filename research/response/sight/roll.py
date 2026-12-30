"""Local reinforcement collection. The same true reception is attempted with smooth
perturbations to the learned feedback. Only the current pose drives the wrist.
No live game. Practice starts and records stay in local/. Inputs exclude hit labels.
"""

import sys
from pathlib import Path
from time import monotonic

import numpy as np

from examples.craft.forward import bound
from phl_brains.ctu import geometry, protocol, score
from research.brain.starts import frame
from research.flight.local import open_ice

from .wrist import Nerve

D = 24


def local(b, f, hd, feet):
    h = b[1]
    r, g = geometry.body_axes(b)
    tp, tv = geometry.blade(b)
    v = b[[11, 13]]

    def rot(q):
        return r @ q, g @ q

    p = f[4:10]
    return np.array(
        [
            *rot(p[[0, 2]] - b[[4, 6]]),
            p[1],
            *rot(tp[[0, 2]] - b[[4, 6]]),
            tp[1],
            *rot(p[[3, 5]] - v),
            p[4],
            *rot(tv[[0, 2]] - v),
            *rot(v),
            np.clip(30 * (g[0] * hd[1] - g[1] * hd[0]), -5.8, 5.8) * h,
            min(6.0, 13.5 - np.linalg.norm(np.maximum(0.0, abs(b[[4, 6]]) - [9.0, 33.0]))),
            feet[0] * h,
            *feet[1:5],
        ],
        "f",
    ), g


def controls(rng, n):
    # Whole hand, not a new random direction at every frame. Antithetic pairs.
    eps = np.zeros((n, D, 4), "f")
    for k in range(1, n, 2):
        m = rng.normal(size=(4, 4))
        m *= np.array([1.75, 4.0, 7.5, 0.78])
        if k == 1:
            m[:] = [0.0, 0.0, 0.0, 0.95]
        if k == 3:
            m[:] = [0.0, 3.3, 0.0, 0.0]
        if k == 5:
            m[:] = [0.0, 0.0, 5.6, 0.0]
        if k == 7:
            m[:] = [2.4, 0.0, 0.0, 0.0]
        for col in range(4):
            eps[k, :, col] = np.interp(np.arange(D), [0, 5, 11, 19], m[:, col])
        if k + 1 < n:
            eps[k + 1] = -eps[k]
    return eps


def play(ice, brain, b, f, aim, moves, eps, verbose=False):
    start = ice.begin(f, b, np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], "f"), aim)
    if np.max(abs(start.f[4:10] - f[4:10])) > 0.028 or np.linalg.norm(start.b[0, 4:7] - b[0, 4:7]) > 0.003:
        raise ValueError("Opening not restored")
    pose = start
    raw = []
    samples = [pose]
    ctl = pose.hold()
    last = ctl[0, 5:8].copy()
    foot = moves.copy()
    h = b[0, 1]
    flip = np.array([h, 1.0, h])
    rows = []
    hd = geometry.body_axes(b[0])[1]
    for j in range(D):
        x, hd = local(pose.b[0] if j else b[0], pose.f if j else f, hd, foot)
        target = brain.all(x)[:, 0].mean(0)
        pitch = target[0] + eps[j, :3] + eps[j, 3] * (target[1] - target[0])
        cmd = bound(last, pitch * flip)
        rows.append(np.r_[x, last * flip, cmd * flip, target[0], target[1]])
        ctl[0, :5] = foot
        ctl[0, 5:8] = cmd
        last = cmd
        pose, block = ice.interval(protocol.timing(j), ctl)
        raw.append(block)
        samples.append(pose)
    z = np.concatenate(raw)
    state, touch = score.samples(samples, z)
    own = score.custody(z[:, 4:10], state, touch) == 0
    contact = (touch[:, 0, 0] > 0.5) & (touch[:, 0, 1] > 0.003)
    speed = np.linalg.norm(state[:, 0][:, [11, 13]], axis=1)
    progress = np.linalg.norm(state[:, 0][:, [4, 6]] - b[0, [4, 6]], axis=1)
    approach = np.linalg.norm(geometry.blade(state[:, 0])[0] - z[:, 4:7], axis=1)
    idx = np.flatnonzero(contact & own)
    first = int(idx[0]) if len(idx) else len(z)
    held = int(np.argmax(np.r_[~own[first:], True]))
    longest = max(
        (r - l for l, r in np.flatnonzero(np.diff(np.r_[False, own, False])).reshape(-1, 2)), default=0
    )
    strength = touch[:, 0, 1]
    outcome = np.array(
        [
            first,
            held,
            longest,
            own.sum(),
            (own & (speed >= 4.0)).sum(),
            own[-12:].sum(),
            contact.sum(),
            (touch[:, 0, 5] > 0).sum(),
            speed[-1],
            progress[-1],
            strength.sum(),
            np.mean(np.exp(-2.1 * approach)),
        ],
        "f",
    )
    history = np.column_stack((own, contact, speed, approach, strength))
    return np.array(rows, "f"), outcome, history.astype("f")


def main(here, tag, pairs, groups, skip=0, seed=719):
    if pairs != 15 or skip < 0 or groups <= 0:
        raise ValueError("Use 15 trials per reception and a positive number of groups")
    root = here / tag
    root.mkdir(exist_ok=True)
    model = Nerve(here / "nerve1.npz", refit=True)
    with np.load(here / "practice_offer1.npz", allow_pickle=False) as a:
        bodies, pucks, m = a["body"], a["puck"], a["coords"]
    ix = np.random.default_rng(seed).permutation(np.flatnonzero(m[:, 0] <= 40))[skip : skip + groups]
    started = monotonic()
    session = root / ("run-" + str(len(list(root.glob("run-*")))))
    with open_ice(session) as ice:
        recent = 0
        for j, example in enumerate(ix):
            if (root / "pause").exists():
                break
            save = root / f"{int(example):04d}.npz"
            if save.is_file():
                continue
            rng = np.random.default_rng(seed + int(example) * 9901)
            b = np.zeros((10, 48), "f")
            b[0] = bodies[example, -1]
            if frame(b[0, 4], b[0, 6]) < 0.45:
                print("Skipping skater too near the frame", example)
                continue
            aim = protocol.angles(b)
            f = np.zeros(12, "f")
            f[4:10] = pucks[example]
            foot = b[0, [36, 37, 19, 20, 21]].copy()
            # Keep the skater input constant across all alternatives.
            if rng.random() < 0.72:
                right, _ = geometry.body_axes(b[0])
                f[[7, 9]] += rng.uniform(-2.8, 2.8) * right
            result = []
            for v in controls(rng, pairs):
                result.append(play(ice, model, b, f, aim, foot, v))
            x, out, hist = map(np.stack, zip(*result))
            assert np.all(x[:, 0, :20] == x[0, 0, :20])
            with save.with_suffix(".tmp").open("wb") as f0:
                np.savez_compressed(f0, x=x, score=out, trace=hist, coord=m[example])
            save.with_suffix(".tmp").replace(save)
            recent += 1
            if recent <= 2 or recent % 25 == 0:
                print(
                    "group",
                    j + 1,
                    example,
                    "actual",
                    int(out[0, 3]),
                    "best",
                    int(out[:, 3].max()),
                    "s/group",
                    round((monotonic() - started) / recent, 3),
                    flush=True,
                )
    print("verified", ice.certify(), flush=True)


if __name__ == "__main__":
    main(
        Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), *(int(v) for v in sys.argv[5:])
    )
