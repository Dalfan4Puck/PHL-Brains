"""Learn skating alternatives in small, verified CTU batches on public practice starts.

A scene has ten branches. Only the first eight movement choices differ.
The same wrist controller observes the actual outcome of its own movements.
"""

import sys
from pathlib import Path
from time import monotonic

import numpy as np

from phl_brains.ctu import geometry, protocol, score
from research.brain.starts import frame
from research.flight.local import open_ice

from .roll import D, local
from .steer import steer
from .turn import state
from .value import Value
from .wrist import Nerve


def choices(prev):
    # Restrict the search to real movement keys. Side mirrored at inference.
    m = np.array(
        [
            [side, y, sp, pivot, br]
            for y, sp, pivot, br in [(1, 0, 0, 0), (1, 1, 0, 0), (1, 0, 1, 0), (0, 0, 0, 0), (0, 0, 1, 1)]
            for side in (0, -1, 1)
        ],
        dtype="f",
    )
    return np.vstack((prev, m))


def scene(b, f, foot):
    x, _ = local(b, f, geometry.body_axes(b)[1], foot)
    r, g = geometry.body_axes(b)
    p = b[[4, 6]]
    _, n = geometry.board(p[None])
    return state(x, r @ n[0], g @ n[0], b[17])


def play(ice, brain, crit, b, f, aim, moves, fallback, span=8):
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
    prefix = scene(b[0], f, foot)
    hd = geometry.body_axes(b[0])[1]
    for j in range(D):
        foot = moves if j < span else fallback
        x, hd = local(pose.b[0] if j else b[0], pose.f if j else f, hd, foot)
        target = brain.all(x)[:, 0].mean(0)
        cmd = steer(crit, x, last * flip, target)[0] * flip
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
    b_end = state[-1, 0]
    turn = geometry.body_axes(b[0])[1] @ geometry.body_axes(b_end)[1]
    dist = geometry.board(state[:, 0][:, [4, 6]])[0]
    dir0 = geometry.body_axes(b[0])
    advance = b_end[[4, 6]] - b[0, [4, 6]]
    returns = np.r_[
        outcome,
        dist.min(),
        dist[-1],
        turn,
        dir0[0] @ advance,
        dir0[1] @ advance,
        (own & (speed > 3.0) & (approach < 0.55)).sum(),
        np.max(speed[:9]) - np.min(speed[-12:]),
        b_end[17],
        (state[:, 0, 3] > 0.5).sum(),
    ]
    return prefix.astype("f"), returns.astype("f"), history.astype("f")


def batch(here, folder, count, skip):
    root = folder / f"{skip:04d}-{skip + count:04d}"
    if (root / "verified.txt").is_file():
        return
    root.mkdir(parents=True, exist_ok=False)
    model = Nerve(here / "nerve1.npz")
    critic = Value(here / "value1.npz")
    with np.load(here / "practice_offer1.npz", allow_pickle=False) as z:
        bodies, pucks, m = z["body"], z["puck"], z["coords"]
    ix = np.random.default_rng(710).permutation(np.flatnonzero(m[:, 0] <= 40))[skip : skip + count]
    started = monotonic()
    session = root / "sim"
    with open_ice(session) as ice:
        recent = 0
        for j, ex in enumerate(ix):
            save = root / f"{int(ex):04d}.npz"
            rng = np.random.default_rng(810 + int(ex) * 199)
            b = np.zeros((10, 48), "f")
            b[0] = bodies[ex, -1]
            if frame(b[0, 4], b[0, 6]) < 0.45:
                print("invalid start inside or against cage", ex, flush=True)
                continue
            aim = protocol.angles(b)
            f = np.zeros(12, "f")
            f[4:10] = pucks[ex]
            old = b[0, [36, 37, 19, 20, 21]].copy()
            if rng.random() < 0.68:
                f[[7, 9]] += rng.normal(0, 2.0) * geometry.body_axes(b[0])[0]
            # After 8 decisions the same continuation is used for every branch.
            available = choices(old)
            starts = rng.choice(np.arange(1, len(available)), 9, replace=False)
            mix = available[np.r_[0, starts]]
            same = old if rng.random() < 0.65 else available[rng.integers(1, 10)]
            trial = [play(ice, model, critic, b, f, aim, foot, same) for foot in mix]
            x, s, h = map(np.stack, zip(*trial))
            assert np.all(x[:, :15] == x[0, :15])
            with save.with_suffix(".tmp").open("wb") as temp:
                np.savez_compressed(temp, x=x, score=s, trace=h, coord=m[ex])
            save.with_suffix(".tmp").replace(save)
            recent += 1
            if recent <= 2 or recent % 25 == 0:
                print(
                    "group",
                    j + 1,
                    ex,
                    "base",
                    s[0, 3],
                    "best",
                    s[:, 3].max(),
                    "rate",
                    round((monotonic() - started) / recent, 2),
                    flush=True,
                )
    total = ice.certify()
    if total != recent * 1350:
        raise ValueError("Unexpected physics tick count")
    print("verified", total, flush=True)
    (root / "verified.txt").write_text(str(total))


def chunks(limit):
    if limit < 1 or limit > 2400:
        raise ValueError("Expected 1 to 2400 practice scenes")
    # Preserve the original two training ranges, including the short block at 784.
    for lo, hi in ((0, min(limit, 792)), (792, limit)):
        for left in range(lo, hi, 196):
            yield left, min(hi, left + 196)


if __name__ == "__main__":
    here, dest = map(Path, sys.argv[1:3])
    limit = int(sys.argv[3])
    for a, b in chunks(limit):
        if (dest / "pause").exists():
            break
        batch(here, dest, b - a, a)
