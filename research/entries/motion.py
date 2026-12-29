"""Where the skater had time to shoot, and what the hands did around a moving puck."""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from examples.craft import shifts
from examples.pulse.player import aperture, window, PLANS
from phl_brains.ctu import geometry, skater


def opportunities(tape, leg, actor):
    # The house request is not needed for either pose test. The keys in a tape are
    # the final controls, so we deliberately do not feed them in as a prediction.
    states = tape["b"][:-1]
    disk = tape["f"][:-1, 4:10]
    roles = np.asarray(leg["roles"])
    reads = [
        skater.view(b, b, p, roles, actor, np.zeros(12, "f"), k, 900)
        for k, (p, b) in enumerate(zip(disk, states))
    ]
    seen = np.asarray(
        [
            x["close_control"]
            and not x["fallen"]
            and x["goal.distance"] <= 23.5
            and x["goal.ahead"] > 1
            and aperture(x) > 5
            for x in reads
        ],
        bool,
    )
    tight = np.asarray(
        [
            x["stick.gap"] < 0.65
            and x["puck.ahead"] > -0.35
            and x["puck.height"] < 0.32
            and np.hypot(x["puck.vr"] - x["vr"], x["puck.vf"] - x["vf"]) < 4.6
            for x in reads
        ]
    )
    offered = np.asarray([window(x, PLANS["quick"]) for x in reads])
    return seen, seen & tight, seen & offered


def movement(tape, actor):
    player = tape["b"][:-1, actor]
    puck = tape["f"][:-1, 4:10]
    tip = geometry.blade(player)[0]
    gap = geometry.length(tip - puck[:, :3])
    slip = geometry.length(geometry.flat(puck[:, 3:6] - player[:, 11:14]))
    close = (gap < 0.88) & (slip < 8.0) & (puck[:, 1] < 0.5) & (player[:, 3] < 0.5)
    axes = geometry.body_axes(player)
    local = geometry.vector(geometry.flat(tip - player[:, 4:7]), *axes)
    relative = np.column_stack((local, tip[:, 1]))
    side = geometry.vector(geometry.flat(puck[:, :3] - player[:, 4:7]), *axes)[:, 0]
    return close, relative, side


def spans(close, tip, puck):
    # Nineteen positions delimit 18 intervals, or 600 ms. Start every 100 ms.
    starts = np.arange(0, len(close) - 18, 3)
    ix = starts[:, None] + np.arange(19)
    ix = ix[close[ix].sum(1) >= 16]
    blade = tip[ix]
    path = np.linalg.norm(np.diff(blade, axis=1), axis=2).sum(1)
    cross = (puck[ix].min(1) < -0.25) & (puck[ix].max(1) > 0.25)
    return np.column_stack((np.ptp(blade[:, :, 0], axis=1), path, cross))


def summarize(name, folder):
    lengths = []
    frames = []
    for j, leg, t in shifts.readings(name, folder):
        actor = 0 if j % 2 else 5
        seen, tight, ready = opportunities(t, leg, actor)
        frames.append([seen.sum(), tight.sum(), ready.sum()])
        lengths.append(spans(*movement(t, actor)))
    span = np.concatenate(lengths)
    if not len(span):
        raise ValueError("No sustained carry in this set")
    return np.sum(frames, axis=0) / 30, len(span), np.median(span[:, :2], axis=0), np.mean(span[:, 2])


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, default=shifts.DEFAULT)
    args = p.parse_args()
    print(
        "Skating and hands · in view (s) · tight (s) · shot pose (s) · windows · blade span and travel (m) · crossed"
    )
    for name in shifts.PACKS:
        seconds, n, distances, rate = summarize(name, args.dir)
        print(name, *seconds.round(2), n, *distances.round(2), f"{rate:.1%}")


if __name__ == "__main__":
    main()
