"""Replay the host's wrist commands, without simulating the physical stick."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import rink

LOW = np.array([-25, -92.5], "f")
HIGH = np.array([80, 92.5], "f")


def apply(start, command, override):
    """Apply one 30 Hz command. Arrays end in (roll, pitch, yaw).

    The override is indexed by physics tick first, then the batch or player
    axes, then (mask, roll, pitch, yaw). The target can be masked per tick.
    The game uses the same mask for the whole interval on a given player.
    """
    p = np.asarray(start, dtype="<f4").copy()
    command = np.asarray(command, dtype="<f4")
    w = np.asarray(override, dtype="<f4")
    n = len(w)
    if p.shape != command.shape or p.shape[-1] != 3 or not 1 <= n <= 10 or w.shape != (n, *p.shape[:-1], 4):
        raise ValueError("Inconsistent wrist arrays")
    # Keep both endpoints through interpolation. Rounding the difference
    # first can move a half mouse count across the tie on the next tick.
    old = p[..., 1:].astype(np.float64)
    delta = command[..., 1:].astype(np.float64) - old
    out = np.empty((n, *p.shape), dtype="<f4")
    for k, row in enumerate(w):
        masked = row[..., 0] > 0
        roll = np.where(masked, row[..., 1], command[..., 0])
        p[..., 0] += np.sign(roll - p[..., 0])
        aim = p[..., 1:]
        interpolated = (old + delta * np.float32((k + 1) / n)).astype(np.float32)
        target = np.where(masked[..., None], row[..., 2:], interpolated)
        # Unity rounds a half to even. Keep the launch offset rather than rounding absolute angles.
        aim += np.rint((target - aim) * np.float32(10)) * np.float32(0.1)
        np.clip(aim, LOW, HIGH, out=aim)
        out[k] = p
    return out


def wrist(roll, angles):
    return np.concatenate((roll[..., None], angles), axis=-1).astype("<f4", copy=False)


def decode(tape, *, rollout=False):
    """Reconstruct all 100 Hz inputs from each observed 30 Hz start independently.

    Use rollout=True for no corrections after the launch. By default each interval reads the current decision, its overrides and the state
    before the decision only. It never reads a physical tick or a future pose.
    """
    u = tape["commands"][:, :, 5:8]
    w = tape["wrists"]
    initial = wrist(tape["b"][0, :, 35], tape["extra"][0, :, :2])
    at = (10 * np.arange(len(u) + 1) + 1) // 3
    if len(w) != at[-1]:
        raise ValueError("Unexpected clock")
    out = np.empty((*w.shape[:-1], 3), dtype="<f4")
    if rollout:
        current = initial
        for k, (start, stop) in enumerate(zip(at[:-1], at[1:], strict=True)):
            out[start:stop] = apply(current, u[k], w[start:stop])
            current = out[stop - 1]
        return out
    initial = wrist(tape["b"][:-1, :, 35], tape["extra"][:-1, :, :2])
    if len(initial) != len(u):
        raise ValueError("Unexpected number of poses")
    for n in (3, 4):
        i = np.flatnonzero(np.diff(at) == n)
        ticks = at[i][None, :] + np.arange(n)[:, None]
        out[ticks] = apply(initial[i], u[i], w[ticks])
    return out


def compare(tape, *, rollout=False):
    """Per-player error at every physics tick. Dead roster slots are excluded."""
    slots = tape["b"][0, :, 0] != 0
    bodies = tape["ticks"][:, 19:619].reshape(-1, 10, 60)
    return (decode(tape, rollout=rollout)[:, slots] - bodies[:, slots][:, :, [35, 48, 49]]).reshape(-1, 3)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("pack", choices=[*rink.MATCHES, "all", "lines"], default="gather-1v1", nargs="?")
    p.add_argument("--dir", type=Path, default=rink.DEFAULT)
    p.add_argument("--fetch", action="store_true")
    p.add_argument(
        "--rollout", action="store_true", help="Use only the first state and the requested actions."
    )
    args = p.parse_args()
    groups = {"all": rink.PACKS, "lines": rink.LINES}
    for name in groups.get(args.pack, [args.pack]):
        err = np.abs(
            np.vstack(
                [
                    compare(a, rollout=args.rollout)
                    for _, _, a in rink.readings(name, args.dir, fetch=args.fetch)
                ]
            )
        )
        print(
            name,
            len(err),
            "player ticks",
            int(np.sum(err[:, 0] != 0)),
            "roll errors",
            int(np.sum(err[:, 1:].max(1) > 0.0001)),
            "angle mismatches",
            err.max(0),
        )


if __name__ == "__main__":
    main()
