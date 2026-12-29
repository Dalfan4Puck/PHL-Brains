"""Try stored or newly proposed shots in a local CTU training host."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from examples.retrieval.calibrate import TrainingIce
from phl_brains.ctu import geometry, install, score, series, tracking
from phl_brains.ctu.protocol import timing

from . import choose, load, measure, weights
from .motion import proposals, rank


def summarize(raw, frames):
    """Record the strongest contact and project the initial free flight."""
    _, taps = score.samples(frames, raw)
    puck = raw[:, 4:10]
    index = int(np.argmax(taps[:, 0, 1]))
    impulse = taps[index, 0, 1]
    hit = impulse > 0.003
    at = index
    while at < min(index + 3, len(puck) - 1) and puck[at + 1, 2] < 40.259:
        at += 1
    launch = puck[at]
    speed = geometry.length(launch[3:])
    change = geometry.length(launch[3:] - frames[0].f[7:10])
    aim = tracking.projection(launch, 1)
    x, y = aim if aim is not None else (100.0, 100.0)
    shot = hit and change >= 5 and speed >= 14 and launch[5] >= 7 and aim is not None and x < 100
    region = tracking.region(x, y) if shot else (False, False, False)
    tip, velocity = geometry.blade(np.stack([f.b[0] for f in frames]))
    peak = geometry.length(velocity).max()
    chord = geometry.length(np.diff(tip, axis=0)).max() * 30
    return np.array([hit, shot, *region, speed if hit else 0, change if hit else 0,
                     index + 1 if hit else -1, x, y, peak, chord, impulse])


def trial(ice, pose, obs, swing, *, trace=None):
    """Reset one synthetic start. Apply the planned motion without future feedback."""
    if swing.shape != (13, 3) or not np.isfinite(swing).all():
        raise ValueError("Use thirteen finite roll, pitch, yaw requests")
    delta = np.diff(np.vstack((obs[157:160], swing)), axis=0)
    if (np.any(np.abs(delta) > np.array([1, 14, 27]) + 1e-4)
            or np.any(swing < [-4, -10, -92.5]) or np.any(swing > [4, 70, 92.5])
            or np.any(swing[:, 0] != np.rint(swing[:, 0]))):
        raise ValueError("Stay within the wrist range and slew limits")
    body = np.zeros((10, 48), dtype="f")
    body[0] = pose[12:60]
    aim = np.zeros((10, 2), dtype="f")
    aim[0] = pose[67:69]
    frames = [ice.begin(pose[:12], body, pose[60:67], aim)]
    raw = []
    u = np.zeros((10, 12), dtype="f")
    u[0, :5] = obs[152:157]
    for j, row in enumerate(swing):
        u[0, 5:8] = row
        ticks = timing(j)
        frame, tape = ice.interval(ticks, u, {0: np.tile(row, (ticks, 1))})
        frames.append(frame)
        raw.append(tape)
        if frame.f[11]:
            break
    tape = np.vstack(raw)
    if trace is not None:
        trace.append(capture(tape, frames))
    return summarize(tape, frames)


def capture(raw, frames):
    """One initial observation, then one numerical sample per 10 ms."""
    b, h = score.samples(frames, raw)
    body = np.concatenate([frames[0].b[None, 0], b[:, 0]])
    blade, velocity = geometry.blade(body)
    puck = np.vstack([frames[0].f[4:10], raw[:, 4:10]])
    forward = geometry.body_axes(body)[1]
    event = np.vstack([np.zeros((1, 4)), h[:, 0, [0, 1, 4, 5]]])
    return np.column_stack([body[:, [4, 6, 11, 13]], forward, body[:, 35],
                            blade, velocity, puck, event]).astype("<f4")



def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--build", default="B1692")
    parser.add_argument("--new", action="store_true", help="Also try 768 fresh options per setup")
    parser.add_argument("--save", type=Path, help="New .npz for numerical motion and results")
    args = parser.parse_args()
    if args.save and (args.save.suffix != ".npz" or args.save.exists()):
        parser.error("Choose a new .npz file")
    if not 1 <= args.count <= 105:
        parser.error("Choose 1 to 105 starts")
    data, nets = load(), weights()
    ids = np.flatnonzero(data["split"][:, 1])[:args.count]
    sensors = data["obs"][ids]
    choices = choose(sensors, data["arms"][ids], nets)
    stored = data["outcomes"][ids, choices]
    print("Recorded", measure(stored), flush=True)
    arms = {"Repeat": data["arms"][ids, choices]}
    if args.new:
        # Select both alternatives before looking at either simulation result.
        paths = [proposals(o) for o in sensors]
        for key, quick in (("Power", False), ("Quick", True)):
            arms[key] = [p[rank(o, p, nets, quick).argmax()] for p, o in zip(paths, sensors)]
    films, scores = [], []
    version = series.cached_version(args.build)
    runtime, _ = install.installed(version)
    with TemporaryDirectory(prefix="phl-release-") as tmp:
        with TrainingIce(runtime, version.ctu, Path(tmp) / "shots") as ice:
            for key, swings in arms.items():
                rows = np.stack([
                    trial(ice, data["pose"][i], obs, s, trace=films if args.save else None)
                    for i, obs, s in zip(ids, sensors, swings)
                ])
                scores.append(rows)
                print(key, measure(rows), flush=True)
                if key == "Repeat":
                    print("Changed frame labels", int((rows[:, 2] != stored[:, 2]).sum()))
                    print("Absolute speed difference p50/p95/max",
                          np.percentile(abs(rows[:, 5] - stored[:, 5]), [50, 95, 100]).round(3))

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        with args.save.open("xb") as f:
            np.savez_compressed(
                f, ids=ids.astype("<i2"), arms=np.stack(list(arms.values())).astype("<f4"),
                outcomes=np.stack(scores).astype("<f4"),
                starts=np.cumsum([0] + [len(tape) for tape in films]).astype("<i4"),
                tape=np.concatenate(films),
            )


if __name__ == "__main__":
    main()
