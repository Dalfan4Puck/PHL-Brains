"""Play a single attack through a moving goalie from 468 public approach histories.

The skater chooses all eight controls. The first swing can finish past the clock.
Keep losses and misses in the denominator. No accepted challenge scores change.
"""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from phl_brains import FIELDS
from phl_brains.ctu import cli, geometry, score, finish, skater
from phl_brains.ctu.protocol import timing
from examples.drive import ROOT
from examples.drive.player import Drive
from examples.release.skater import SHOT
from research.flight import bank, finalists, goalie, keeper
from research.flight.local import open_ice

LIMIT = 90
LOST = 12
AFTER = 48


def inputs(folder=bank.DEFAULT, fetch=False):
    h = goalie.history(folder, fetch=fetch)
    d = finalists.starting(folder, fetch)
    if not np.array_equal(d["puck"], h["f"][:, -1, 4:10]) or not np.array_equal(d["body"], h["b"][:, -1, 0]):
        raise ValueError("Mismatched histories")
    if not np.isin(d["game"], np.arange(105, 113)).all():
        raise ValueError("Unexpected games")
    return h, d


def baseline():
    return Drive(cli.entry(ROOT / "inside.brain.json"))


def event(raw, b, h):
    events = [e for e in finish.attempts(raw, b, h) if e["actor"] == 0]
    rec = [0, -1, 0.0, 0.0, 0, 0, 0, 0, 0, 0.0, 0.0, -1]
    if events:
        e = events[0]
        rec = [
            1,
            e["tick"],
            e["depth"],
            e["speed"],
            int(e["onTarget"]),
            int(e["placed"]),
            int(e["corner"]),
            keeper.RESULTS.index(e["result"]),
            int(e["xy"] is not None),
            *(e["xy"] or (0, 0)),
            e["end"],
        ]
    return len(events), np.array(rec, "f")


def sample(frames, raw):
    b, h = score.samples(frames, raw)
    attempts, shot = event(raw, b, h)
    m = b[:, 0]
    g = b[:, 9]
    blade, velocity = geometry.blade(m)
    face = geometry.body_axes(m)[1]
    cust = score.custody(raw[:, 4:10], b, h) == 0
    data = np.column_stack(
        [
            raw[:, 4:10],
            h[:, 0, [0, 1, 6, 7]],
            blade,
            velocity,
            raw[:, 11],
            cust,
            m[:, 4:7],
            face,
            m[:, 11:14],
            g[:, 4:7],
            g[:, 11:14],
            geometry.blade(g)[0],
            h[:, 9, [0, 1, 6, 7]],
            raw[:, 619:621],
            m[:, 3],
            m[:, 17],
        ]
    )
    if data.shape != (len(raw), 43) or not np.isfinite(data).all():
        raise ValueError(data.shape)
    return attempts, shot, data.astype("<f4")


def play_one(ice, team, entry, source, j, mode="swing"):
    if mode not in ("swing", "native", "hold", "linear"):
        raise ValueError(mode)
    h, d = source
    opening = goalie.opening(h, j)
    team.skating.assign(1)
    team.begin(opening)
    frame = opening.reset(ice)
    pair = skater.Pair(opening, [entry], LIMIT)
    pose = frame.hold()[0, 5:8]
    arm = (*map(float, d["previous"][j]), 9.0, float(pose[1]), float(pose[2]), 0.0, 0.0, float(pose[0]))
    pair.memory[0] = entry.reset(arm)
    observations = []
    controls = []
    signals = []
    frames = [frame]
    traces = []
    first = -1
    waiting = 0

    def log(slot, x, result):
        observations.append([x[c] for c in FIELDS])
        signals.append([int(SHOT in result.fired), 0])

    for k in range(LIMIT + 13):
        # The clock only extends for the rest of a committed swing.
        if k >= LIMIT:
            if first < 0:
                break
            pair.ticks = k + 1
        cmd = team.step(frame)
        wrist = team.skating.wrists(frame, k, cmd)
        move, targets = pair.apply(frame, cmd, wrist, k, log)
        n = timing(k)
        fired = signals[-1][0]
        if fired and first < 0:
            first = k
        if mode == "hold" or (mode == "swing" and fired):
            targets[0] = np.tile(move[0, 5:8], (n, 1))
        elif mode == "linear":
            targets.pop(0, None)
        signals[-1][1] = int(0 in targets)
        controls.append(move[0, :8].copy())
        frame, tape = ice.interval(n, move, targets)
        traces.append(tape)
        frames.append(frame)
        # A momentary separation between touches is normal during a deke.
        waiting = 0 if observations[-1][FIELDS.index("close_control")] else waiting + 1
        if frame.f[11] or frame.f[6] > geometry.NET + 1.2:
            break
        if first >= 0:
            if k >= first + 13:
                break
        elif waiting >= LOST:
            break
    end = len(controls)
    # Give an airborne puck time to arrive. No second attempt.
    for k in range(end, end + AFTER):
        if frame.f[11] or frame.f[6] > geometry.NET + 1.2 or frame.f[9] < 1.0:
            break
        if frame.f[9] < 4.0 and geometry.NET - frame.f[6] > 1.3:
            break
        cmd = team.step(frame)
        wrist = team.skating.wrists(frame, k, cmd)
        cmd[0] = 0.0
        cmd[0, 5:8] = move[0, 5:8]
        wrist.pop(0, None)
        frame, tape = ice.interval(timing(k), cmd, wrist)
        traces.append(tape)
        frames.append(frame)
    if set(team.guards) != {9}:
        raise ValueError("Check goalie")
    raw = np.vstack(traces)
    count, shot, data = sample(frames, raw)
    return dict(
        row=int(j),
        game=int(d["game"][j]),
        first=first,
        attempts=count,
        shot=shot,
        obs=np.asarray(observations, "<f8"),
        ctrl=np.asarray(controls, "<f4"),
        flags=np.asarray(signals, "|u1"),
        data=data,
    )


def combine(rows):
    d = {k: np.asarray([r[k] for r in rows], "<i4") for k in ["row", "game", "first", "attempts"]}
    d["shot"] = np.stack([r["shot"] for r in rows])
    for key in ("obs", "ctrl", "flags", "data"):
        d[key] = np.concatenate([r[key] for r in rows])
    for key, name in [("obs", "pos"), ("data", "ticks")]:
        d[name] = np.r_[0, np.cumsum([len(r[key]) for r in rows])].astype("<i4")
    return d


def outcomes(d):
    start = d["ticks"][:-1]
    length = np.diff(d["ticks"])
    m = np.where(d["data"][:, 16] > 0, np.arange(len(d["data"])), len(d["data"]))
    t = np.minimum.reduceat(m, start)
    goal = t < len(d["data"])
    s = d["shot"]
    plane = (s[:, 7] == keeper.RESULTS.index("plane")) & (t - start >= s[:, 11]) & (t - start - s[:, 11] <= 2)
    direct = goal & ((s[:, 7] == keeper.RESULTS.index("goal")) | plane)
    first = d["first"]
    k = d["pos"][:-1] + np.maximum(first, 0)
    aimed = first >= 0
    depth = np.hypot(d["obs"][k, 30] - d["obs"][k, 15], d["obs"][k, 31] - d["obs"][k, 16])
    shot = s[:, 0] > 0
    # Events are zero based. Tick 0 is observed at the end of the first 10 ms step.
    timing = np.rint(np.maximum(first, 0) * 10 / 3)
    release = s[:, 1] + 1 - timing
    quick = (release > 0) & (release <= 18) & aimed
    if not (np.diff(d["pos"]) <= LIMIT + 13).all() or (length < 1).any():
        raise ValueError("Unexpected clock")
    return dict(
        goals=goal,
        direct=direct,
        other=goal & ~direct,
        offStick=aimed & direct & (release > 0),
        hard=direct & (s[:, 3] >= 32),
        quickHard=direct & (s[:, 3] >= 32) & quick,
        placed=direct & (s[:, 5] > 0),
        corner=direct & (s[:, 6] > 0),
        swing=aimed,
        inside=aimed & (depth <= 8),
        shots=shot,
        on=s[:, 4] > 0,
        saves=(s[:, 7] == keeper.RESULTS.index("keeper")) & (s[:, 4] > 0) & ~goal,
        lost=(~aimed) & (~goal) & (np.diff(d["pos"]) < LIMIT),
        expired=(~aimed) & (~goal) & (np.diff(d["pos"]) >= LIMIT),
    )


def play(entry, source, rows, dest, mode="swing", progress=None):
    from phl_brains.ctu import house
    import torch

    rows = list(rows)
    if not rows or len(set(rows)) != len(rows) or any(not 0 <= j < len(source[0]["b"]) for j in rows):
        raise ValueError("Invalid rows")
    cli.numerics()
    result = []
    with torch.inference_mode():
        team = house.load()
        with open_ice(dest) as ice:
            for j in rows:
                result.append(play_one(ice, team, entry, source, j, mode))
                if progress:
                    progress(result)
    d = combine(result)
    if ice.total != len(d["data"]) + 55 * len(rows):
        raise ValueError("Missing physics ticks")
    with (Path(dest) / "result.npz").open("xb") as f:
        np.savez_compressed(f, **d)
    return d


def player(name):
    if name == "drive":
        return baseline()
    if name == "snap":
        from examples.snap.player import Snap

        return Snap()
    if name not in ("same", "wait25"):
        raise ValueError("Unknown player")
    try:
        from examples.finish.player import Finish
    except ModuleNotFoundError as e:
        if e.name not in ("examples.finish", "examples.finish.player"):
            raise
        raise SystemExit("See research/flight/ATTACK.md to add the optional Finish player.") from e
    bot = Finish(cli.entry(ROOT / "inside.brain.json"), least=None if name == "same" else 0.25)
    print("Finish source", bot.manifest["source"], "weights", bot.manifest["weights"])
    return bot


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--play", type=Path, required=True, help="A fresh directory for a local run")
    parser.add_argument("--player", choices=("drive", "same", "wait25", "snap"), default="drive")
    parser.add_argument("--folder", type=Path, default=bank.DEFAULT)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--mode", choices=("swing", "native", "linear", "hold"), default="swing")
    args = parser.parse_args()
    if args.offset < 0 or args.count < 1 or args.offset + args.count > 468:
        parser.error("Choose rows within 0 to 467")
    actor = player(args.player)
    source = inputs(args.folder, args.fetch)

    def report(rows):
        if len(rows) % 16 == 0:
            print("Completed", len(rows), flush=True)

    print(args.player, actor.digest, args.mode, flush=True)
    d = play(actor, source, range(args.offset, args.offset + args.count), args.play, args.mode, report)
    print("Starts", len(d["row"]), "physics samples", len(d["data"]))
    for k, v in outcomes(d).items():
        print(k, int(v.sum()))


if __name__ == "__main__":
    main()
