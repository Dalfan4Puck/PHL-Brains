"""A local shift. The puck and all ten players react to controls at each step."""

import gzip
import hashlib
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from . import record, skater
from .geometry import blade
from .install import encoded
from .protocol import timing
from .rink import Ice


def state_hash(frame):
    h = hashlib.sha256()
    for x in (frame.f, frame.b, frame.spin):
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


def film(frames):
    """Centimetres. Puck xyz, then xz for each body and its blade."""
    puck = np.stack([frame.f[4:7] for frame in frames])
    b = np.stack([frame.b for frame in frames])
    tip = blade(b)[0]
    people = np.concatenate((b[..., [4, 6]], tip[..., [0, 2]]), axis=-1)
    points = np.column_stack((puck, people.reshape(len(frames), -1)))
    if not np.isfinite(points).all() or np.abs(points).max() > 150:
        raise ValueError("Implausible rink coordinates")
    return np.rint(points * 100).astype(int).tolist()


def tape(frames, raw, commands, wrists):
    return dict(
        f=np.stack([v.f for v in frames]),
        b=np.stack([v.b for v in frames]),
        spin=np.stack([v.spin for v in frames]),
        extra=np.stack([v.extra for v in frames]),
        commands=np.stack(commands),
        wrists=np.concatenate(wrists),
        ticks=np.concatenate(raw),
    )


@torch.inference_mode()
def leg(team, runtime, version, play, entries, ticks, folder, *, traces=True, save_ticks=False):
    from . import score, tracking

    folder = Path(folder)
    pair = skater.Pair(play, entries, ticks)
    team.skating.assign(1)
    team.begin(play)
    seals = [record.Fingerprints() for _ in entries]
    raw, commands, targets = [], [], []
    with Ice(runtime, version, folder) as ice, ExitStack() as files:
        outputs = []
        if traces:
            for color in ("red", "blue")[: len(entries)]:
                outputs.append(
                    files.enter_context(gzip.open(folder / f"{color}.jsonl.gz", "xb", compresslevel=2))
                )

        def capture(j, observed, decision):
            line = encoded(observed) + b"\n"
            seals[j].append(line, decision)
            if traces:
                outputs[j].write(line)

        frame = play.reset(ice)
        first = state_hash(frame)
        frames = [frame]
        for t in range(ticks):
            command = team.step(frame)
            wrists = team.skating.wrists(frame, t, command)
            move, wrist = pair.apply(frame, command, wrists, t, capture)
            n = timing(t)
            frame, sample = ice.interval(n, move, wrist)
            frames.append(frame)
            raw.append(sample)
            if save_ticks:
                commands.append(np.frombuffer(ice.pack(n, move), "<f4").reshape(10, 12))
                # A zero mask means interpolate the commanded aim as usual.
                target = np.zeros((n, 10, 4), "<f4")
                for actor, path in wrist.items():
                    target[:, actor, 0] = 1
                    target[:, actor, 1:] = path
                targets.append(target)
            if frame.f[11]:
                break
        if set(team.guards) != set(np.flatnonzero(play.roles == 3)):
            raise ValueError("Keeper lineup mismatch.")
    if frame.f[11] not in (-1, 0, 1) or (pair.n != ticks and not frame.f[11]):
        raise ValueError("Invalid final scoreboard")
    if len(frames) != pair.n + 1 or state_hash(frames[0]) != first:
        raise ValueError("Unexpected clock or modified initial state")
    measured, events = score.measure(frames, np.concatenate(raw))
    players = [
        dict(brain=b.digest, changed=pair.changed[j], fired=pair.triggered[j], **seals[j].seal())
        for j, b in enumerate(entries)
    ]
    if save_ticks:
        with (folder / "tape.npz").open("xb") as stream:
            np.savez_compressed(stream, **tape(frames, raw, commands, targets))
    result = dict(
        start=play.id,
        roles=play.roles.tolist(),
        kind=play.kind,
        pose=play.digest(),
        initial=first,
        frames=pair.n,
        goal=int(frame.f[11]),
        physics=ice.proof,
        players=players,
        metrics=measured,
        events=events,
        tracking=tracking.from_game(frames, play.roles),
    )
    with (folder / "rink.json").open("xb") as stream:
        stream.write(encoded(film(frames)))
    return result
