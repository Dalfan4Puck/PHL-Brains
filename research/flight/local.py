"""Roll out each 1v0 approach with recorded feet, and follow the puck through the goal."""

from pathlib import Path
import re
import numpy as np
from phl_brains import FIELDS
from phl_brains.ctu import cli, geometry, score, skater
from phl_brains.ctu.protocol import timing
from examples.pulse.approach import profile
from examples.release.skater import CARRY, EMPTY, SHOT, AXES

MODES = ("hold", "linear", "swing", "load")


def play_one(ice, actor, d, j, mode):
    """Feed only the current movement request. Hold the final request for late follow-through."""
    if mode not in MODES:
        raise ValueError("Unknown wrist timing")

    b = np.zeros((10, 48), "f")
    b[0] = d["body"][j]
    f = np.zeros(12, "f")
    f[4:10] = d["puck"][j]
    pose = ice.begin(f, b, np.array([0, 0, 0, 1, 0, 0, 0], "f"))
    prev = pose.hold()[0, 5:8].copy()
    a = (*map(float, d["previous"][j]), 9.0, float(prev[1]), float(prev[2]), 0.0, 0.0, float(prev[0]))
    state = actor.reset(a) if hasattr(actor, "reset") else (0.0,) * 8 + a + a + EMPTY
    roles = np.array([1] + [0] * 9)
    raw = []
    frames = [pose]
    commands = []
    seen = []
    events = []
    first = -1
    for k in range(33):
        cmd = np.zeros((10, 12), "f")
        cmd[0, :5] = d["moves"][j, min(k, 25)]
        cmd[0, 5:8] = prev
        x = skater.view(pose.b, pose.b, pose.f[4:10], roles, 0, cmd[0], k + 30, 900)
        r = actor.step(x, state)
        state = r.memory
        if first < 0 and SHOT in r.fired:
            first = k
        prev = cmd[0, 5:8] = [r.controls[z] for z in AXES]
        n = timing(k)
        commands.append(cmd[0, :8].copy())
        seen.append([x[c] for c in FIELDS[:41]])
        events.append((SHOT in r.fired, CARRY in r.fired))
        explicit = (
            mode == "hold"
            or (mode == "swing" and SHOT in r.fired)
            or (mode == "load" and SHOT not in r.fired)
        )
        pose, tape = ice.interval(n, cmd, {0: np.tile(cmd[0, 5:8], (n, 1))} if explicit else {})
        raw.append(tape)
        frames.append(pose)
        if pose.f[11] or (k >= 25 and (first < 0 or first + 10 <= k)):
            break
    data = np.vstack(raw)
    b, h = score.samples(frames, data)
    taps = h[..., 1][:, 0]
    own = score.custody(data[:, 4:10], b, h) == 0
    n = max(1, round(first * 10 / 3)) if first >= 0 else min(len(own), 80)
    close = own[:n]
    stats = [
        first,
        len(data),
        close.mean(),
        close[-15:].mean(),
        own.mean(),
        taps[:n].max(initial=0.0),
        sum(taps[:n] > 0.003),
    ]
    old = profile(data, frames)
    # Keep every live decision and reset. Let the flight resolve with no new decisions after the window.
    extension = []
    if first >= 0 or np.max(np.linalg.norm(data[:, 7:10], axis=1)) > 14:
        for end in range(k + 1, k + 48):
            if pose.f[11] or pose.f[6] > 41.5 or pose.f[9] < -2.0 or end > k + 7 and pose.f[9] < 4.0:
                break
            n = timing(end)
            pose, tape = ice.interval(n, cmd, {})
            frames.append(pose)
            extension.append(tape)
    full = np.vstack([data, *extension])
    b, h = score.samples(frames, full)
    tip, vel = geometry.blade(b[:, 0])
    _, head = geometry.body_axes(b[:, 0])
    info = np.column_stack(
        (
            full[:, 4:10],
            h[:, 0, [0, 1, 6, 7]],
            tip,
            vel,
            full[:, 11],
            np.ones(len(full)),
            b[:, 0, 4:7],
            head,
            b[:, 0, 11:14],
            b[:, 0, 22:25],
            b[:, 0, 25:29],
        )
    )
    return old, stats, np.array(seen, "f"), np.array(commands, "f"), np.array(events, "i1"), info.astype("f")


def collect(d, ice, actor, mode):
    results = []
    for i in range(len(d["game"])):
        result = play_one(ice, actor, d, i, mode)
        results.append(result)
    y, a, o, c, e, t = zip(*results)
    return dict(
        y=np.array(y),
        stats=np.array(a),
        data=np.vstack(t),
        ticks=np.cumsum([0] + [len(q) for q in t], dtype="<i8"),
        game=np.asarray(d["game"], "<i4"),
        obs=np.vstack(o),
        ctrl=np.vstack(c),
        events=np.vstack(e),
        pos=np.cumsum([0] + [len(q) for q in o], dtype="<i8"),
    )


def open_ice(dest):
    """Open a fresh local practice. Check that all resets and physics steps complete."""
    from phl_brains.ctu import install, series
    from phl_brains.ctu.rink import Ice

    dest = Path(dest)

    class Practice(Ice):
        # A fresh match uses one reset. This diagnostic uses a batch of
        # independent poses, with 55 additional settling ticks on every reset.
        total = 0

        def begin(self, *args, **kwargs):
            pose = super().begin(*args, **kwargs)
            self.total += 55
            return pose

        def interval(self, n, u, wrists=None):
            frame, raw = super().interval(n, u, wrists)
            self.total += len(raw)
            return frame, raw

        def certify(self):
            log = self.log.read_text(encoding="utf-8", errors="replace")
            m = re.search(r"CTU done s5 (\d+) ticks, (\d+)/(\d+) mass pairs, .*? cage ([\d.]+)", log)
            if (
                self.proc.returncode
                or "Exception:" in log
                or not m
                or f"CTU {self.version} s5 hooks 19, server physics True, listening False" not in log
                or "CTU registry meshes 40 puck 2" not in log
                or "CTU tick 25" not in log
                or int(m[1]) != self.total
                or m[2] != m[3]
                or m[4] != "1.05000"
            ):
                raise ValueError("Local practice integrity check failed")
            return self.total

    if dest.resolve().is_relative_to(series.ROOT) or dest.resolve().is_relative_to(install.CACHE):
        raise ValueError("Use a fresh practice path outside the game cache and runner.")
    cli.numerics()
    version = series.cached_version("B1692")
    runtime, _ = install.installed(version)

    dest.mkdir(parents=True, exist_ok=False)
    return Practice(runtime, version.ctu, dest / "ice")


def play(d, actor, dest, mode="hold"):
    """A local practice only. Use a fresh folder and your own game and CTU."""
    dest = Path(dest)
    with open_ice(dest) as ice:
        d = collect(d, ice, actor, mode)
    with (dest / "result.npz").open("xb") as f:
        np.savez_compressed(f, **d)
    return d
