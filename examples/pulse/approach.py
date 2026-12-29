"""One-versus-zero approaches. Read matched recordings or rerun with local CTU S5.

The three lanes share the same initial situation. A reconstructed pose has
small errors. Later movements come from actual observations or simulation.
"""

import argparse
from pathlib import Path
import re
import numpy as np
from examples.release import _read
from . import ROOT

DATA = "84d7385a2a9d6c02d86ad5dbdfdf3b6cc835a9fe20e6eef4d4ad96347378a910"


def data():
    return _read(
        ROOT / "approaches.npz",
        DATA,
        {
            "game": ("<i4", (317,)),
            "frontal": ("i1", (317,)),
            "body": ("<f4", (317, 48)),
            "puck": ("<f4", (317, 6)),
            "previous": ("<f4", (317, 2)),
            "moves": ("<f4", (317, 26, 5)),
            "human": ("<f4", (317, 26, 8)),
            "bot": ("<f4", (317, 2, 26, 8)),
            "length": ("<i4", (317, 2)),
            "results": ("<f4", (317, 2, 16)),
            "details": ("<f4", (317, 2, 12)),
        },
    )


def summary(results, details):
    on = results[:, 2] > 0.5
    hard = on & (results[:, 5] >= 32)
    start = details[:, 0].astype(int)
    delay = results[:, 7] - (10 * start + 1) // 3
    quick = hard & (start >= 0) & (delay >= 1) & (delay <= 18)
    return dict(
        starts=len(on),
        on=int(sum(on)),
        placed=int(results[:, 3].sum()),
        hard=int(sum(hard)),
        hard_placed=int(sum(hard * results[:, 3])),
        quick_hard=int(sum(quick)),
        speed_on=round(float(np.median(results[on, 5])), 2) if on.any() else None,
    )


def motion(d, mask):
    """Compare sampled horizontal blade motion over the same time window per start."""
    table = []
    for i in np.flatnonzero(mask):
        length = int(d["length"][i].min())
        block = np.concatenate((d["human"][i, None], d["bot"][i]))[:, :length, :2]
        step = np.diff(block, axis=1)
        lateral = step[:, :, 0]
        switches = (lateral[:, :-1] * lateral[:, 1:] < 0) & (
            np.minimum(abs(lateral[:, :-1]), abs(lateral[:, 1:])) > 0.06
        )
        travel = np.linalg.norm(step, axis=-1).sum(1)
        span = np.percentile(block[:, :, 0], 90, axis=1) - np.percentile(block[:, :, 0], 10, axis=1)
        table.append(np.stack((travel, span, switches.sum(1)), axis=1))
    y = np.stack(table)
    return np.column_stack((np.median(y[:, :, :2], axis=0), y[:, :, 2].mean(0), (y[:, :, 2] > 1).sum(0)))


def profile(raw, frames):
    """Free-flight estimate 30 ms after the largest impulse, or earlier at the line."""
    from phl_brains.ctu import score, geometry, tracking

    _, taps = score.samples(frames, raw)
    f = raw[:, 4:10]
    idx = int(np.argmax(taps[:, 0, 1]))
    hit = taps[idx, 0, 1] > 0.003
    at = idx
    while at < min(idx + 3, len(f) - 1) and f[at + 1, 2] < 40.259:
        at += 1
    launch = f[at]
    speed = geometry.length(launch[3:])
    change = geometry.length(launch[3:] - frames[0].f[7:10])
    aim = tracking.projection(launch, 1)
    x, y = aim if aim is not None else (100.0, 100.0)
    shot = hit and change >= 5 and speed >= 14 and launch[5] >= 7 and aim is not None and x < 100
    goal = tracking.region(x, y) if shot else (False, False, False)
    return [hit, shot, *goal, speed if hit else 0, change if hit else 0, idx + 1 if hit else -1, x, y]


def play_one(ice, actor, d, j):
    """Feed only the current movement request. Hold the final request for late follow-through."""
    from phl_brains.ctu import skater
    from phl_brains.ctu.protocol import timing
    from examples.release.skater import EMPTY, SHOT, AXES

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
        pose, tape = ice.interval(n, cmd, {0: np.tile(cmd[0, 5:8], (n, 1))})
        raw.append(tape)
        frames.append(pose)
        if pose.f[11] or (k >= 25 and (first < 0 or first + 10 <= k)):
            break
    data = np.vstack(raw)
    return profile(data, frames), [first], len(data)


def local(d, name, dest, *, actor=None):
    from phl_brains.ctu import cli, series, install
    from phl_brains.ctu.rink import Ice
    from examples.release.skater import Skater
    from .player import Pulse

    class Practice(Ice):
        # A fresh match uses one reset. This diagnostic uses a batch of
        # independent poses, with 55 additional settling ticks on every reset.
        total = 0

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
    body = cli.entry(str(ROOT.parent / "cradle.brain.json"))
    if actor is None:
        actor = Skater(body, name) if name in ("film", "mixed") else Pulse(body, name)
    dest.mkdir(parents=True, exist_ok=False)
    rows = []
    extra = []
    with Practice(runtime, version.ctu, dest / "ice") as ice:
        for i in range(len(d["game"])):
            r, z, n = play_one(ice, actor, d, i)
            ice.total += 55 + n
            rows.append(r)
            extra.append(z)
    np.savez_compressed(dest / "result.npz", results=rows, starts=extra)
    return np.array(rows), np.array(extra)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--play", type=Path, help="Fresh local directory. Requires Puck and CTU.")
    p.add_argument(
        "--model", choices=("film", "mixed", "quick", "front", "early", "narrow"), default="quick"
    )
    args = p.parse_args()
    d = data()
    print(
        "Common viewing interval. Human, Film, Pulse. Median travel and span (m), mean abrupt reversals, starts with multiple."
    )
    for k, mask in (("front", d["frontal"] > 0), ("other", d["frontal"] == 0)):
        print(k, motion(d, mask).round(3))
    sources = [(name, d["results"][:, i], d["details"][:, i]) for i, name in enumerate(("Film", "Pulse"))]
    if args.play:
        sources.append(("Local " + args.model, *local(d, args.model, args.play)))
    print(
        "1v0, estimated free flight. No goalie. Quick hard counts within 18 ticks after starting a neural swing."
    )
    for name, r, z in sources:
        for kind, keep in (
            ("front", d["frontal"] > 0),
            ("other", d["frontal"] == 0),
            ("all", d["frontal"] >= 0),
        ):
            print(name, kind, summary(r[keep], z[keep]))


if __name__ == "__main__":
    main()
