"""Optional local CTU drill. A coach sees the 160 public readings and its own memory."""

import numpy as np
from phl_brains.ctu import geometry, score, skater, cli, series, install
from phl_brains.ctu.rink import Ice
from phl_brains.ctu.protocol import timing
from phl_brains import FIELDS
from .pairs import NAMES
from .wrist import start, Wrist, turn


class TrainingIce(Ice):
    """This local fitting drill measures every warmup and arbitrary command interval.
    Official comparisons always run in a fresh, single-leg Ice."""

    total = 0

    def begin(self, *a, **kw):
        p = super().begin(*a, **kw)
        self.total += 55
        return p

    def interval(self, n, *a, **kw):
        p = super().interval(n, *a, **kw)
        self.total += n
        return p

    def certify(self):
        import re

        text = self.log.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"CTU done s5 (\d+) ticks, (\d+)/(\d+) mass pairs, .*? cage ([\d.]+)", text)
        if (
            self.proc.returncode
            or "Exception:" in text
            or not m
            or any(
                s not in text
                for s in (
                    f"CTU {self.version} s5 hooks 19, server physics True, listening False",
                    "CTU registry meshes 40 puck 2",
                    "CTU tick 25",
                )
            )
        ):
            raise ValueError("Check practice physics log")
        if int(m[1]) != self.total or m[2] != m[3] or m[4] != "1.05000":
            raise ValueError("Unexpected practice totals")
        print("Training physics validated", self.total, "ticks")
        return self.total


def line(k):
    keys = np.zeros((24, 5), "f")
    keys[:, 1] = 1
    keys[: 7 if k < 2 else 20, 0] = 1
    if k < 2:
        keys[[11, 12, 19, 20], 0] = 1
    if k % 2:
        keys[:, 0] *= -1
    return keys


def trial(ice, d, i, path, rival, wrist):
    hist = np.zeros((4, 10, 48), "f")
    hist[:, [0, 5]] = d["players"][i]
    b = hist[-1].copy()
    if not rival:
        b[5] = 0
    roles = np.zeros(10, int)
    roles[0] = 1
    roles[5] = int(rival)
    f = np.zeros(12, "f")
    f[4:10] = d["puck"][i]
    p = ice.begin(f, b, np.array([0, 0, 0, 1, 0, 0, 0], "f"))
    arm = p.hold()[0, 5:8].copy()
    state = start(d["pre"][i], arm)
    prev = arm
    frames = [p]
    raw = []
    track = []
    angle = []
    moves = []
    for k, keys in enumerate(line(path)):
        cmd = np.zeros((10, 12), "f")
        cmd[0, 5:8] = prev
        if rival:
            cmd[5, :8] = d["defense"][i, k]
        lag = hist[k] if k < 3 else frames[k - 3].b
        x = skater.view(p.b, lag, p.f[4:10], roles, 0, cmd[0], k + 30, 900)
        track.append([x[j] for j in FIELDS[:41]])
        cmd[0, :5] = keys
        cmd[0, 0] *= x["hand"]
        prev, state = wrist.step(x, cmd[0, :5].copy(), state)
        cmd[0, 5:8] = prev
        if not np.isfinite(cmd).all():
            raise ValueError("Invalid controls")
        moves.append(cmd[0, :8].copy())
        n = timing(k)
        p, r = ice.interval(n, cmd, {0: np.tile(cmd[0, 5:8], (n, 1))})
        axis = geometry.body_axes(p.b[:1])[1][0]
        angle.append(
            turn((x["attack_right"], x["attack_ahead"]), (-float(axis[0]), float(axis[1])), x["hand"], 1.0)
        )
        frames.append(p)
        raw.append(r)
        if p.f[11]:
            raise ValueError("Unexpected stoppage before the turn ended")
    tape = np.vstack(raw)
    players, taps = score.samples(frames, tape)
    disk = tape[:, 4:10]
    owner = score.custody(disk, players, taps)
    blade, _ = geometry.blade(players[:, 0])
    gap = geometry.length(blade - disk[:, :3])
    slip = geometry.length(geometry.flat(disk[:, 3:] - players[:, 0, 11:14]))
    tap = (taps[:, :, 0] > 0) & (taps[:, :, 1] > 0.003)
    near = (gap < 0.88) & (slip < 8) & (disk[:, 1] < 0.5)
    return dict(
        obs=np.array(track, "f"),
        arm=arm,
        move=np.array(moves, "f"),
        angle=np.array(angle, "f"),
        custody=owner == 0,
        near=near,
        tap=tap[:, 0],
        back=tap[:, 0] & (taps[:, 0, 4] > 0),
        fore=tap[:, 0] & (taps[:, 0, 5] > 0),
        rival=owner == 5,
        poke=tap[:, 5],
    )


def play(d, dest, offset=0, count=1, make=Wrist):
    if not (0 <= offset < offset + count <= len(d["game"])):
        raise ValueError("Choose a range within the published starts")
    if dest.resolve().is_relative_to(series.ROOT) or dest.resolve().is_relative_to(install.CACHE):
        raise ValueError("Use a fresh practice path outside the game cache and runner.")
    cli.numerics()
    version = series.cached_version("B1692")
    runtime, _ = install.installed(version)
    dest.mkdir(parents=True, exist_ok=False)
    tools = [make(name) for name in NAMES]
    rows = [[None] * len(d["test"]) for _ in range(count)]
    # Use a fresh local process per original experiment and keep its reset order.
    for half in (0, 1):
        with TrainingIce(runtime, version.ctu, dest / str(half)) as ice:
            for a, row in enumerate(rows):
                for j, (path, rival, index) in enumerate(d["test"]):
                    if index // 2 == half:
                        row[j] = trial(ice, d, a + offset, int(path), bool(rival), tools[index])
                if a % 20 == 0:
                    print("Pair", 1 + half, "start", offset + a, flush=True)
    out = {k: np.asarray([[v[k] for v in r] for r in rows], dtype=d[k].dtype) for k in rows[0][0]}
    out.update(test=d["test"], game=d["game"][offset : offset + count])
    np.savez_compressed(dest / "local.npz", **out)
    return out
