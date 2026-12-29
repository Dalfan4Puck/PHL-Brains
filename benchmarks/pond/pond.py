"""Pond: 1v1 with goalies and the real house player, without the game.

    from benchmarks.pond.pond import play, table
    table(play("gather", "rush", "D01-D06"))

    python -m benchmarks.pond gather stride --against rush --seeds 2

Everything after the first touch comes from a model of the stick and the puck. README.md says what may be trusted.
"""
import argparse
import gzip
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from phl_brains import compile_brain
from phl_brains.ctu import openings, score, skater, tracking
from phl_brains.ctu.geometry import blade
from phl_brains.ctu.protocol import Frame, angles, timing
from progress import retrieval

from . import bodies, ice

ROOT = Path(__file__).resolve().parents[2]
SLOTS = 10
KEYS = [0, 1, 2, 3, 19, 20, 21, 35, 36, 37]             # columns of a body that jump and are not mixed between two decisions
_teams, _weights = [], None


# ---------------------------------------------------------------- players

def source(x):
    """The bytes of a brain from its name, a path or a dict."""
    if isinstance(x, dict):
        return json.dumps(x).encode()
    if isinstance(x, bytes):
        return x
    for p in (Path(x), ROOT / "examples" / f"{x}.brain.json", ROOT / "phl_brains/starters" / f"{x}.brain.json"):
        if p.is_file():
            return p.read_bytes()
    raise ValueError(f"No brain {x}")


def teams(n):
    """n independent copies of the house players that share their large weights. Needs PyTorch and `match verify`."""
    global _weights
    import torch
    from phl_brains.ctu import assets, house
    if _weights is None:
        _teams.append(house.load())
        with np.load(assets.weights(None), allow_pickle=False) as blob:
            _weights = {k: blob[k] for k in blob.files}
        torch.set_num_threads(1)
    layout = json.loads(assets.LAYOUT_FILE.read_bytes())
    while len(_teams) < n:
        _teams.append(house._load(layout, {k: a if a.size > 5000 else a.copy() for k, a in _weights.items()}))
    return _teams[:n]


@contextmanager
def quick_cross():
    """np.cross checks its axes on every call, and the house player calls it a lot. Same products, half the time."""
    slow = np.cross

    def cross(a, b, *rest, **more):
        a, b = np.asarray(a), np.asarray(b)
        if rest or more or a.shape[-1:] != (3,) or b.shape[-1:] != (3,):
            return slow(a, b, *rest, **more)
        (a0, a1, a2), (b0, b1, b2) = ([v[..., c] for c in range(3)] for v in (a, b))
        return np.stack([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0], -1)

    np.cross = cross
    try:
        yield
    finally:
        np.cross = slow


def names(starts):
    """D01-D06 or D01,D03 as a list."""
    if not isinstance(starts, str):
        return list(starts)
    out = []
    for part in starts.split(","):
        a, _, b = part.partition("-")
        out += [f"{a[0]}{i:02d}" for i in range(int(a[1:]), int(b[1:]) + 1)] if b else [a]
    return out


# ---------------------------------------------------------------- one shift

class Shift:
    """One rink between two decisions. The pucks of several rinks are stepped together, see run()."""

    def __init__(self, start, brains, ticks, team):
        self.play, self.ticks, self.team = start, ticks, team
        self.pair = skater.Pair(start, brains, ticks)
        team.skating.assign(1)
        team.begin(start)
        b, f = start.b[-1].copy(), start.f[-1].copy()
        f[:4] = f[10:12] = 0
        extra = np.zeros((SLOTS, 12), "f4")
        extra[:, :2] = angles(b)
        self.men = {i: bodies.Body(b[i], extra[i, :2]) for i in range(SLOTS) if b[i, 0] != 0}
        self.frame = Frame(f, start.spin.copy(), b, extra)
        self.frames, self.raw = [self.frame], []
        self.t, self.yaw = 0, 0.

    def decide(self, spring):
        """House, then brains, then the skaters move. Returns the plan of every stick for the next 3 or 4 steps."""
        frame, t = self.frame, self.t
        command = self.team.step(frame)
        move, wrist = self.pair.apply(frame, command, self.team.skating.wrists(frame, t, command), t, None)
        for i, man in self.men.items():
            man.move(move[i], wrist[i] if i in wrist else move[i, 5:8], timing(t))
        men = [m for m in self.men.values() if not m.keeper]
        for a, one in enumerate(men):
            for two in men[a + 1:]:
                bodies.apart(one, two)
        return {i: man.plan(spring) for i, man in self.men.items()}

    def finish(self, puck, out, k):
        """Write the decision in the layout of a recorded match. False when the shift is over."""
        path, impulse, goal = out["path"][k], out["impulse"][k], out["goal"][k]
        n, old = len(path), self.frame
        b, extra = np.zeros((SLOTS, 48), "f4"), np.zeros((SLOTS, 12), "f4")
        for i, man in self.men.items():
            b[i], extra[i, :2], extra[i, 11] = man.row, man.aim, man.lateral
        self.yaw += puck.w[k] * n / 100
        spin = np.zeros_like(old.spin)
        spin[1], spin[3], spin[5] = np.sin(self.yaw / 2), np.cos(self.yaw / 2), puck.w[k]
        f = np.zeros(12, "f4")
        f[0] = f[2] = self.t + 1
        f[4:7], f[7:10], f[11] = puck.x[k], puck.v[k], goal
        s = (np.arange(1, n + 1) / n)[:, None, None]
        people = np.zeros((n, SLOTS, 60), "f4")
        people[:, :, :48] = (1 - s) * old.b + s * b
        for q in (slice(7, 11), slice(25, 29)):                     # directions: the short way round
            sign = np.where((old.b[:, q] * b[:, q]).sum(-1, keepdims=True) < 0, -1, 1)
            z = (1 - s) * old.b[:, q] * sign + s * b[:, q]
            people[:, :, q] = z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-6)
        people[:, :, KEYS], people[-1, :, :48] = b[:, KEYS], b
        people[:, :, 48:50] = extra[:, :2]
        people[:, :, 50], people[:, :, 51] = np.cumsum(impulse > 1e-4, 0), np.cumsum(impulse, 0)
        for i, man in self.men.items():
            people[:, i, 52], people[:, i, 53] = np.arange(1, n + 1) * man.wall, np.arange(1, n + 1) * man.cage
        for side, i in enumerate((4, 9)):
            people[:, i, 56] = people[:, i, 57] = np.cumsum(out["body"][k, :, side])
        extra[:, 2:10] = people[-1, :, 50:58]
        raw = np.zeros((n, 623), "f4")
        raw[:, 0] = raw[:, 2] = self.t + 1
        raw[:, 4:10], raw[:, 11], raw[:, 12:19] = path[:, :6], path[:, 8], spin
        raw[:, 19:619], raw[:, 619] = people.reshape(n, 600), out["iron"][k]
        self.frame = Frame(f, spin, b, extra)
        self.raw.append(raw)
        self.frames.append(self.frame)
        self.t += 1
        return goal == 0 and self.t < self.ticks

    def result(self):
        raw = np.concatenate(self.raw)
        metrics, events = score.measure(self.frames, raw)
        tape = dict(ticks=raw, **{k: np.stack([getattr(v, k) for v in self.frames]) for k in ("f", "b", "spin", "extra")})
        waits, red = retrieval.shift(tape, 0)
        return dict(start=self.play.id, kind=self.play.kind, roles=self.play.roles.tolist(), frames=self.t, goal=int(self.frame.f[11]),
                    metrics=metrics, events=events, tracking=tracking.from_game(self.frames, self.play.roles),
                    waits=waits, races=[red, retrieval.shift(tape, 1)[1]], film=film(tape))


def film(tape):
    """The published 43 numbers per tick: puck, then body and blade of ten slots, in centimetres."""
    b = tape["b"]
    people = np.concatenate((b[..., [4, 6]], blade(b)[0][..., [0, 2]]), -1)
    return np.rint(np.column_stack((tape["f"][:, 4:7], people.reshape(len(b), -1))) * 100).astype(int).tolist()


def keepers(shifts):
    """Goalies as boxes, legs and trunk: (from, to, right, front, half width and depth, bottom, top, present). Heights are guessed."""
    out = []
    for i in (4, 9):
        men = [s.men.get(i) for s in shifts]
        here = np.array([m is not None for m in men])
        now, v, front = (np.array([f(m) if m else (99, 1) for m in men], float)
                         for f in (lambda m: (m.x, m.z), lambda m: (m.vx, m.vz), lambda m: m.front))
        right = np.stack([front[:, 1], -front[:, 0]], -1)
        down = np.array([bool(m and m.slide) for m in men])
        box = lambda wide, deep, low, high: (now - v / 30, now, right, front, np.stack([wide, 0 * wide + deep], -1), 0 * wide + low, high, here)
        out.append([box(np.where(down, .85, .48), .25, 0, np.where(down, .42, .95)), box(np.where(down, .50, .40), .18, .3, np.where(down, 1.25, 1.65))])
    return out


def run(jobs, seconds, players="1v1-g", params=None):
    """Play several shifts side by side in this process. A job is (start, brain red, brain blue, seed)."""
    import torch
    ticks, params = int(round(seconds * 30)), params or ice.load()
    shifts = [Shift(openings.schedule([c], players)[0], (compile_brain(a), compile_brain(b)), ticks, team)
              for (c, a, b, _), team in zip(jobs, teams(len(jobs)))]
    puck = ice.Puck([s.frame.f[4:7] for s in shifts], [s.frame.f[7:10] for s in shifts], params=params, noise=ice.Noise([job[3] for job in jobs]))
    slots = sorted({i for s in shifts for i in s.men})
    here = np.array([[i in s.men for i in slots] for s in shifts])
    each = [(k, j, s.men[i]) for k, s in enumerate(shifts) for j, i in enumerate(slots) if i in s.men]
    pose, y1, y2 = (np.zeros((*here.shape, c)) for c in (9, 3, 3))
    for k, j, man in each:
        pose[k, j], y1[k, j], y2[k, j] = man.pose, man.y1, man.y2
    alive, spring = np.ones(len(shifts), bool), np.array(params["SPRING"])
    with torch.inference_mode(), quick_cross():
        for t in range(ticks):
            if not alive.any():
                break
            D = np.zeros((*here.shape, timing(t), ice.DIM))
            for k in np.flatnonzero(alive):
                for i, plan in shifts[k].decide(spring).items():
                    D[k, slots.index(i)] = plan
            out = puck.step(D, pose, y1, y2, here & alive[:, None], live=alive, boxes=keepers(shifts))
            for k, j, man in each:
                if alive[k]:
                    man.settle(out["blades"][k, j], y1[k, j].copy(), y2[k, j].copy())
            full = np.zeros((len(shifts), timing(t), SLOTS))
            full[:, :, slots] = out["impulse"]
            for k in np.flatnonzero(alive):
                alive[k] = shifts[k].finish(puck, {**out, "impulse": full}, k)
    return [dict(s.result(), seed=job[3]) for job, s in zip(jobs, shifts)]


# ---------------------------------------------------------------- the public calls

def play(brain_a, brain_b, starts="D01-D06", seconds=30, seeds=1, processes=2, params=None, batch=6, players="1v1-g"):
    """Every start on both sides, as in a match. Even shifts have brain_a in red (slot 0), odd ones in blue (slot 5).

    Returns an object with
      films    one list of 43-number rows per shift, 30 Hz, centimetres
      shifts   per shift: start, side of brain_a (0 or 1), seed, frames, goal, events, metrics, tracking, waits, races
    seeds is a number of repeats or a list of seeds. Repeats differ in the random part of every blow.
    """
    a, b = source(brain_a), source(brain_b)
    seeds = range(seeds) if isinstance(seeds, int) else seeds
    jobs = [(c, *((b, a) if side else (a, b)), seed) for seed in seeds for c in names(starts) for side in (0, 1)]
    todo = [jobs[i:i + batch] for i in range(0, len(jobs), batch)]
    more = [[v] * len(todo) for v in (seconds, players, params)]
    began = time.time()
    if processes > 1 and len(todo) > 1:
        with ProcessPoolExecutor(processes) as pool:
            done = sum(pool.map(run, todo, *more), [])
    else:
        done = sum(map(run, todo, *more), [])
    for i, r in enumerate(done):
        r["side"] = i % 2
    label = lambda x: Path(x).name.split(".")[0] if isinstance(x, (str, Path)) else compile_brain(source(x)).digest[:10]
    return SimpleNamespace(films=[r.pop("film") for r in done], shifts=done, names=(label(brain_a), label(brain_b)), took=time.time() - began)


COLUMNS = ("Forward", "Played s", "Waiting s", "Wait s/min", "Races", "Short", "First", "Kept", "Control s/min", "Moving s/min",
           "Share", "Carries/min", "Carry s", "Shots", "Target", "Goals")


def row(shifts, who=0, name="?"):
    """One line of numbers for brain_a (who=0) or brain_b (who=1)."""
    c, spans = Counter(), []
    for r in shifts:
        side = r["side"] ^ who
        i, mark = 5 * side, -1 if side else 1
        m, other = r["metrics"][i], r["metrics"][5 - i]
        c.update(frames=r["frames"], ticks=(10 * r["frames"] + 1) // 3, control=m["controlTicks"], rival=other["controlTicks"], moving=m["movingTicks"],
                 shots=m["shots"], targets=m["targets"], carries=m["carries"], goals=int(r["goal"] == mark), against=int(r["goal"] == -mark))
        spans += [(e["end"] - e["tick"]) / 100 for e in r["events"] if e["event"] == "carry" and e["actor"] == i]
        if "waits" in r:                                    # published runs do not have them
            c.update(wait=sum(n for _, n in r["waits"]))
            c.update(kind for _, kind in r["races"][side])
    played, minutes = c["ticks"] / 100, c["ticks"] / 6000
    races = sum(c[k] for k in ("kept", "touch", "miss", "lost"))
    return dict(zip(COLUMNS, (name, round(played, 2), round(c["wait"] / 30, 2), round(60 * c["wait"] / max(1, c["frames"]), 2), races, c["short"],
                              c["kept"] + c["touch"], c["kept"], round(c["control"] / 100 / minutes, 2), round(c["moving"] / 100 / minutes, 2),
                              round(c["control"] / max(1, c["control"] + c["rival"]), 3), round(c["carries"] / minutes, 2),
                              round(float(np.median(spans)), 2) if spans else None, c["shots"], c["targets"], f"{c['goals']}-{c['against']}")))


def show(rows):
    print("| " + " | ".join(COLUMNS) + " |\n|:--|" + "--:|" * (len(COLUMNS) - 1))
    for r in rows:
        print("| " + " | ".join(str(r[k]) for k in COLUMNS) + " |")


def table(res, echo=True):
    """The columns of progress.retrieval, plus control share, carries, shots and goals. One line per forward."""
    rows = [row(res.shifts, who, res.names[who]) for who in (0, 1)]
    if echo:
        show(rows)
    return rows


def published(name):
    """A published run of the real game as shifts that row() can read. It has no waits and races."""
    doc = json.loads((ROOT / "progress/runs" / f"{name}.json").read_text(encoding="utf-8"))
    return [dict(leg, side=j % 2) for j, leg in enumerate(doc["legs"])]


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("brains", nargs="+", help="Names or files. Each plays the same opponent")
    ask.add_argument("--against", default="rush")
    ask.add_argument("--starts", default="D01-D06")
    ask.add_argument("--seconds", type=float, default=30)
    ask.add_argument("--seeds", type=int, default=1)
    ask.add_argument("--processes", type=int, default=2)
    ask.add_argument("--details", action="store_true", help="Print the approaches of every shift")
    ask.add_argument("--out", type=Path, help="Folder for the films and event lists")
    a = ask.parse_args()
    rows = []
    for x in a.brains:
        res = play(x, a.against, a.starts, a.seconds, a.seeds, a.processes)
        rows += table(res, echo=False)
        print(f"{x}: {len(res.shifts)} shifts in {res.took:.0f} s", file=sys.stderr)
        for r in res.shifts if a.details else ():
            print(x, r["start"], "blue" if r["side"] else "red", "seed", r["seed"], "goal", r["goal"],
                  ", ".join(f"{t / 30:.2f}s {kind}" for t, kind in r["races"][r["side"]]))
        if a.out:
            a.out.mkdir(parents=True, exist_ok=True)
            stem = f"{res.names[0]}-{res.names[1]}"
            with gzip.open(a.out / f"{stem}.json.gz", "wt") as f:
                json.dump(res.films, f, separators=(",", ":"))
            (a.out / f"{stem}.json").write_text(json.dumps(res.shifts, default=int), encoding="utf-8")
    show(rows)
