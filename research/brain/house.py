"""The house player on tap: what he would do now, for every seat. Any line-up from 1v0 to 4v4 with goalies.

FROM TAPES. One line reads a folder of recorded shifts and writes one file for each shift, with his answer to every moment:

    python -m research.brain.house TAPES --out local/answers            # go on after a stop: type it again
    python -m research.brain.house --smoke                              # half a minute, needs no tape

It takes the folders of research/teamplay/play.py (leg-01/tape.npz with score.json) and the published series (NAME.zip with
NAME.json). A file has the state in the shapes of README.md, T decisions long:

    puck T,6   body T,10,13   flag T,10,7   hand 10   roles 10      time T   remaining T      body_past, flag_past 3,10,..
    controls   T,2,4,8   what the house player orders at t in this seat, were it his. It shows up in the state of t + 1
    mask       T,2,4     True: a sure answer for a skater on the ice. False: he was in the middle of a pass or a shot of his own
                         that the real player did not make, so his line does not fit the state any more. See FOLLOW
    played     T,2,4,8   what was really ordered
    busy       T,2,4     0 skates, 1 handles the puck, 2 passes, 3 catches, 5 checks, 6 shoots
    his        2,4       True: he played this seat himself. False: somebody else did, and controls are his advice

FROM A RINK. The same with the shared state, for a practice rink:

    house = House(n)                                            n rinks with two benches each
    u = house.begin(i, puck, body, flag, hand, roles, aim)      rink i starts. The arrays hold its past, the last row is now
    u = house.step(i, puck, body, flag, aim)                    the next decision, 1/30 s later

The arrays are those of the contract for ONE rink, in begin() with the time first (34 rows are best). aim is the last
pitch and yaw that every stick was told, 10 x 2. In a rink that is the last command. Without it the aim is guessed from the blade.
The answer is 10 x 8, one line of controls per slot in the order of phl_brains.CONTROLS, zeros for an empty slot. The goalies'
lines are there too, their pads are in house.pads(i). house.path(i) has the 10 ms targets of the sticks that he moves finer.

He is the original: the frozen networks and plans of phl_brains/ctu, fed with what the shared state knows. He keeps plans and
memories, so show him every decision of a rink in order, also where somebody else plays. Then he says what HE would do now.
Needs PyTorch and the house weights (python -m phl_brains match verify).
"""
from argparse import ArgumentParser
from contextlib import contextmanager, nullcontext
from pathlib import Path
import io
import json
import time
from zipfile import BadZipFile, ZipFile

import numpy as np

from benchmarks.pond.bodies import AHEAD, BEND, FLOOR, LEAN, LENGTH, OFF, TOP
from phl_brains.ctu.protocol import angles, timing
from research.more_starts.rebuild import quaternion

PAST = 34
SEATS = [[0, 1, 2, 3], [5, 6, 7, 8]]
FIRST = ["4v1-g", "3v1-g"]                          # with a time limit these line-ups are answered first
CLEAN = "D01", "D02"                                # the starts of all exams. His answers there never become lessons
FOLLOW = 5.                                         # degrees between the stick and his own last order: more, and he is not sure in a swing
SIDE = np.where(np.arange(10) < 5, 1., -1.)
UP = np.array([0, 1., 0])
LOW = 2.2 * FLOOR                                   # a blade below this height lies on the ice
STEEP, OUT = 55.77, 1.89                            # steepest aim that the shaft follows. Every degree more turns it so far outwards
FLAT = 25.7                                         # steepest shaft in a slide, in degrees
FASTEST = 22.                                       # no stick in the recorded starts turns faster than this, in radians per second


def _dot(a, b):
    return (a * b).sum(-1, keepdims=True)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _rate(now, before, dt):
    """Turning speed between two sets of axes (last two dimensions are the matrix)."""
    d = now @ np.swapaxes(before, -1, -2)
    w = np.stack([d[..., 2, 1] - d[..., 1, 2], d[..., 0, 2] - d[..., 2, 0], d[..., 1, 0] - d[..., 0, 1]], -1)
    return np.clip(w / 2 / dt, -FASTEST, FASTEST)


def pose(body, hand, turn, slide):
    """The leaning body and the stick of every skater, as matrices whose columns are the axes, from the 13 numbers of the contract.

    The body stands on its skates and leans into its speed and its turn. The stick goes from the shoulder to the blade. A blade that
    lies on the ice bends that line, by the table that the pond uses."""
    o = 0 * body[..., 0]
    front = _unit(np.stack([body[..., 4], o, body[..., 5]], -1))
    right = np.stack([front[..., 2], o, -front[..., 0]], -1)
    move = np.stack([body[..., 2], o, body[..., 3]], -1)
    ahead = _dot(move, front)
    lean = np.clip(np.concatenate([LEAN[1] * ahead, LEAN[3] * ahead * turn[..., None]], -1), -.35, .35)
    up = front * lean[..., :1] + right * lean[..., 1:]
    up = up + UP * np.sqrt(1 - _dot(up, up))
    nose = _unit(front - UP * _dot(front, up) / up[..., 1:2])       # square to the lean, and seen from above still where he looks
    trunk = np.stack([np.cross(up, nose), up, nose], -1)
    place = np.stack([body[..., 0], o + .033, body[..., 1]], -1)
    shoulder = place + trunk[..., 0] * (-OFF * hand[..., None]) + trunk[..., 1] * TOP + trunk[..., 2] * AHEAD
    line = body[..., 7:10] - shoulder
    level = np.hypot(line[..., 0], line[..., 2])
    # Where the wrists must be pointing. A low blade lies on the ice, however far below it the aim goes.
    down = np.where(body[..., 8] < LOW, np.arccos(np.clip(level / LENGTH, 0, 1)), np.arctan2(-line[..., 1], level))
    line = np.stack([line[..., 0], o, line[..., 2]], -1) / np.maximum(level, 1e-6)[..., None]
    aim = (np.swapaxes(trunk, -1, -2) @ (line * np.cos(down)[..., None] - UP * np.sin(down)[..., None])[..., None])[..., 0]
    # The shaft follows down to STEEP degrees. What is more turns it outwards.
    pitch, yaw = np.degrees(np.arcsin(np.clip(-aim[..., 1], -1, 1))), np.degrees(np.arctan2(aim[..., 0], aim[..., 2]))
    yaw, pitch = np.radians(yaw + hand * OUT * np.maximum(pitch - STEEP, 0)), np.radians(np.minimum(pitch, STEEP))
    aim = (trunk @ np.stack([np.cos(pitch) * np.sin(yaw), -np.sin(pitch), np.cos(pitch) * np.cos(yaw)], -1)[..., None])[..., 0]
    level = np.hypot(aim[..., 0], aim[..., 2])
    bent = np.interp(np.degrees(np.arctan2(-aim[..., 1], level)), *BEND)
    bent = np.radians(np.where(slide > .5, np.minimum(bent, FLAT), bent))
    aim = np.stack([aim[..., 0], o, aim[..., 2]], -1) / np.maximum(level, 1e-6)[..., None]
    shaft = _unit(aim * np.cos(bent)[..., None] - UP * np.sin(bent)[..., None])
    x = _unit(np.stack([shaft[..., 2], o, -shaft[..., 0]], -1))
    return trunk, np.stack([x, np.cross(shaft, x), shaft], -1)


def rows(puck, body, flag, hand, roles, dt=1 / 30, before=None):
    """The 48 numbers per seat that the house player reads, from the arrays of the contract with the time first.

    before is what the last call gave as its second answer, for the turning speeds of the first row. Returns the rows and that."""
    puck, body, flag = (np.asarray(x, float) for x in (puck, body, flag))
    hand, here = np.asarray(hand, float), np.asarray(roles) != 0
    dt = np.broadcast_to(np.asarray(dt, float), len(body))[:, None, None]
    yaw = np.arctan2(body[..., 4], body[..., 5])
    last = yaw[:1] if before is None else before[0]
    turn = np.diff(np.concatenate([last, yaw]), axis=0)
    turn = ((turn + np.pi) % (2 * np.pi) - np.pi) / dt[..., 0]
    trunk, stick = pose(body, hand, turn, flag[..., 1])
    old = np.concatenate([stick[:1] if before is None else before[1], stick[:-1]])
    spin = _rate(stick, old, dt)
    base = stick @ np.array([0, .118, 1.328])
    b = np.zeros((len(body), 10, 48), "f4")
    b[..., 0], b[..., 1], b[..., 2] = SIDE, hand, np.asarray(roles) == 3
    b[..., 3] = flag[..., 3]
    b[..., [4, 6, 11, 13]], b[..., 5] = body[..., :4], .033
    b[..., 7:11], b[..., 15] = quaternion(trunk), turn
    b[..., 17], b[..., 18] = body[..., 6], np.hypot(body[..., 2], body[..., 3])
    b[..., [19, 20, 21, 36, 37, 35]] = flag[..., [0, 1, 2, 4, 5, 6]]
    b[..., 22:25], b[..., 25:29], b[..., 32:35] = body[..., 7:10] - base, quaternion(stick), spin
    b[..., 29:32] = body[..., 10:13] - np.cross(spin, base)
    b[:, ~here] = 0
    return b, (yaw[-1:], stick[-1:])


class House:
    """n rinks, each with its own two benches of the original house players. The large weights are shared."""

    def __init__(self, n=1, quick=True):
        from benchmarks.pond.pond import quick_cross, teams
        self.teams = teams(n)
        self.context = quick_cross if quick else nullcontext
        self.state = [None] * n

    def begin(self, i, puck, body, flag, hand, roles, aim=None):
        """Start a play. Rows of the past first, now last. A shorter past is filled up with its first row."""
        from phl_brains.ctu.openings import Opening
        puck, body, flag = (np.asarray(x, float)[-PAST:] for x in (puck, body, flag))
        miss, n = PAST - len(puck), len(puck)
        roles = np.asarray(roles)
        dt = np.array([timing(k) / 100 for k in range(-n, 0)])
        b, before = rows(puck, body, flag, hand, roles, dt)
        b, f = np.concatenate([np.repeat(b[:1], miss, 0), b]), np.zeros((PAST, 12), "f4")
        f[:, 0], f[miss:, 4:10] = np.arange(1 - PAST, 1), puck
        f[:miss, 4:10] = puck[0]
        spin = np.array([0, 0, 0, 1, 0, 0, 0], "f4")
        play = Opening("tap", "tap", int(np.flatnonzero(roles)[0]), f, b, roles.astype("i4"), spin)
        self.state[i] = dict(k=0, hand=np.asarray(hand, float), roles=roles, before=before, play=play)
        self.teams[i].skating.assign(1)
        self.teams[i].begin(play)
        return self._ask(i, puck[-1], b[-1], aim)

    def step(self, i, puck, body, flag, aim=None):
        """The next decision of rink i. puck 6, body 10 x 13, flag 10 x 7, aim 10 x 2."""
        s = self.state[i]
        s["k"] += 1
        b, s["before"] = rows(puck[None], np.asarray(body)[None], np.asarray(flag)[None], s["hand"], s["roles"],
                              timing(s["k"] - 1) / 100, s["before"])
        return self._ask(i, puck, b[0], aim)

    def _ask(self, i, puck, b, aim):
        import torch
        from phl_brains.ctu.protocol import Frame
        s, team = self.state[i], self.teams[i]
        k, f = s["k"], np.zeros(12, "f4")
        f[0] = f[2] = k
        f[4:10] = puck
        extra = np.zeros((10, 12), "f4")
        extra[:, :2] = angles(b) if aim is None else np.asarray(aim)
        with torch.inference_mode(), self.context():
            s["frame"] = frame = Frame(f, s["play"].spin.copy(), b, extra)
            s["command"] = u = team.step(frame)
            s["path"] = team.skating.wrists(frame, k, u)
        return np.where((s["roles"] != 0)[:, None], u[:, :8], 0).astype("f4")

    def path(self, i):
        return self.state[i]["path"]

    def pads(self, i):
        s = self.state[i]
        return np.where((s["command"][:, 3:4] != 0) & (s["roles"] == 3)[:, None], s["command"][:, 8:12], 0)

    def notes(self, i):
        """What he had in mind, per skater whose turn it was: rows of numbers from his own log."""
        return [row for bench in self.teams[i].skating.benches for row in bench.logs]


# ---- answers to recorded shifts ------------------------------------------------------------------------------------

def opening(tape, roles, start=None, mode=None):
    """The start of a recorded shift and the first decision that can be answered. A public start brings its past with it."""
    from phl_brains.ctu import openings
    if start in openings.ALL or start in openings.SOLO:
        play = openings.schedule([start], mode)[0]
        if np.array_equal(play.roles, roles) and np.abs(play.b[-1, :, [4, 6]] - tape["b"][0][:, [4, 6]].T).max() < .5:
            return play, 0
    first = PAST - 1                                # no known past: his answers begin when he has seen 33 decisions
    f = tape["f"][:PAST].copy()
    f[:, 0] = np.arange(1 - PAST, 1)
    return openings.Opening("tape", "tape", int(np.flatnonzero(roles)[0]), f, tape["b"][:PAST].copy(), np.asarray(roles, "i4"),
                            tape["spin"][first].copy()), first


def answers(team, tape, play, first=0):
    """His orders T,10,12 for every seat at every decision of a tape, and what he was busy with T,10."""
    import torch
    from benchmarks.pond.pond import quick_cross
    from phl_brains.ctu.protocol import Frame
    T = len(tape["commands"])
    out, busy = np.zeros((T, 10, 12), "f4"), np.zeros((T, 10), "i1")
    team.skating.assign(1)
    team.begin(play)
    with torch.inference_mode(), quick_cross():
        for k in range(first, T):
            frame = Frame(*(tape[q][k].copy() for q in ("f", "spin", "b", "extra")))
            frame.f[[0, 2]] = k - first
            u = team.step(frame)
            team.skating.wrists(frame, k - first, u)
            out[k], busy[k] = u, team.skating.plan[:, 10]
    return out, busy


HEARD = []                                          # the ear of the shift that is played now, for helper.py


class Ear:
    """The house team as a match uses it. It works as always, and his line for every seat is kept."""

    def __init__(self, team):
        self.team, self.orders, self.busy, self.sent = team, [], [], (-1, -1)

    def step(self, frame):
        u = self.team.step(frame)
        self.orders.append(u.copy())
        self.busy.append(self.team.skating.plan[:, 10].astype("i1"))
        self.sent = [getattr(bench, "sent", -1) for bench in self.team.skating.benches]      # when each bench launched its last pass or shot
        return u

    def __getattr__(self, name):
        return getattr(self.team, name)


@contextmanager
def listening():
    """Matches of research.teamplay.play inside of this write a house.npz next to every tape.npz: what he would have done, in every
    seat. The host asks him anyway, so it costs nothing, and the line at the top of this file needs no second look at these shifts."""
    from phl_brains.ctu import house
    from research.teamplay import play as stage
    load, leg, ears = house.load, stage.leg, []

    def hear(*args, **more):
        ears.append(Ear(load(*args, **more)))
        HEARD[:] = ears[-1:]
        return ears[-1]

    def loud(dest, *args, **more):
        ears.clear()
        result = leg(dest, *args, **more)
        np.savez_compressed(Path(dest) / "house.npz", orders=np.array(ears[-1].orders), busy=np.array(ears[-1].busy))
        return result

    house.load, stage.leg = hear, loud
    try:
        yield
    finally:
        house.load, stage.leg = load, leg


def cut(orders, busy, stick):
    """The words of passes and shots that did not go on, T,10. orders and busy are what he said, stick T,10,2 where it was before each decision."""
    # In a pass or a shot his orders of the next twelve decisions are fixed. They only fit if the stick went where he said.
    T = len(orders)
    apart = np.zeros((T, 10))
    apart[1:] = np.abs(stick[1:] - orders[:-1, :, 6:8]).max(-1)
    goes_on = np.zeros((T, 10), bool)
    goes_on[1:] = np.isin(busy[1:], (2, 6)) & (busy[1:] == busy[:-1])
    lost = np.zeros((T, 10), bool)
    for t in range(1, T):
        lost[t] = goes_on[t] & (lost[t - 1] | (apart[t] > FOLLOW))
    for t in range(T - 2, -1, -1):                  # and nobody learns from him how one begins that does not go on (CLAUDE-DOUBTER)
        lost[t] |= lost[t + 1] & goes_on[t + 1]
    return lost


def sheet(tape, play, orders, busy, first=0, duration=None):
    """One shift as a dict in the shapes at the top of this file. orders and busy are what he said, play is the start of the shift."""
    from research.brain.see import compact
    T, roles = len(orders), np.asarray(play.roles)
    there, orders = roles != 0, np.array(orders[..., :8])
    near = np.abs(orders - tape["commands"][:T, :, :8]).max(-1) < 1e-3
    his = near[first:].mean(0) > .98                # one seat in a thousand decisions may round to another choice on another machine
    sure = there & ~cut(orders, busy, tape["extra"][:T, :, :2]) & (np.arange(T)[:, None] >= first)
    body, flag, hand = compact(tape["b"][:T])
    past = compact(play.b[-4:-1]) if not first else [np.repeat(q[:1], 3, 0) for q in (body, flag)]
    t = np.arange(T) / 30
    two = lambda x: np.stack([x[:, s] for s in SEATS], 1)
    return dict(puck=tape["f"][:T, 4:10].astype("f4"), body=body, flag=flag, hand=hand[0], roles=roles.astype("i8"),
                time=t.astype("f4"), remaining=((duration or T) / 30 - t).astype("f4"), body_past=past[0], flag_past=past[1],
                controls=two(orders * there[:, None]), mask=two(sure), played=two(tape["commands"][:T, :, :8]), busy=two(busy),
                his=np.stack([his[s] & there[s] for s in SEATS]))


def tapes(folder):
    """Every recorded shift below a folder: a name, the facts about it, and a function that reads its arrays."""
    folder = Path(folder)

    def read(f):
        with np.load(f, allow_pickle=False) as z:
            return dict(z)

    def told(f):
        """The facts, or nothing: a shift that broke off has a tape but no score."""
        try:
            facts = json.loads(f.read_text(encoding="utf-8"))
            return facts if isinstance(facts, dict) else {}
        except (OSError, ValueError):
            return {}

    for path in sorted(folder.rglob("tape.npz")):
        facts = told(path.parent / "score.json")
        name = "-".join(path.parent.relative_to(folder).parts) or path.parent.name
        if "roles" not in facts:
            print(f"SUMMARY {name} has no score.json, so it is left out", flush=True)
            continue
        heard = path.with_name("house.npz")
        yield name, facts, lambda path=path, heard=heard: read(path) | (read(heard) if heard.is_file() else {})
    for path in sorted(folder.rglob("*.zip")):
        facts = told(path.with_suffix(".json"))
        if not facts.get("legs"):
            continue
        try:
            with ZipFile(path) as z:
                legs = [n for n in z.namelist() if n.startswith("leg-") and n.endswith(".npz")]
        except (OSError, BadZipFile):
            print(f"SUMMARY {path.name} cannot be read, so it is left out", flush=True)
            continue
        for item, leg in zip(facts.get("legs", ()), legs):
            def get(path=path, leg=leg):
                with ZipFile(path) as z:
                    return read(io.BytesIO(z.read(leg)))
            yield f"{path.stem}-{leg[:-4]}", dict(item, mode=facts.get("mode") or facts.get("spec", {}).get("mode")), get


def main():
    from phl_brains.ctu import cli, house
    from research.brain.net import swap
    ask = ArgumentParser(description=__doc__.split("\n")[0])
    ask.add_argument("tapes", type=Path, nargs="?", help="A folder with recorded shifts")
    ask.add_argument("--out", type=Path, default=Path("local/answers"))
    ask.add_argument("--only", default="", help="Only shifts whose name has this in it")
    ask.add_argument("--minutes", "--limit-minutes", dest="minutes", type=float, default=1e9, help="Start no new shift after this time. The same line goes on later")
    ask.add_argument("--weights", type=Path)
    ask.add_argument("--all", action="store_true", help=f"Also shifts from {' and '.join(CLEAN)}. Never learn from those")
    ask.add_argument("--smoke", action="store_true", help="Answer two seconds of a shift that lies in the checkout")
    args = ask.parse_args()
    cli.numerics()
    try:
        team = house.load(args.weights) if args.weights else house.load()
    except ValueError as error:
        if not args.smoke:
            raise
        from research.brain.see import compact      # a machine without the game: only what he sees can be tried
        facts, get = bundled(60)
        tape = get()
        body, flag, hand = compact(tape["b"])
        seen, _ = rows(tape["f"][:, 4:10], body, flag, hand[0], facts["roles"], np.full(len(tape["b"]), .03))
        return print(f"SUMMARY {error} Built the rows of {len(seen)} moments and asked nobody. Good numbers: {bool(np.isfinite(seen).all())}")
    begun, total, count = time.time(), 0., 0
    if args.smoke or args.tapes is None:
        work = [("smoke", *bundled(60))]
    else:
        found = [w for w in tapes(args.tapes) if args.only in w[0]]
        work = sorted((w for w in found if args.all or w[1].get("start") not in CLEAN), key=lambda w: FIRST.index(w[1].get("mode")) if w[1].get("mode") in FIRST else 9)
        if len(work) < len(found):
            print(f"SUMMARY {len(found) - len(work)} shifts begin at {' or '.join(CLEAN)} and are left out, these starts stay clean for the exams", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"SUMMARY house answers: {len(work)} shifts", flush=True)
    for name, facts, get in work:
        path = args.out / f"{name}.npz"
        if path.is_file() and not args.smoke:
            continue
        if time.time() - begun > 60 * args.minutes:
            print("SUMMARY stopped by the clock, type the same line again", flush=True)
            break
        try:
            tape, clock = get(), time.perf_counter()
            play, first = opening(tape, facts["roles"], facts.get("start"), facts.get("mode"))
            said = (tape["orders"], tape["busy"]) if "orders" in tape else answers(team, tape, play, first)
            s = sheet(tape, play, *said, 0 if "orders" in tape else first, facts.get("duration"))
            clock = time.perf_counter() - clock
        except Exception as error:                  # one broken shift does not stop the others
            print(f"SUMMARY {name} could not be answered: {type(error).__name__}", flush=True)
            continue
        part = path.with_suffix(".part")
        with part.open("wb") as f:
            np.savez_compressed(f, **s, facts=np.array(json.dumps(dict(name=name, start=facts.get("start"), mode=facts.get("mode")))))
        swap(part, path)
        total, count = total + clock, count + len(s["time"])
        ours, on = ~s["his"] & (s["roles"][SEATS] > 0), s["roles"][SEATS] > 0
        same = (np.abs(s["controls"][..., :5] - s["played"][..., :5]).max(-1) == 0)
        print(f"{name} {facts.get('mode')} {len(s['time'])} moments, {on.sum()} skaters, {(s['his'] & on).sum()} his own. "
              f"Sure {s['mask'][:, on].mean():.1%}. Seats of others: {ours.sum()}, same keys as he {same[:, ours].mean() if ours.any() else np.nan:.1%}. "
              f"{1000 * clock / len(s['time']):.0f} ms a moment", flush=True)
    if count:
        print(f"SUMMARY {count} moments, {1000 * total / count:.1f} ms each, {count / total:.0f} a second on one processor", flush=True)


def bundled(n=None):
    """The first of the six shifts that lie in the checkout, as (facts, function)."""
    from phl_brains.ctu import openings
    from phl_brains.ctu.verify import __file__ as here
    with np.load(Path(here).with_name("reference.npz"), allow_pickle=False) as z:
        end = min(int(z["ends"][0]), (n or 10 ** 9) + 1)
        tape = {k: z[k][:end] for k in ("f", "b", "spin", "extra")} | {"commands": z["commands"][:end - 1]}
    return dict(roles=openings.schedule(["D01"])[0].roles.tolist(), start="D01", mode="5v5"), lambda: tape


if __name__ == "__main__":
    main()
