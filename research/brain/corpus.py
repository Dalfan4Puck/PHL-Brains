"""The school book: people's games and bots' shifts in the shapes of README.md, and the loader that the training uses.

    python -m research.brain.corpus build                 # from nothing to finished lessons in local/lessons
    python -m research.brain.corpus --smoke               # tiny lessons from the clips in this checkout, no download

It fetches the public recordings, checks their SHA-256 and writes one file for each game of people and for each series of
bots' shifts. After a stop, type it again: finished files stay. --out FOLDER, --packs FOLDER with packs that are already on
the disk, --limit-minutes 40, --only G061 stock-4v1.

    from research.brain.corpus import Corpus
    lessons = Corpus("local/lessons", "cuda")             # games="train", "people", "bots", "check", "held" or a list of names
    b = lessons.batch(256, 32)                            # n = 256 windows of T = 32 ticks, 30 ticks a second
    obs = b.look()                                        # n, T, 2, 4, 152: what the eight skaters see

THE SHAPES, float32 if nothing else is said. [2, 4] are red slots 0 to 3 and blue slots 5 to 8.

    puck  n, T, 6     body  n, T, 10, 13     flag  n, T, 10, 7     the state of the contract
    hand  n, T, 10    roles n, T, 10 int64                         the same number in the whole window
    body3, flag3      like body and flag, three ticks earlier      for see.look
    time, remaining   n, T            seconds of a made-up shift of 30 s, because people's shifts have no such clock
    controls          n, T, 2, 4, 8   what each skater orders AT tick t. It shows up in the state of tick t + 1. Learn this
    played            n, T, 2, 4, 8   what was really ordered. The same here, but not where a teacher gives advice to somebody else
    before            n, 2, 4, 8      what was ordered one tick before the window. The last order that a skater knows is before, then played
    mask              n, T, 2, 4      bool: learn from this skater at this tick. Not from fallen or missing ones
    sure              n, T, 2, 4      bool: his two stick angles can be trusted too. Always true for bots
    who               n, 2, 4 int64   who played: an index into WHO
    weight            n               the chance of this window under fair drawing, divided by its real chance. Multiply the loss with it:
                                      windows are also chosen by what comes, and without it passes and shots look too likely
    game, tick        n int64         where the window starts: lessons.names[game], and the tick in that file
    cut               n bool          a small line-up, made of a full one: who had no part in the play was taken off the ice

WHAT CAME AFTER, n, T each. Labels to learn from, never something that a skater sees. A slot is 0 to 9, -1 is nobody, -2 is
not known: the recording ends before, or it is somebody who was taken off the ice. Its seconds say nothing then.

    owner             int64   the skater who controls the puck now, by the rules of phl_brains/ctu/tracking.py
    held, later       int64   the last one who controlled it, now and 2 s later
    goal, goal_in     1 red or -1 blue scores next, 0 the recording ends without a goal. Seconds until then. In a cut window a goal counts
                      only if nobody who was taken away has a part in the play before it. Better learn nothing about goals where b.cut is true
    shot, shot_in     int64   who shoots next at a net. Seconds until then, 99 if nobody does before the recording ends
    passer, receiver, pass_in the next pass that arrives, and the seconds until it leaves the stick
    marks             n, T, 2, 4 int64   of passes.py: 1 gives a good pass now, 2 gets free for it, 3 gives the puck away, 0 else

SMALL LINE-UPS. People always play four against four and two goalies. So in one window of three everybody who has no part in the
play is taken off the ice, and people teach 3v2, 2v1 and 1v1 too. Only games="train" does that. Corpus(..., small=0) turns
it off. All other windows are the same with and without it. Among the cut windows every small line-up comes equally often.

HOW EXACT. A state is stored in whole numbers of 16 bits. A place is at most 1 mm off, a speed 1.25 mm/s. The recordings
themselves are rounded to 1 mm. Half precision floats would have steps of 3 cm at 40 m.

THE CONTROLS. A bot's tape has every order, also the stick angles. In people's recordings the keys, the slide, the stop and
the roll are the ones that show one tick later. On the tapes, where both are written down, that rule finds them all.
People's "sprint" is the sprint that really happened: a key held with an empty tank does not show. Their two stick angles
are not recorded, see angles(). Bots' shifts begin with the 4th tick, because see.look needs the state three ticks earlier.

WHAT NOBODY LEARNS FROM. The games G085 to G089, and every bots' shift that begins at D01 or D02: there the exam begins.
"""

import hashlib
import json
import os
import re
import time
import zlib
from argparse import ArgumentParser
from dataclasses import dataclass, fields
from functools import lru_cache
from http.client import HTTPException
from pathlib import Path
from types import SimpleNamespace
from zipfile import BadZipFile, ZipFile

import numpy as np

FORMAT, MADE = 1, 3                                     # the layout that the loader reads, and the version of the builder. A new
                                                        # number makes every machine build all lessons again. Only if files change
FOLDER, TRIAL, PACKS, TAPES = Path("local/lessons"), Path("local/lessons-smoke"), Path("local/replays"), Path("local")
PEOPLE = tuple(f"G{i:03d}" for i in range(1, 113))      # G113 to G120 stay closed, pack 13 is for checks, 14 and 15 are never opened
CHECK = (*(f"G{i:03d}" for i in range(85, 90)), "E08")   # never in "train"
HELD = "D01", "D02"                                     # no shift from these starts is ever learned from: the exam of the brain begins there
SMOKE = dict(E01="train", E02="train", E08="dev", T01="tape")    # what lies in the checkout: clips of people, one tape
SMALL = 1 / 3                                           # so many windows of people's full lines become small line-ups, see Corpus.idle
ORDER = (9, 8, 7, 10, 11, 6, 4, 1, 2, 5, 3, 12)         # packs: the newest build of the game first, then those with top games
ENOUGH = 10                                             # games that make the lessons worth training on
WHO = ("nobody", "elite", "ranked", "house",            # only ever add at the end. A person in a top game, in a ranked game,
       "Rush", "Edge", "Stride", "Gather", "Gather Lines", "Cradle", "Cradle Lines", "Route", "Bend", "Advance", "Tempo",
       "Patient", "Craft", "Pocket", "Pocket Two", "Drive", "Setup", "Flow", "Active", "Course", "Coach", "Snap", "Finish",
       "Exit", "Lanes", "Feet", "Link",                 # the house player (Outlet), and the featured forwards of our matches
       "Brain", "teacher")                              # our own brain's deeds, and what the teacher of a place says (apprentice.py)
SKATERS = (0, 1, 2, 3, 5, 6, 7, 8)
SHIFT = 30.0                                            # seconds of a shift in the game with bots
LAG = 3                                                 # a skater sees everybody else three ticks late
END = 3                                                 # ticks cut from the end of a stretch: their orders are not known

# How much more often such a moment is shown. They add up: a shot from a rush near the net counts 1 + 3 + 3 + 2.
RARE = dict(near=1, fight=1, net=2, lost=2, shot=3, passing=3, rush=3, goal=3)
NEEDED = "puck", "body", "keys", "order", "aim", "owner", "tick", "start", "hand", "roles", "who", "goal", "shots", "passes"
# What one unit of the 16 bit numbers is worth: metres, metres a second, or parts of one.
PUCK = np.array([.001, .001, .002, .002, .002, .002], "f4")
BODY = np.array([.001, .002, .001, .001, *[1 / 32000] * 3, .001, .001, .002, .0025, .0025, .0025], "f4")
ANGLE = .01                                             # degrees
# What changes its sign in a mirror: everything that points across the rink, and the side of the stick.
MIRROR = dict(puck=(0, 3), body=(0, 2, 4, 7, 10), flag=(4, 6), controls=(0, 5, 7))


# ---- writing the lessons -------------------------------------------------------------------------------------------

def pack(flag):
    """sprint pivot brake fallen strafe drive roll as one number of 12 bits."""
    f = flag.astype("i2")
    return (f[..., 0] | f[..., 1] << 1 | f[..., 2] << 2 | f[..., 3] << 3 | f[..., 4] + 1 << 4 | f[..., 5] + 1 << 6 | f[..., 6] + 4 << 8).astype("i2")


def whole(a, unit):
    n = np.rint(a / unit)
    if np.abs(n).max(initial=0) > 32767:
        raise ValueError("A number does not fit into 16 bits")
    return n.astype("i2")


def positions(z):
    """1 forward, 2 defence for the four skaters of a side. z: T, 4, how far each one is up the ice.

    The recordings do not say it, and the slot says nothing: slots 0 and 1 are the two foremost in 16% of the stretches,
    chance is 17%. The two who stand further up the ice over the whole stretch are the forwards.
    """
    role = np.full(4, 2)
    role[np.argsort(-z.mean(0), kind="stable")[:2]] = 1
    return role


@lru_cache(maxsize=1)
def wrists():
    """The part that reads people's stick angles from their blades, and its fingerprint. None as long as it does not exist."""
    try:
        from research.brain import wrists as part
        return part, hashlib.sha256(Path(part.__file__).read_bytes()).hexdigest()[:12]
    except ImportError:
        return None, "stand-in"


def human(name):
    """Is this a game of people? The other files are shifts of bots."""
    return name[0] in "GE" and name[1:].isdigit()


def edition(name):
    """What a finished file was made with. When one of these changes, build makes the file again."""
    if not human(name):
        return f"{MADE} without {' '.join(HELD)}"
    return f"{MADE} {wrists()[1]}"


def angles(body, flag, hand, start):
    """Pitch and yaw that each player gave at each tick of a recording, and where they can be trusted. T, 10, 2 and T, 10.

    wrists.py turns the rule of the stick round. Without it there is a stand-in: the aim that puts the stick where the
    blade is two ticks later. On the tapes of bots, where the aim is known, that is 1.7 degrees off in pitch and 0.8 in
    yaw in the middle case, 7.5 cm on the ice when the aim moves fast. One tick later or earlier is three times worse.
    """
    part = wrists()[0]
    if part:
        return part.infer(body.astype("f4"), flag, hand, np.array([1, 1, 2, 2, 3] * 2), start)[:2]
    b = body[np.minimum(np.arange(len(body)) + 2, np.repeat(start[1:], np.diff(start)) - 1)]
    front = b[..., 4:6] / np.maximum(np.linalg.norm(b[..., 4:6], axis=-1, keepdims=True), 1e-4)
    right = np.stack((front[..., 1], -front[..., 0]), -1) * hand[..., None]
    tip = b[..., [7, 9]] - b[..., :2]
    x, z = (tip * right).sum(-1) + .5, (tip * front).sum(-1) - .3        # seen from the top hand: REFERENCE.md
    pitch = np.degrees(np.arccos(np.clip(np.hypot(x, z) / 2.5, 0, 1)))
    pitch = np.where(b[..., 8] > 1.5, -pitch, pitch)
    return np.stack((pitch.clip(-25, 80), (np.degrees(np.arctan2(x, z)) * hand).clip(-92.5, 92.5)), -1), flag[..., 3] == 0


def happened(puck, body, fallen, roles):
    """Who controls the puck at each tick of a stretch, the passes that arrived and the hard shots at a net."""
    from phl_brains.ctu import tracking
    roles, t = np.asarray(roles), np.arange(len(puck))
    skater = (roles == 1) | (roles == 2)
    gap = np.linalg.norm(body[:, :, 7:10] - puck[:, None, :3], axis=-1)
    gap[:, roles == 0] = np.inf
    near, two = gap.argmin(1), np.partition(gap, 1, axis=1)
    slip = np.linalg.norm(body[t, near, 2:4] - puck[:, [3, 5]], axis=-1)
    clear = skater[near] & (two[:, 0] < .88) & (two[:, 1] - two[:, 0] > .12) & (slip < 8) & (fallen[t, near] == 0) & (puck[:, 1] < .5)
    spells, owner = tracking.spells(np.where(clear, near, -1), gap)
    passes = [(a[1] - 1, a[2], b[0], b[2]) for a, b in zip(spells, spells[1:]) if tracking.pass_between(a, b, puck, gap)]
    pace = np.linalg.norm(body[:, :, 2:4], axis=-1)
    return owner, passes, [(s["frame"], s["actor"], s["target"]) for s in tracking.shots(puck, gap, pace, skater)]


def marks(one):
    """The marks of passes.py for each skater at each tick of a file: T, 8. They are worked out at every start, a third of a second for
    a game, and stand in no file. So a better rule there does not make anybody build the lessons again."""
    from research.brain import passes
    puck, body, fallen = one["puck"] * PUCK, one["body"] * BODY, unpack(torch.from_numpy(one["keys"]))[..., 3].numpy()
    return np.concatenate([passes.marks(passes.Clip(puck[a:b], body[a:b], roles, fallen[a:b]), overlooked=False)[:, SKATERS]
                           for a, b, roles in zip(one["start"], one["start"][1:], one["roles"])]).astype("i1")


def lesson(name, stretches, **info):
    """The arrays of one file. A stretch: dict(puck, body, flag, hand, roles, who, order, aim, sure, tick, goal), T ticks each."""
    rows = {k: np.concatenate([s[k] for s in stretches]) for k in ("puck", "body", "flag", "order", "aim", "sure", "tick")}
    seat, start = list(SKATERS), np.cumsum([0, *(len(s["puck"]) for s in stretches)])
    events = [happened(s["puck"], s["body"], s["flag"][..., 3], s["roles"]) for s in stretches]
    return dict(
        puck=whole(rows["puck"], PUCK), body=whole(rows["body"], BODY), keys=pack(rows["flag"]),
        order=pack(rows["order"][:, seat]) | rows["sure"][:, seat].astype("i2") << 12, aim=whole(rows["aim"][:, seat], ANGLE), tick=rows["tick"].astype("i4"),
        start=start, owner=np.concatenate([e[0] for e in events]).astype("i1"),
        passes=np.array([(a + i, j, b + i, k) for i, e in zip(start, events) for a, j, b, k in e[1]], "i4").reshape(-1, 4),
        shots=np.array([(a + i, j, on) for i, e in zip(start, events) for a, j, on in e[2]], "i4").reshape(-1, 3),
        **{k: np.array([s[k] for s in stretches], "i1") for k in ("hand", "roles", "who", "goal")},
        info=np.array(json.dumps(dict(name=name, format=FORMAT, made=edition(name), **info))))


def recording(puck, body, flag, hand, start, tick, who, goal):
    """The unbroken stretches of a recording of people, with their orders. Those of the last ticks are not known, so they go."""
    aim, sure = angles(body, flag, np.repeat(hand, np.diff(start), 0).astype("f4"), start)
    out = []
    for k, (a, z) in enumerate(zip(start, start[1:] - END)):
        if z - a >= 30:
            up = body[a:z, :, 1] * np.where(np.arange(10) < 5, 1, -1)
            out.append(dict(puck=puck[a:z], body=body[a:z], flag=flag[a:z], order=flag[a + 1:z + 1], aim=aim[a:z], sure=sure[a:z], tick=tick[a:z],
                            hand=hand[k], who=[WHO.index(who)] * 10, roles=[*positions(up[:, :4]), 3, *positions(up[:, 5:9]), 3], goal=goal[k]))
    return out


def person(name, tier, packs):
    """A full game of people."""
    from research.danger.run import scorers
    from research.replays import load
    g = load(name, packs)                               # it has no goal event, scorers sees the puck enter a net at the very end
    return lesson(name, recording(g.puck, g.body, g.flag, g.hand, g.start, g.offset, tier, scorers(g)), source="people", build=g.build, tier=tier)


def sample(name, split):
    """The short clips of one bundled game, for a test without a download."""
    from phl_brains.challenge.data import clips
    parts = list(clips(split, "all", game=name))
    puck, rows = np.array([f[0] for c in parts for f in c.packed]) / 1000, np.array([f[1:] for c in parts for f in c.packed])
    size = [len(c.packed) for c in parts]
    return lesson(name, recording(puck, rows[..., :13] / 1000, rows[..., 16:23], np.array([c.hands for c in parts]), np.cumsum([0, *size]),
                                  np.concatenate([np.arange(n) for n in size]), "elite", [0] * len(parts)), source="clips", build="1572", tier="elite")


def shift(tape, roles, red, blue, goal=0):
    """One shift of bots. Every seat is the house player but the two featured forwards in slots 0 and 5."""
    from research.brain.see import compact
    b, orders = tape["b"], tape["commands"]
    T = len(orders)
    body, flag, hand = compact(b[:T])
    order = np.concatenate((orders[..., 2:5], b[1:T + 1, :, 3:4], orders[..., [0, 1, 5]]), -1).astype("i4")
    who = [WHO.index("house" if r else "nobody") for r in roles]
    who[0], who[5] = (WHO.index(w) if r else 0 for w, r in ((red, roles[0]), (blue, roles[5])))
    return dict(puck=tape["f"][:T, 4:10], body=body, flag=flag, order=order, aim=orders[..., 6:8], sure=np.ones((T, 10), bool), tick=np.arange(T),
                hand=hand[0], who=who, roles=roles, goal=goal)


def series():
    """The published shifts of bots. Name: who is red in odd shifts, who is blue, and how to read them from a folder."""
    from examples import rink
    from examples.craft import shifts as craft
    from examples.drive import duels
    from examples.flow import records as flow
    from research.pocket_ctu import run as pocket
    from research.teamplay import recovery, stock
    from research.teamplay.link import records as link

    def setup(folder):
        import io
        from zipfile import ZipFile
        files = {"setup-duels.zip": (23872829, "491427c0e66b3e2283248f786e1272f4b02fbb899f77f9ad4297788664553dcb"),
                 "setup-duels.json": (128772, "441f3999a3b665070522e3b4121987089bbe141c8659122f9c3c16db7b7d89b6")}
        read = lambda k: duels.verified(folder, k, True, assets=files, base=duels.BASE.replace("drive-games", "setup"))
        with ZipFile(io.BytesIO(read("setup-duels.zip"))) as z:
            for j, leg in enumerate(json.loads(read("setup-duels.json"))["legs"], 1):
                with np.load(io.BytesIO(z.read(f"leg-{j:02d}.npz")), allow_pickle=False) as tape:
                    yield j, leg, dict(tape)

    house = lambda name: "house" if name == "Outlet" else name
    out = {}
    for m in ("4v1", "3v1", "2v1", "3v2", "2v2", "3v3", "4v2", "4v3", "5v5", "1v1"):
        out[f"stock-{m}"] = "house", "Gather" if m == "1v1" else "Cradle Lines", lambda d, m=m: stock.shifts(m, d / "stock", fetch=True)
    for k, (a, b, _) in link.TRIALS.items():
        out[f"link-{k}"] = a, house(b), lambda d, k=k: link.shifts(k, d / "link", fetch=True)
    for k, (a, b) in rink.MATCHES.items():
        out[f"rink-{k}"] = a, b, lambda d, k=k: rink.readings(k, d / "rink", fetch=True)
    for k, a in dict(smooth="Flow", active="Active", course="Course", coach="Coach", snap="Snap", finish="Finish").items():
        out[f"flow-{k}"] = a, "Gather", lambda d, k=k: flow.shifts(d / "flow", True, style=k)
    for k, a in dict(exit="Exit", lanes="Lanes").items():
        out[f"flow-{k}"] = a, "Gather", lambda d, k=k: recovery.shifts(k, d / "flow", fetch=True)
    for k in craft.PACKS:
        out[f"craft-{k}"] = "Craft", "Gather", lambda d, k=k: craft.readings(k, d / "entries", fetch=True)
    out["pocket-one"] = "Pocket", "Gather", lambda d: pocket.shifts(d / "pocket-ctu", True)
    out["pocket-two"] = "Pocket Two", "Gather", lambda d: pocket.shifts(d / "pocket-ctu", True, second=True)
    out["drive-duels"] = "Drive", "Gather", lambda d: duels.readings(d / "drive-games", fetch=True)
    out["setup-duels"] = "Setup", "Gather", lambda d: setup(d / "setup-games")
    return out


def parted(name, shifts):
    """The files of a series: the lessons, and under held-NAME the shifts from the starts of the exam, which only check. shifts: start, shift."""
    parts = {name: [q for q in shifts if q[0] not in HELD], f"held-{name}": [q for q in shifts if q[0] in HELD]}
    return {n: lesson(n, [s for _, s in part], source="bots", build="1692", tier="", starts=[k for k, _ in part], of=sorted(k for k in parts if parts[k]))
            for n, part in parts.items() if part}


def bots(name, folder, how=None):
    """The files of one series. The featured player wears red in every other shift."""
    a, b, read = how or series()[name]
    return parted(name, [(leg["start"], shift(tape, leg["roles"], *((a, b) if j % 2 else (b, a)), leg["goal"])) for j, leg, tape, *_ in read(Path(folder))])


def published(name, folder, how):
    """bots() from the downloads. A file on the disk that is not the published one, mostly half a download of an older version of this
    code, gets another name. Then the next try fetches it again, and nothing is lost."""
    try:
        return bots(name, folder, how)
    except ValueError as e:
        file = re.search(r"differs for ([\w.-]+)$", str(e))
        for p in list(Path(folder).glob(f"*/{file[1]}*")) if file else ():
            if p.suffix in (".zip", ".json", ".npz"):
                p.replace(p.with_name(p.name + ".bad"))
        raise


def bundled():
    """The six shifts of full lines, 56 s, that lie in the checkout: D01 to D06, the house player in every seat."""
    from phl_brains.ctu import openings
    from phl_brains.ctu.verify import __file__ as here
    with np.load(Path(here).with_name("reference.npz"), allow_pickle=False) as z:
        r = {k: z[k] for k in ("b", "f", "commands", "ends")}
    out = []
    for start, a, b in zip(openings.DEV, [0, *r["ends"]], r["ends"]):
        tape = {k: r[k][a:b] for k in ("b", "f")} | {"commands": r["commands"][a:b - 1]}
        out.append((start, shift(tape, openings.schedule([start])[0].roles.tolist(), "house", "house")))
    return parted("T01", out)


def save(path, arrays):
    """Write next to the target, then rename. A stop never leaves half a file under the right name."""
    part = path.with_name(f"{path.stem}.{os.getpid()}.part")
    with part.open("wb") as f:
        np.savez(f, **arrays)
    for _ in range(40):                                 # Windows may hold a new file for a moment
        try:
            return part.replace(path)
        except PermissionError:
            time.sleep(.25)
    part.replace(path)


def made(path):
    """The facts about a file. None if the loader cannot use it: missing, cut off, damaged or too old."""
    try:
        with ZipFile(path) as z:
            if z.testzip():                             # reads everything and compares the check sums, a second for all games
                return None
        with np.load(path, allow_pickle=False) as z:
            info = json.loads(str(z["info"]))
            return info if info["format"] == FORMAT and set(NEEDED) <= set(z.files) and (info["source"] != "bots" or "starts" in info) else None
    except Exception:                                   # random bytes can break in any way
        return None


def done(path):
    """True if this file was finished by this version. The others are made again."""
    return (made(path) or {}).get("made") == edition(path.stem)


TROUBLE = OSError, ValueError, KeyError, HTTPException, BadZipFile, EOFError, zlib.error       # no network, no room, a held or a damaged file


def stubborn(what, job, tries=3):
    """Do a job that needs the network. When the line breaks: wait, then ask again."""
    for k in range(tries):
        try:
            return job()
        except TROUBLE as e:
            print(f"  {what}, try {k + 1} of {tries}: {e}", flush=True)
            if k == tries - 1:
                raise
            time.sleep(5 * 3 ** k)


def build(out=FOLDER, packs=PACKS, limit=None, only=None, smoke=False, tapes=TAPES):
    """One file for every open game and every series of bots. Gives the number of finished games and what is missing."""
    from phl_brains.challenge.archive import catalog, fetch
    from research.replays import ARRAYS
    out, clock, missing = Path(out), time.perf_counter(), []
    out.mkdir(parents=True, exist_ok=True)
    spent = lambda: (time.perf_counter() - clock) / 60

    def make(name, job):
        if limit and spent() > limit:
            return missing.append(name)
        for n, a in job().items():
            save(out / f"{n}.npz", a)
            print(f"{n:22} {len(a['puck']) / 1800:5.1f} min of play, after {spent():5.1f} min", flush=True)

    def wanted(name):
        """A series of bots can have two files, see parted. Each of them knows the names of both."""
        info = made(out / f"{name}.npz") or made(out / f"held-{name}.npz") or {}
        return (not only or name in only) and not all(done(out / f"{n}.npz") for n in info.get("of", [name]))

    if smoke:
        for name, split in SMOKE.items():
            make(name, bundled if split == "tape" else lambda: {name: sample(name, split)})
        return len(SMOKE), []
    parts = {p["pack"]: p for p in catalog()["packs"]}
    for number in ORDER:
        todo, came = [g for g in parts[number]["games"] if g["id"] in PEOPLE and wanted(g["id"])], True
        try:
            if todo and not (limit and spent() > limit) and not all((ARRAYS / f"{g['id']}.npz").exists() for g in todo):
                print(f"Pack {number}: {parts[number]['bytes'] / 1e6:.0f} MB, fetching or checking", flush=True)
                stubborn(f"pack {number}", lambda: fetch(number, packs))
        except TROUBLE as e:                    # the other packs can still be used, and what was read before
            print(f"Pack {number} did not come: {e}", flush=True)
            came = False
        for g in todo:
            if not came and not (ARRAYS / f"{g['id']}.npz").exists():
                missing.append(g["id"])
                continue
            try:
                make(g["id"], lambda: {g["id"]: person(g["id"], g["tier"], packs)})
            except TROUBLE as e:                # and the other games
                print(f"{g['id']} is left out: {type(e).__name__} {e}", flush=True)
                missing.append(g["id"])
    for name, how in series().items():
        if wanted(name):
            try:
                make(name, lambda: stubborn(name, lambda: published(name, tapes, how)))
            except TROUBLE as e:
                print(f"{name} is left out: {type(e).__name__} {e}", flush=True)
                missing.append(name)
    return sum(done(out / f"{g}.npz") for g in PEOPLE), sorted(set(missing))


# ---- the loader ----------------------------------------------------------------------------------------------------

try:
    import torch
except ImportError:
    torch = None


def unpack(k):
    """The seven flags of the contract from the 12 bits."""
    k = k.int()
    return torch.stack((k & 1, k >> 1 & 1, k >> 2 & 1, k >> 3 & 1, (k >> 4 & 3) - 1, (k >> 6 & 3) - 1, (k >> 8 & 15) - 4), -1).float()


@dataclass
class Batch:
    puck: "torch.Tensor"
    body: "torch.Tensor"
    flag: "torch.Tensor"
    hand: "torch.Tensor"
    roles: "torch.Tensor"
    body3: "torch.Tensor"
    flag3: "torch.Tensor"
    time: "torch.Tensor"
    remaining: "torch.Tensor"
    controls: "torch.Tensor"
    before: "torch.Tensor"
    mask: "torch.Tensor"
    sure: "torch.Tensor"
    who: "torch.Tensor"
    weight: "torch.Tensor"
    game: "torch.Tensor"
    tick: "torch.Tensor"
    cut: "torch.Tensor"
    owner: "torch.Tensor"
    held: "torch.Tensor"
    later: "torch.Tensor"
    goal: "torch.Tensor"
    goal_in: "torch.Tensor"
    shot: "torch.Tensor"
    shot_in: "torch.Tensor"
    passer: "torch.Tensor"
    receiver: "torch.Tensor"
    pass_in: "torch.Tensor"
    marks: "torch.Tensor"

    @property
    def played(self):
        return self.controls

    def look(self):
        """n, T, 2, 4, 152"""
        from research.brain import see
        n, T = self.time.shape
        state = (self.puck, self.body, self.flag, self.hand, self.roles, self.body3, self.flag3, self.time, self.remaining)
        return see.look(*(a.flatten(0, 1) for a in state)).view(n, T, 2, 4, -1)


def choose(folder, word):
    """The names behind "train", "people", "bots", "check", "held" and "all". A file that cannot be read is left out.

    "check" are the check games of people and the held shifts of bots, "held" the shifts alone. Without any check game (their
    pack did not arrive) the last games of people take the place: a quarter, at most five. They are in no training batch either.
    """
    facts = {p.stem: made(p) for p in sorted(Path(folder).glob("*.npz"))}
    good = [n for n in facts if facts[n]]
    if len(good) < len(facts):
        print("SUMMARY lessons: broken or too old, so left out: " + " ".join(n for n in facts if n not in good), flush=True)
    held = [n for n in good if set(HELD) & set(facts[n].get("starts", ()))]             # by what is in it, not by its name
    games = [n for n in good if human(n)]
    check = [n for n in games if n in CHECK]
    if not check and len(games) > 1 and word not in ("bots", "held"):
        check = games[-min(5, max(1, len(games) // 4)):]
        print("SUMMARY lessons: no check game is there. Nobody learns from these, they check instead: " + " ".join(check), flush=True)
    train = [n for n in good if n not in check and n not in held]
    return dict(all=good, train=train, check=check + held, held=held, people=[n for n in train if human(n)], bots=[n for n in train if not human(n)])[word]


class Corpus:
    """All lessons in the memory of the device, about 340 bytes a tick. Whole games are kept apart."""

    def __init__(self, folder=FOLDER, device="cpu", games="train", seed=0, small=None, rare=None):
        """small: the part of the windows that are small line-ups cut out of people's games, see cuts. Without it one in three
        for "train" and none for everything else. rare: other numbers for RARE, like {"passing": 20}."""
        folder, self.device = Path(folder), torch.device(device)
        self.small, self.rare = (SMALL if games == "train" else 0) if small is None else small, RARE | (rare or {})
        names = choose(folder, games) if isinstance(games, str) else list(games)
        if not names:
            raise ValueError(f"No lessons in {folder}. Make them with python -m research.brain.corpus build")
        self.names, self.info, starts = names, [], []
        for n in names:
            with np.load(folder / f"{n}.npz", allow_pickle=False) as z:
                self.info.append(json.loads(str(z["info"])))
                starts.append(z["start"])
        if any(i["format"] != FORMAT for i in self.info):
            raise ValueError("Old lessons. Build them again: python -m research.brain.corpus build")
        first = np.cumsum([0, *(s[-1] for s in starts)])
        N, rows = int(first[-1]), {}
        for j, n in enumerate(names):
            with np.load(folder / f"{n}.npz", allow_pickle=False) as z:
                one = {k: z[k] for k in NEEDED}
            one["marks"] = marks(one)
            for k in ("puck", "body", "keys", "order", "aim", "owner", "marks"):
                a = torch.from_numpy(one[k])
                if k not in rows:
                    rows[k] = torch.empty((N, *a.shape[1:]), dtype=a.dtype, device=self.device)
                rows[k][first[j]:first[j + 1]] = a.to(self.device)
            for k in ("hand", "roles", "who", "goal"):
                rows.setdefault(k, []).append(one[k])
            for k in ("shots", "passes"):               # their ticks count from the start of all lessons
                rows.setdefault(k, []).append(one[k] + first[j] * np.array([1, 0, k == "passes", 0])[:one[k].shape[1]])
        self.puck, self.body, self.keys, self.order, self.aim = (rows[k] for k in ("puck", "body", "keys", "order", "aim"))
        put = lambda a, kind=None: torch.as_tensor(np.asarray(a), dtype=kind, device=self.device)
        self.hand, self.roles, self.who, self.goal = (put(np.concatenate(rows[k]), torch.long) for k in ("hand", "roles", "who", "goal"))
        self.shots, self.passes = (put(np.concatenate(rows[k]), torch.long).T.contiguous() for k in ("shots", "passes"))
        self.first, self.ticks = put(first), N
        self.people = put(np.concatenate([np.full(len(s) - 1, i["source"] != "bots") for s, i in zip(starts, self.info)]))
        edges = np.concatenate([s[:-1] + f for s, f in zip(starts, first)] + [[N]])
        self.start, self.stop = put(edges[:-1]), put(edges[1:])
        self.stretch = torch.repeat_interleave(torch.arange(len(edges) - 1, device=self.device), self.stop - self.start)
        here = torch.arange(N, device=self.device, dtype=torch.int32)
        self.last = torch.where(rows["owner"] >= 0, here, -1).cummax(0).values      # the last tick at which somebody had the puck
        self.owner, self.marks = rows["owner"], rows["marks"]
        self.steps = {k: put(v) for k, v in (("puck", PUCK), ("body", BODY))}
        self.signs = {}
        for k, n in (("puck", 6), ("body", 13), ("flag", 7), ("controls", 8)):
            s = np.ones((2, n), "f4")
            s[1, list(MIRROR[k])] = -1
            self.signs[k] = put(s)
        self.seats = put(SKATERS)
        self.random, self.knife = (torch.Generator(self.device).manual_seed(k) for k in (seed, seed + 1))
        self.bits = 2 ** torch.arange(8, device=self.device)
        self.heat, self.play = self.interest()
        t = torch.arange(N, device=self.device)         # the last tick of each stretch at which a skater has a part in the play
        self.final = torch.stack([torch.full_like(self.start, -1).scatter_reduce_(0, self.stretch, torch.where(self.play & bit > 0, t, -1), "amax")
                                  for bit in self.bits.tolist()], 1)
        self.tables, self.crews = {}, {}

    def holder(self, tick, begin):
        """Who controlled the puck last, at these ticks of stretches that begin at `begin`. -1: nobody yet."""
        last = self.last[tick].long()
        return torch.where(last >= begin, self.owner[last.clamp(min=0)].long(), -1)

    def moments(self, a, z):
        """What goes on at the ticks a to z, as yes or no: the names of RARE. And the facts behind it, for the table."""
        t = torch.arange(a, z, device=self.device)
        s = self.stretch[a:z]
        begin, end = self.start[s], self.stop[s]
        p, b = self.puck[a:z].float() * self.steps["puck"], self.body[a:z][:, self.seats].float() * self.steps["body"]
        there = self.roles[s][:, self.seats] > 0
        gap = torch.where(there, (b[..., 7:10] - p[:, None, :3]).norm(dim=-1), 99.)
        red, blue = gap[:, :4].amin(1), gap[:, 4:].amin(1)
        before, after = (self.holder(k, begin) for k in (torch.maximum(t - 20, begin), torch.minimum(t + 20, end - 1)))
        def due(events, seconds):
            """An event of this stretch comes within so many seconds."""
            if not events.shape[1]:
                return torch.zeros_like(t, dtype=torch.bool)
            k = torch.searchsorted(events[0], t)
            when = events[0][k.clamp(max=events.shape[1] - 1)]
            return (k < events.shape[1]) & (when < end) & (when - t <= 30 * seconds)
        # a rush: the team that had the puck in the last second carries it up the ice and has more men there than the others
        held = self.holder(t, begin)
        side = torch.where(held < 5, 1., -1.)
        deep, up = p[:, 2] * side, b[..., 1] * side[:, None]
        ours = (torch.arange(8, device=self.device) < 4)[None] == (held < 5)[:, None]
        attackers = (ours & there & (up > deep[:, None] - 6)).sum(1)
        defenders = (~ours & there & (up > deep[:, None] - 1)).sum(1)
        fresh = (held >= 0) & (t - self.last[a:z] <= 30)
        going = fresh & (deep > -14) & (deep < 34) & (p[:, 5] * side > 2)
        # in the play, by the rule of starts.py: near the puck in half a second, up with it, or between it and his own net
        way = b[..., :2] - p[:, None, [0, 2]]
        far, soon = way.norm(dim=-1), (way + (b[..., 2:4] - p[:, None, [3, 5]]) / 2).norm(dim=-1) < 14
        with_it, against = soon | (up > deep[:, None].clamp(min=0)), (up > deep[:, None] - 1) | (soon & (far < 8))
        play = there & torch.where(fresh[:, None], torch.where(ours, with_it, against), soon)
        return dict(near=torch.minimum(red, blue) < 1.5, fight=torch.maximum(red, blue) < 2.5, shot=due(self.shots, 1),
                    net=torch.hypot(p[:, 0], 40.26 - p[:, 2].abs()) < 14, passing=((self.marks[a:z] == 1) | (self.marks[a:z] == 2)).any(1),
                    lost=(before >= 0) & (after >= 0) & (before // 5 != after // 5), rush=going & (attackers > defenders),
                    goal=(self.goal[s] != 0) & (end - t <= 120)), SimpleNamespace(held=held, fresh=fresh, deep=deep, ours=ours, play=play)

    def interest(self):
        """How often a tick should be shown: 1 far from everything, more when something goes on (RARE). And who is in the play, 8 bits."""
        heat, play = torch.empty(self.ticks, device=self.device), torch.empty(self.ticks, dtype=torch.uint8, device=self.device)
        for a in range(0, self.ticks, 200_000):
            z = min(a + 200_000, self.ticks)
            on, facts = self.moments(a, z)
            heat[a:z] = 1 + sum(self.rare[k] * v.float() for k, v in on.items())
            play[a:z] = (facts.play * self.bits).sum(1)
        return heat, play

    def sums(self, T):
        """The running sum of the weights of all ticks that lie in a stretch with room for T ticks."""
        if T not in self.tables:
            room = (self.stop - self.start)[self.stretch] >= T + LAG
            if not room.any():
                raise ValueError(f"No stretch has {T} ticks")
            self.tables[T] = torch.cumsum((self.heat * room).double(), 0), int(room.sum())
        return self.tables[T]

    def draw(self, n, T):
        """The first tick of n windows. An important tick lands anywhere in its window."""
        total, fair = self.sums(T)
        pick = torch.rand(n, generator=self.random, device=self.device, dtype=torch.double) * total[-1]
        tick = torch.searchsorted(total, pick, right=True).clamp(max=self.ticks - 1)
        s = self.stretch[tick]
        at = tick - torch.randint(T, (n,), generator=self.random, device=self.device)
        at = torch.minimum(torch.maximum(at, self.start[s] + LAG), self.stop[s] - T)
        heat = (total[at + T - 1] - total[at - 1]) / T
        return at, s, (total[-1] / fair / heat).float()

    def cuts(self, T):
        """For every tick at which a window can begin: who has a part in the play until a second after its end, 8 bits. And the running
        sum of the weights with which cut windows are drawn: the nine small line-ups come equally often, one in ten has no rival.
        Only where all of them are in the play from the first tick on. Otherwise a man far away would be there because he comes later."""
        if T not in self.crews:
            t, last = torch.arange(self.ticks, device=self.device), self.stop[self.stretch] - 1
            stay, seen = self.play, 1
            while seen < T + 30:                        # 1, 2, 4 ... ticks at once
                step = min(seen, T + 30 - seen)
                stay, seen = stay | stay[torch.minimum(t + step, last)], seen + step
            stay = torch.where(self.people[self.stretch], stay, 255)
            can = (t >= self.start[self.stretch] + LAG) & (t + T <= last + 1) & (stay > 0) & (stay < 255) & (stay == self.play)
            sides = [((k & 15).bit_count(), (k >> 4).bit_count()) for k in range(256)]
            men = torch.tensor([5 * max(c) + min(c) if min(c) else 0 for c in sides], device=self.device)[stay.long()]
            total = torch.cumsum(self.heat.double(), 0)
            heat = (total[(t + T - 1).clamp(max=self.ticks - 1)] - total[(t - 1).clamp(min=0)]) * can
            heat /= torch.zeros(25, dtype=torch.double, device=self.device).index_add_(0, men, heat)[men].clamp(min=1e-9)
            self.crews[T] = stay, torch.cumsum(heat, 0), int(can.sum())
        return self.crews[T]

    def idle(self, at, T):
        """n, 10: who can be left out. Skaters in people's games who have no part in the play (see moments) from the first tick of
        the window until a second after its last. Nobody goes if nobody would be left. Goalies stay."""
        stay = self.cuts(T)[0][at]
        out = torch.zeros(len(at), 10, dtype=torch.bool, device=self.device)
        out[:, self.seats] = (stay[:, None].long() & self.bits == 0) & (stay > 0)[:, None]
        return out

    def batch(self, n, length, mirror=.5, small=None):
        """n windows of so many ticks. In the part `mirror` left and right change places. The part `small` are windows of people's games
        in which everybody who has no part in the play is taken off the ice. b.cut says which ones. Their weight counts among themselves."""
        at, s, weight = self.draw(n, length)
        flip = torch.rand(n, generator=self.random, device=self.device) < mirror
        pick, cut = torch.rand(2, n, generator=self.knife, device=self.device, dtype=torch.double)
        _, total, fair = self.cuts(length)
        cut = cut < (self.small if small is None else small) if fair else torch.zeros_like(flip)
        if fair:
            other = torch.searchsorted(total, pick * total[-1], right=True).clamp(max=self.ticks - 1)
            at, s = torch.where(cut, other, at), torch.where(cut, self.stretch[other], s)
            weight = torch.where(cut, total[-1] / fair / (total[other] - total[(other - 1).clamp(min=0)]), weight.double()).float()
        return self.window(at, s, weight, length, flip, self.idle(at, length) & cut[:, None])

    def window(self, at, s, weight, T, flip, gone=None):
        """The windows that start at the ticks `at` of the stretches `s`. flip: n, seen in a mirror. gone: n, 10, not on the ice."""
        n, f = len(at), flip.long()
        ticks = at[:, None] + torch.arange(-LAG, T, device=self.device)
        sign = {k: v[f] for k, v in self.signs.items()}
        gone = torch.zeros(n, 10, dtype=torch.bool, device=self.device) if gone is None else gone
        roles, who = self.roles[s].masked_fill(gone, 0), self.who[s].masked_fill(gone, 0)
        there = (roles > 0)[:, None, :, None]
        puck = self.puck[ticks[:, LAG:]].float() * self.steps["puck"] * sign["puck"][:, None]
        body = self.body[ticks].float() * self.steps["body"] * sign["body"][:, None, None] * there
        flag = unpack(self.keys[ticks]) * sign["flag"][:, None, None] * there
        orders = self.order[ticks[:, LAG - 1:]]
        order = unpack(orders)
        aim = self.aim[ticks[:, LAG - 1:]].float() * ANGLE
        skater = (roles[:, self.seats] % 3 > 0)
        controls = torch.cat((order[..., [4, 5, 0, 1, 2, 6]], aim), -1) * sign["controls"][:, None, None] * skater[:, None, :, None]
        fit = (flag[:, LAG:, self.seats, 3] == 0) & (order[:, 1:, :, 3] == 0) & skater[:, None]
        clock = torch.rand(n, 1, generator=self.random, device=self.device) * max(SHIFT - T / 30, 0) + torch.arange(T, device=self.device) / 30
        wide = lambda a: a[:, None].expand(n, T, 10)
        game = torch.searchsorted(self.first, at, right=True) - 1
        now, begin, end = ticks[:, LAG:].contiguous(), self.start[s][:, None], self.stop[s][:, None]

        def upcoming(events, *columns):
            """The next event of the same stretch: its columns, and the seconds until it."""
            if not events.shape[1]:
                return *(torch.full_like(now, -1) for _ in columns), torch.full_like(clock, 99)
            k = torch.searchsorted(events[0], now)
            due = events[0][k.clamp(max=events.shape[1] - 1)]
            here = (k < events.shape[1]) & (due < end)
            return *(torch.where(here, events[c][k.clamp(max=events.shape[1] - 1)], -1) for c in columns), torch.where(here, (due - now) / 30, 99.)

        known = lambda slot: torch.where((slot >= 0) & gone.gather(1, slot.clamp(min=0)), -2, slot)      # not about somebody who is gone
        alone = ~(gone[:, self.seats] & (self.final[s] >= at[:, None])).any(1, keepdim=True)     # nobody who is gone comes back before the end
        soon = now + 60
        later = known(torch.where(soon < end, self.holder(torch.minimum(soon, end - 1), begin), -2))
        (shot, shot_in), (passer, receiver, pass_in) = upcoming(self.shots, 1), upcoming(self.passes, 1, 3)
        return Batch(puck, body[:, LAG:], flag[:, LAG:], wide(self.hand[s].masked_fill(gone, 0).float() * (1 - 2 * f[:, None])), wide(roles), body[:, :-LAG], flag[:, :-LAG],
                     clock, SHIFT - clock, controls[:, 1:].reshape(n, T, 2, 4, 8), controls[:, 0].reshape(n, 2, 4, 8),
                     fit.view(n, T, 2, 4), (fit & (orders[:, 1:] >> 12 & 1 > 0)).view(n, T, 2, 4), who[:, self.seats].view(n, 2, 4), weight, game, at - self.first[game], gone.any(1),
                     self.owner[now].long(), known(self.holder(now, begin)), later, (self.goal[s][:, None] * alone).expand(n, T), torch.where(alone, (end - now) / 30, 99.),
                     known(shot), shot_in, known(passer), known(receiver), pass_in,
                     self.marks[now].long().masked_fill(gone[:, None, self.seats], 0).view(n, T, 2, 4))


def table(folder=FOLDER, length=32):
    """What the lessons consist of, in markdown: hours of every line-up and how often it is drawn, then hours of every situation."""
    kinds = ["4v4", "4v3", "4v2", "4v1", "3v3", "3v2", "3v1", "2v2", "2v1", "1v1", "4v0", "3v0", "2v0", "1v0"]
    name = lambda sides: [kinds.index(f"{max(c)}v{min(c)}") for c in sides]
    crew = lambda roles: name((roles[:, list(SKATERS)] > 0).view(-1, 2, 4).sum(-1).tolist())
    book, hours, drawn = Corpus(folder), np.zeros((3, len(kinds))), np.zeros((2, len(kinds)))
    for part, side in ((book, 1 - book.people.long().numpy()), *((Corpus(folder, games=[n]), 2) for n in choose(folder, "held"))):
        np.add.at(hours, (side, crew(part.roles)), (part.stop - part.start).numpy() / 108000)
    for k, small in enumerate((None, 0)):
        for _ in range(20):
            np.add.at(drawn[k], crew(book.batch(1000, length, small=small).roles[:, 0]), .005)
    stay, total, _ = book.cuts(length)
    can = torch.bincount(stay[torch.diff(total, prepend=total[:1] * 0) > 0].long(), minlength=256) / 1800
    begin = np.bincount(name([((k & 15).bit_count(), (k >> 4).bit_count()) for k in range(1, 256)]), can[1:], len(kinds))
    puck, loose = np.zeros((2, 3, 5, 5)), np.zeros((2, 5, 5))
    for a in range(0, book.ticks, 200_000):
        f, bots = book.moments(a, z := min(a + 200_000, book.ticks))[1], ~book.people[book.stretch[a:z]]
        ours, theirs, zone, on = (f.play & f.ours).sum(1), (f.play & ~f.ours).sum(1), (f.deep > -14).long() + (f.deep > 14).long(), f.fresh
        np.add.at(puck, tuple(q[on].long().numpy() for q in (bots, zone, ours, theirs)), 1 / 108000)
        red, blue = f.play[:, :4].sum(1), f.play[:, 4:].sum(1)
        np.add.at(loose, tuple(q[~on].long().numpy() for q in (bots, torch.maximum(red, blue), torch.minimum(red, blue))), 1 / 108000)
    out = ["| Skaters | People, hours | Bots, hours | Held back for the exam | Can be cut out of people's games, minutes | Windows drawn, % | without the cut, % |",
           "|---|--:|--:|--:|--:|--:|--:|"]
    out += [f"| {k} | {hours[0, i]:.1f} | {hours[1, i]:.2f} | {hours[2, i]:.2f} | {begin[i]:.0f} | {drawn[0, i]:.1f} | {drawn[1, i]:.1f} |" for i, k in enumerate(kinds)]
    cells = lambda a, i: " | ".join(f"{a[0, i, j]:.2f} / {a[1, i, j]:.2f}" for j in range(5))
    for title, a, rows in (("Has the puck, in the play", puck.sum(1), range(1, 5)), ("Nobody has it, near it", loose, range(5))):
        out += ["", f"| {title} | against 0 | 1 | 2 | 3 | 4 |", "|---|--:|--:|--:|--:|--:|", *(f"| {i} | {cells(a, i)} |" for i in rows)]
    where, empty = puck.sum((2, 3)) / puck.sum((1, 2, 3))[:, None] * 100, 100 * loose.sum((1, 2)) / hours[:2].sum(1)
    out += ["", "The side with the puck is in its own zone, in the middle, in the other zone: "
            + ", ".join(f"{who} {a:.0f}, {b:.0f}, {c:.0f}%" for who, (a, b, c) in zip(("people", "bots"), where))
            + f". Nobody had it for a second in {empty[0]:.0f}% (people) and {empty[1]:.0f}% (bots) of the time."]
    return "\n".join(out)


def main():
    p = ArgumentParser(description="Make the lessons, or look at them")
    p.add_argument("do", nargs="?", default="build", choices=["build", "show", "table"])
    p.add_argument("--out", type=Path, help=f"the folder of the lessons. {FOLDER.as_posix()}, or {TRIAL.as_posix()} with --smoke")
    p.add_argument("--packs", type=Path, default=PACKS, help="the folder for the downloaded packs, or where they already lie")
    p.add_argument("--tapes", type=Path, default=TAPES, help="the folder for the downloaded shifts of bots")
    p.add_argument("--only", nargs="*", help="only these files, like G061 stock-4v1")
    p.add_argument("--limit-minutes", type=float, help="begin no further game after this time")
    p.add_argument("--smoke", action="store_true", help="tiny lessons from the clips in the checkout, for a test")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    a.out = a.out or (TRIAL if a.smoke else FOLDER)
    if a.do == "table":
        return print(table(a.out))
    missing, count = [], 0
    if a.do == "build":
        count, missing = build(a.out, a.packs, a.limit_minutes, a.only, a.smoke, a.tapes)
    clock, names = time.perf_counter(), choose(a.out, "all")
    if not names:
        raise SystemExit("SUMMARY lessons: there are none. " + (f"{len(missing)} files are missing. The same line again goes on" if missing else ""))
    lessons = Corpus(a.out, a.device, names[:3] if a.do == "build" else names)
    b = lessons.batch(16, 32)
    seen = b.look()
    if a.do == "show":
        for f in fields(b):
            print(f"  {f.name:10} {tuple(getattr(b, f.name).shape)}")
        print(f"  look()     {tuple(seen.shape)}")
    size, hours, check = sum((a.out / f"{n}.npz").stat().st_size for n in names), dict(people=0, bots=0, checks=0), choose(a.out, "check")
    for n in names:
        with np.load(a.out / f"{n}.npz", allow_pickle=False) as z:
            hours["checks" if n in check else "people" if human(n) else "bots"] += int(z["start"][-1]) / 108000
    print(f"SUMMARY lessons: {len(names)} files, {size / 1e6:.0f} MB in {a.out.as_posix()}. Hours of play: {hours['people']:.1f} of people, "
          f"{hours['bots']:.1f} of bots, {hours['checks']:.1f} only for checks")
    print(f"SUMMARY lessons: a batch of 16 windows of 32 ticks was drawn and seen, {time.perf_counter() - clock:.1f} s with reading")
    if missing:
        print(f"SUMMARY lessons: {len(missing)} files are still missing. The same line again goes on")
    if a.do == "build" and not a.smoke and not a.only and count < ENOUGH:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
