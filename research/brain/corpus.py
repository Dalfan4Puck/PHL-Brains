"""The school book: people's games in the shapes of README.md, and the loader that the training uses.

    python -m research.brain.corpus build                 # from nothing to finished lessons in local/lessons
    python -m research.brain.corpus build --smoke         # tiny lessons from the clips in this checkout, no download

It fetches the public packs, checks their SHA-256 and writes one file for each game. After a stop, type it again: finished
games stay. --out FOLDER, --packs FOLDER with packs that are already on the disk, --limit-minutes 40, --games G061 G062.

    from research.brain.corpus import Corpus
    lessons = Corpus("local/lessons", "cuda")             # games="train", "check" (G085 to G089), "all" or a list of names
    b = lessons.batch(256, 32)                            # n = 256 windows of T = 32 ticks, 30 ticks a second
    obs = b.look()                                        # n, T, 2, 4, 152: what the eight skaters see

THE SHAPES, float32 if nothing else is said. [2, 4] are red slots 0 to 3 and blue slots 5 to 8.

    puck  n, T, 6     body  n, T, 10, 13     flag  n, T, 10, 7     the state of the contract
    hand  n, T, 10    roles n, T, 10 int64                         the same number in the whole window
    body3, flag3      like body and flag, three ticks earlier      for see.look
    time, remaining   n, T            seconds of a made-up shift of 30 s, because people's shifts have no such clock
    controls          n, T, 2, 4, 8   what each skater orders AT tick t. It shows up in the state of tick t + 1
    before            n, 2, 4, 8      the order one tick before the window, for the memory of the network
    mask              n, T, 2, 4      bool: learn from this skater at this tick. Not from fallen or missing ones
    who               n, 2, 4 int64   who played: an index into WHO
    weight            n               the chance of this window under fair drawing, divided by its real chance
    game, tick        n int64         where the window starts: lessons.names[game], and the tick in that file

HOW EXACT. A state is stored in whole numbers of 16 bits. A place is at most 1 mm off, a speed 1.25 mm/s. The recordings
themselves are rounded to 1 mm. Half precision floats would have steps of 3 cm at 40 m.

THE CONTROLS of people. The keys, the slide, the stop and the roll are the ones the recording shows one tick later. On the
tapes of bots, where the orders are known, that rule finds them all. "sprint" is the sprint that really happened: a key
held with an empty tank does not show. The two stick angles are not recorded, see angles().
"""

import json
import os
import time
from argparse import ArgumentParser
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

FORMAT = 1
FOLDER, PACKS = Path("local/lessons"), Path("local/replays")
PEOPLE = tuple(f"G{i:03d}" for i in range(1, 113))      # G113 to G120 stay closed, pack 13 is for checks, 14 and 15 are never opened
CHECK = (*(f"G{i:03d}" for i in range(85, 90)), "E08")   # never in "train"
SMOKE = dict(E01="train", E02="train", E08="dev")       # clips of 3 and 8 s that lie in the checkout
ORDER = (9, 8, 7, 10, 11, 6, 4, 1, 2, 5, 3, 12)         # packs: the newest build of the game first, then those with top games
ENOUGH = 10                                             # games that make the lessons worth training on
WHO = ("nobody", "elite", "ranked")                     # only ever add at the end
SKATERS = (0, 1, 2, 3, 5, 6, 7, 8)
SHIFT = 30.0                                            # seconds of a shift in the game with bots
LAG = 3                                                 # a skater sees everybody else three ticks late
END = 3                                                 # ticks cut from the end of a stretch: their orders are not known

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


def angles(body, flag, hand):
    """Pitch and yaw that each player gave at each tick of one stretch. body: T, 10, 13. Gives T, 10, 2 in degrees.

    A stand-in until wrists.py exists: the aim that puts the stick where the blade is two ticks later. On the tapes of
    bots, where the aim is known, it is 1.7 degrees off in pitch and 0.8 in yaw in the middle case, 7.5 cm on the ice
    when the aim moves fast. One tick later or earlier is three times worse.
    """
    b = body[np.minimum(np.arange(len(body)) + 2, len(body) - 1)]
    front = b[..., 4:6] / np.maximum(np.linalg.norm(b[..., 4:6], axis=-1, keepdims=True), 1e-4)
    right = np.stack((front[..., 1], -front[..., 0]), -1) * hand[..., None]
    tip = b[..., [7, 9]] - b[..., :2]
    x, z = (tip * right).sum(-1) + .5, (tip * front).sum(-1) - .3        # seen from the top hand: REFERENCE.md
    pitch = np.degrees(np.arccos(np.clip(np.hypot(x, z) / 2.5, 0, 1)))
    pitch = np.where(b[..., 8] > 1.5, -pitch, pitch)
    return np.stack((pitch.clip(-25, 80), (np.degrees(np.arctan2(x, z)) * hand).clip(-92.5, 92.5)), -1)


def lesson(name, stretches, **info):
    """The arrays of one file. A stretch: dict(puck, body, flag, hand, roles, who, order, aim, tick), T ticks each."""
    rows = {k: np.concatenate([s[k] for s in stretches]) for k in ("puck", "body", "flag", "order", "aim", "tick")}
    seat = list(SKATERS)
    return dict(
        puck=whole(rows["puck"], PUCK), body=whole(rows["body"], BODY), keys=pack(rows["flag"]),
        order=pack(rows["order"][:, seat]), aim=whole(rows["aim"][:, seat], ANGLE), tick=rows["tick"].astype("i4"),
        start=np.cumsum([0, *(len(s["puck"]) for s in stretches)]),
        **{k: np.array([s[k] for s in stretches], "i1") for k in ("hand", "roles", "who")},
        info=np.array(json.dumps(dict(name=name, format=FORMAT, **info))))


def stretch(puck, body, flag, hand, tick, who):
    """One unbroken piece of a recording. The orders of its last ticks are not known, so they go."""
    up = body[:, :, 1] * np.where(np.arange(10) < 5, 1, -1)
    aim = angles(body, flag, np.broadcast_to(hand, body.shape[:2]).astype("f4"))
    return dict(puck=puck[:-END], body=body[:-END], flag=flag[:-END], order=flag[1:1 - END], aim=aim[:-END], tick=tick[:-END],
                hand=hand, who=[WHO.index(who)] * 10, roles=[*positions(up[:, :4]), 3, *positions(up[:, 5:9]), 3])


def person(name, tier, packs):
    """A full game of people."""
    from research.replays import load
    g = load(name, packs)
    pieces = [stretch(g.puck[s], g.body[s], g.flag[s], g.hand[k], g.offset[s], tier)
              for k, s in enumerate(g.stretches()) if s.stop - s.start >= 30 + END]
    return lesson(name, pieces, source="people", build=g.build, tier=tier)


def sample(name, split):
    """The short clips of one bundled game, for a test without a download."""
    from phl_brains.challenge.data import clips
    pieces = []
    for c in clips(split, "all", game=name):
        puck, rows = np.array([f[0] for f in c.packed]) / 1000, np.array([f[1:] for f in c.packed])
        pieces.append(stretch(puck, rows[..., :13] / 1000, rows[..., 16:23], np.array(c.hands), np.arange(len(puck)), "elite"))
    return lesson(name, pieces, source="clips", build="1572", tier="elite")


def save(path, arrays):
    """Write next to the target, then rename. A stop never leaves half a file under the right name."""
    part = path.with_name(f"{path.stem}.{os.getpid()}.part")
    with part.open("wb") as f:
        np.savez(f, **arrays)
    part.replace(path)


def done(path):
    """True if this file was finished by this version."""
    try:
        with np.load(path, allow_pickle=False) as z:
            return json.loads(str(z["info"]))["format"] == FORMAT
    except Exception:                                   # missing, broken or old: it is made again
        return False


def fetched(number, folder, tries=3):
    """A pack from the public release with the right SHA-256. Waits and asks again when the line breaks."""
    from phl_brains.challenge.archive import fetch
    for k in range(tries):
        try:
            return fetch(number, folder)
        except (OSError, ValueError) as e:
            print(f"  pack {number}, try {k + 1} of {tries}: {e}", flush=True)
            if k == tries - 1:
                raise
            time.sleep(5 * 3 ** k)


def build(out=FOLDER, packs=PACKS, limit=None, games=PEOPLE, smoke=False):
    """Every open game, one file each. Gives the number of finished games and what is still missing."""
    from phl_brains.challenge.archive import catalog
    from research.replays import ARRAYS
    out, clock = Path(out), time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    spent = lambda: (time.perf_counter() - clock) / 60
    if smoke:
        for name, split in SMOKE.items():
            save(out / f"{name}.npz", sample(name, split))
        return len(SMOKE), []
    parts, missing = {p["pack"]: p for p in catalog()["packs"]}, []
    for number in ORDER:
        todo = [g for g in parts[number]["games"] if g["id"] in games and g["id"] in PEOPLE and not done(out / f"{g['id']}.npz")]
        if not todo:
            continue
        if limit and spent() > limit:
            missing += [g["id"] for g in todo]
            continue
        try:
            if not all((ARRAYS / f"{g['id']}.npz").exists() for g in todo):
                print(f"Pack {number}: {parts[number]['bytes'] / 1e6:.0f} MB, fetching or checking", flush=True)
                fetched(number, packs)
            for g in todo:
                if limit and spent() > limit:
                    missing.append(g["id"])
                    continue
                a = person(g["id"], g["tier"], packs)
                save(out / f"{g['id']}.npz", a)
                print(f"{g['id']}  {len(a['puck']) / 1800:5.1f} min of play, after {spent():5.1f} min", flush=True)
        except (OSError, ValueError) as e:              # the other packs can still be used
            print(f"Pack {number} is left out: {e}", flush=True)
            missing += [g["id"] for g in todo if not done(out / f"{g['id']}.npz")]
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
    who: "torch.Tensor"
    weight: "torch.Tensor"
    game: "torch.Tensor"
    tick: "torch.Tensor"

    def look(self):
        """n, T, 2, 4, 152"""
        from research.brain import see
        n, T = self.time.shape
        state = (self.puck, self.body, self.flag, self.hand, self.roles, self.body3, self.flag3, self.time, self.remaining)
        return see.look(*(a.flatten(0, 1) for a in state)).view(n, T, 2, 4, -1)


class Corpus:
    """All lessons in the memory of the device, about 340 bytes a tick. Whole games are kept apart."""

    def __init__(self, folder=FOLDER, device="cpu", games="train", seed=0):
        folder, self.device = Path(folder), torch.device(device)
        names = sorted(p.stem for p in folder.glob("*.npz")) if isinstance(games, str) else list(games)
        if games in ("train", "check"):                     # "all" is for counting, not for training
            names = [n for n in names if (n in CHECK) == (games == "check")]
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
                for k in ("puck", "body", "keys", "order", "aim"):
                    a = torch.from_numpy(z[k])
                    if k not in rows:
                        rows[k] = torch.empty((N, *a.shape[1:]), dtype=a.dtype, device=self.device)
                    rows[k][first[j]:first[j + 1]] = a.to(self.device)
                for k in ("hand", "roles", "who"):
                    rows.setdefault(k, []).append(z[k])
        self.puck, self.body, self.keys, self.order, self.aim = (rows[k] for k in ("puck", "body", "keys", "order", "aim"))
        put = lambda a, kind=None: torch.as_tensor(np.asarray(a), dtype=kind, device=self.device)
        self.hand, self.roles, self.who = (put(np.concatenate(rows[k]), torch.long) for k in ("hand", "roles", "who"))
        self.first, self.ticks = put(first), N
        edges = np.concatenate([s[:-1] + f for s, f in zip(starts, first)] + [[N]])
        self.start, self.stop = put(edges[:-1]), put(edges[1:])
        self.stretch = torch.repeat_interleave(torch.arange(len(edges) - 1, device=self.device), self.stop - self.start)
        self.steps = {k: put(v) for k, v in (("puck", PUCK), ("body", BODY))}
        self.signs = {}
        for k, n in (("puck", 6), ("body", 13), ("flag", 7), ("controls", 8)):
            s = np.ones((2, n), "f4")
            s[1, list(MIRROR[k])] = -1
            self.signs[k] = put(s)
        self.seats = put(SKATERS)
        self.random = torch.Generator(self.device).manual_seed(seed)
        self.heat = self.interest()
        self.tables = {}

    def interest(self):
        """How often a tick should be shown: 1 far from everything, up to 5 near the puck's owner, near a net, in a fight."""
        out = torch.empty(self.ticks, device=self.device)
        for a in range(0, self.ticks, 200_000):
            p = self.puck[a:a + 200_000].float() * self.steps["puck"]
            b = self.body[a:a + 200_000][:, self.seats].float() * self.steps["body"]
            gap = (b[..., 7:10] - p[:, None, :3]).norm(dim=-1)
            ours, theirs = gap[:, :4].amin(1), gap[:, 4:].amin(1)
            near = torch.minimum(ours, theirs) < 1.5
            fight = (ours < 2.5) & (theirs < 2.5)
            net = torch.hypot(p[:, 0], 40.26 - p[:, 2].abs()) < 14
            out[a:a + 200_000] = 1 + near.float() + fight.float() + 2 * net.float()
        return out

    def table(self, T):
        """The running sum of the weights of all ticks that lie in a stretch with room for T ticks."""
        if T not in self.tables:
            room = (self.stop - self.start)[self.stretch] >= T + LAG
            if not room.any():
                raise ValueError(f"No stretch has {T} ticks")
            self.tables[T] = torch.cumsum((self.heat * room).double(), 0), int(room.sum())
        return self.tables[T]

    def draw(self, n, T):
        """The first tick of n windows. An important tick lands anywhere in its window."""
        total, fair = self.table(T)
        pick = torch.rand(n, generator=self.random, device=self.device, dtype=torch.double) * total[-1]
        tick = torch.searchsorted(total, pick, right=True).clamp(max=self.ticks - 1)
        s = self.stretch[tick]
        at = tick - torch.randint(T, (n,), generator=self.random, device=self.device)
        at = torch.minimum(torch.maximum(at, self.start[s] + LAG), self.stop[s] - T)
        heat = (total[at + T - 1] - total[at - 1]) / T
        return at, s, (total[-1] / fair / heat).float()

    def batch(self, n, length, mirror=.5):
        at, s, weight = self.draw(n, length)
        return self.window(at, s, weight, length, torch.rand(n, generator=self.random, device=self.device) < mirror)

    def window(self, at, s, weight, T, flip):
        """The windows that start at the ticks `at` of the stretches `s`. flip: n, bool, seen in a mirror."""
        n, f = len(at), flip.long()
        ticks = at[:, None] + torch.arange(-LAG, T, device=self.device)
        sign = {k: v[f] for k, v in self.signs.items()}
        roles = self.roles[s]
        there = (roles > 0)[:, None, :, None]
        puck = self.puck[ticks[:, LAG:]].float() * self.steps["puck"] * sign["puck"][:, None]
        body = self.body[ticks].float() * self.steps["body"] * sign["body"][:, None, None] * there
        flag = unpack(self.keys[ticks]) * sign["flag"][:, None, None] * there
        order = unpack(self.order[ticks[:, LAG - 1:]])
        aim = self.aim[ticks[:, LAG - 1:]].float() * ANGLE
        skater = (roles[:, self.seats] % 3 > 0)
        controls = torch.cat((order[..., [4, 5, 0, 1, 2, 6]], aim), -1) * sign["controls"][:, None, None] * skater[:, None, :, None]
        up = (flag[:, LAG:, self.seats, 3] == 0) & (order[:, 1:, :, 3] == 0)
        clock = torch.rand(n, 1, generator=self.random, device=self.device) * max(SHIFT - T / 30, 0) + torch.arange(T, device=self.device) / 30
        wide = lambda a: a[:, None].expand(n, T, 10)
        game = torch.searchsorted(self.first, at, right=True) - 1
        return Batch(puck, body[:, LAG:], flag[:, LAG:], wide(self.hand[s].float() * (1 - 2 * f[:, None])), wide(roles), body[:, :-LAG], flag[:, :-LAG],
                     clock, SHIFT - clock, controls[:, 1:].reshape(n, T, 2, 4, 8), controls[:, 0].reshape(n, 2, 4, 8),
                     (up & skater[:, None]).view(n, T, 2, 4), self.who[s][:, self.seats].view(n, 2, 4), weight, game, at - self.first[game])


def main():
    p = ArgumentParser(description="Make the lessons, or look at them")
    p.add_argument("do", choices=["build", "show"])
    p.add_argument("--out", type=Path, default=FOLDER, help="the folder of the lessons")
    p.add_argument("--packs", type=Path, default=PACKS, help="the folder for the downloaded packs, or where they already lie")
    p.add_argument("--games", nargs="*", default=PEOPLE, help="only these games")
    p.add_argument("--limit-minutes", type=float, help="begin no further game after this time")
    p.add_argument("--smoke", action="store_true", help="tiny lessons from the clips in the checkout, for a test")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    missing, count = [], 0
    if a.do == "build":
        count, missing = build(a.out, a.packs, a.limit_minutes, a.games, a.smoke)
    names = sorted(f.stem for f in a.out.glob("*.npz"))
    clock = time.perf_counter()
    lessons = Corpus(a.out, a.device, names[:3] if a.do == "build" else "all")
    b = lessons.batch(16, 32)
    seen = b.look()
    if a.do == "show":
        for f in fields(b):
            print(f"  {f.name:10} {tuple(getattr(b, f.name).shape)}")
        print(f"  look()     {tuple(seen.shape)}")
    size, ticks = sum(f.stat().st_size for f in a.out.glob("*.npz")), 0
    for n in names:
        with np.load(a.out / f"{n}.npz", allow_pickle=False) as z:
            ticks += int(z["start"][-1])
    print(f"SUMMARY lessons: {len(names)} files, {ticks / 108000:.1f} hours of play, {size / 1e6:.0f} MB in {a.out.as_posix()}")
    print(f"SUMMARY lessons: a batch of 16 windows of 32 ticks was drawn and seen, {time.perf_counter() - clock:.1f} s with reading")
    if missing:
        print(f"SUMMARY lessons: {len(missing)} games are still missing. The same line again goes on")
    if a.do == "build" and not a.smoke and count < min(ENOUGH, len(a.games)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
