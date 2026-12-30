"""The apprentice: our brain plays, the house player says at every moment what he would do there, and the brain learns from it.

A copy that only reads somebody's games falls apart after some seconds: it gets into places where this somebody never was. The cure
is old. Let the copy play, and ask the original in the places that the copy got into. In our matches that costs nothing: the host
asks the house player for every seat at every decision anyway, also where our brain plays. So far his lines were thrown away.

    python -m research.brain.apprentice --out local/night --minutes 480 --memory-gb 8        Windows, the game, a card
    python -m research.brain.apprentice --out local/pond --pond --minutes 60                 without the game: the pond
    python -m research.brain.apprentice --smoke                                              two minutes, without the game

Two processes work side by side. One plays shifts of 30 s in all line-ups with the newest brain, on a processor. Two of three
shifts are against the house player, in the third our brain has both sides. The other learns without a pause, on the card if there
is one: half from the advice so far, half from the lessons of corpus.py. After a stop the same line goes on. In the folder:

    brain.npz          the newest brain, ready to play, with the way to play "house"        brains/ one copy for every 30 minutes
    advice/*.npz       the shifts so far in the shapes of house.py                          state.pt to go on from
    rounds.json        one row for each shift: goals, seconds with the puck, passes, how often our brain did what he said
    logs/              what the two processes printed
"""
from argparse import ArgumentParser, SUPPRESS
from pathlib import Path
from types import SimpleNamespace
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

from . import house

ROOT = Path(__file__).resolve().parents[2]
CYCLE = ("4v1", "2v2", "1v1", "3v1", "5v5", "3v2", "4v1", "2v1", "3v3", "1v1", "4v2", "3v1", "4v3")      # the most uneven ones twice
WHO = ("red", "blue", "both")                   # the places of our brain, in turn. The other side is the house player
TEACHER = {}                                    # line-up: whose advice counts there. Nobody else than the house player so far
STYLE = "house"
ADVICE = .5                                     # share of the lessons that are advice, as soon as there are a few shifts
FEW = 4                                         # shifts of advice before the learning uses them
KEEP = 30                                       # minutes between two brains that are kept


def say(text):
    print(f"{time.strftime('%H:%M:%S')} {text}", flush=True)


def write(path, data):
    """Whole or not at all. Windows may hold a file for a moment, so try again."""
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    if isinstance(data, dict) and any(isinstance(v, np.ndarray) for v in data.values()):
        with part.open("wb") as f:
            np.savez_compressed(f, **data)
    else:
        part.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    for k in range(40):
        try:
            return os.replace(part, path)
        except PermissionError:
            if k == 39:
                raise
            time.sleep(.25)


def style():
    from .corpus import WHO as names
    return names.index(STYLE)


# ---- playing ---------------------------------------------------------------------------------------------------------

def pond_leg(dest, play, seconds, red=None, blue=None):
    """research.teamplay.play.leg in the pond: the real house player, our brains, and a model of the sticks and the puck."""
    import torch
    from benchmarks.pond import ice, pond
    from phl_brains.ctu import openings
    from phl_brains.ctu.protocol import timing
    from research.teamplay import Shift
    from research.teamplay.play import totals

    ticks, moves = 30 * seconds, []
    team, hook = house.Ear(pond.teams(1)[0]), Shift(play, ticks, red, blue)
    plain = pond.compile_brain(pond.source("outlet"))

    class Pair:
        def apply(self, frame, command, wrists, t, record):
            u, w = hook.step(frame, command, wrists)
            moves.append(u.copy())
            return u, w

    s = pond.Shift(openings.Opening(**{k: getattr(play, k) for k in play.__dataclass_fields__}), (plain, plain), ticks, team)
    s.pair, params = Pair(), ice.load()
    puck = ice.Puck([s.frame.f[4:7]], [s.frame.f[7:10]], params=params, noise=ice.Noise([len(play.id) + int(1000 * abs(play.f[-1, 4]))]))
    slots, spring = sorted(s.men), np.array(params["SPRING"])
    here = np.ones((1, len(slots)), bool)
    pose, past = np.stack([[s.men[i].pose for i in slots]]), np.stack([[s.men[i].past for i in slots]])
    with torch.inference_mode(), pond.quick_cross():
        for t in range(ticks):
            plans = s.decide(spring)
            D = np.stack([[plans[i] for i in slots]])
            out = puck.step(D, pose, past, here, live=np.ones(1, bool), boxes=pond.keepers([s]))
            for j, i in enumerate(slots):
                s.men[i].settle(out["blades"][0, j], past[0, j].copy())
            full = np.zeros((1, timing(t), pond.SLOTS))
            full[:, :, slots] = out["impulse"]
            if not s.finish(puck, {**out, "impulse": full}, 0):
                break
    r = s.result()
    result = dict(start=play.id, mode=play.name, roles=r["roles"], frames=r["frames"], duration=ticks, goal=r["goal"], metrics=r["metrics"], events=r["events"])
    result["teams"] = [totals(result, k) for k in range(2)]
    path = Path(dest)
    path.mkdir(parents=True)
    np.savez_compressed(path / "tape.npz", commands=np.stack(moves), **{k: np.stack([getattr(v, k) for v in s.frames]) for k in ("f", "b", "spin", "extra")})
    np.savez_compressed(path / "house.npz", orders=np.array(team.orders), busy=np.array(team.busy))
    return result


def deck(a):
    """The starts of the shifts. Never those of the exam (D01 to D06) in the game."""
    if a.smoke or a.starts == "D":
        from phl_brains.ctu import openings
        return lambda name, k: openings.schedule([f"D{k % 6 + 1:02d}"], name if name == "5v5" else name + "-g")[0]
    from .starts import openings as people      # CLAUDE-PEOPLE's, from games that may be learned from
    cache = {}

    def pick(name, k):
        if name not in cache:
            cache[name] = people(name)
        return cache[name][k // len(CYCLE) % len(cache[name])]
    return pick


def plan(k):
    """Shift number k: its line-up and the places of our brain. 13 line-ups and 3 ways to place it: all pairs come."""
    return CYCLE[k % len(CYCLE)], WHO[k % len(WHO)]


def compare(s, ours):
    """How often our skaters did what he said, and how far off the stick was when he was at the puck."""
    m = s["mask"] & ours[None]
    keys = (np.abs(s["controls"][..., :5] - s["played"][..., :5]).max(-1) == 0)[m]
    blade = np.concatenate([s["body"][:, None, :4, 7:10], s["body"][:, None, 5:9, 7:10]], 1)
    near = m & (np.linalg.norm(blade - s["puck"][:, None, None, :3], axis=-1) < 1.5)
    off = np.abs(s["controls"][..., 6:8] - s["played"][..., 6:8]).max(-1)[near]
    return dict(moments=int(m.sum()), keys=round(float(keys.mean()), 4) if len(keys) else None, near=int(near.sum()),
                stick=round(float(np.median(off)), 2) if len(off) else None)


def player(a):
    """The process that plays. It takes the newest brain for every shift."""
    from .player import factory
    if a.pond:
        leg, ear = pond_leg, house.nullcontext()
    else:
        ear = house.listening()
    end, start, broken = time.time() + 60 * a.minutes, deck(a), 0
    advice, work = a.out / "advice", a.out / "play"
    advice.mkdir(exist_ok=True)
    with ear:
        if not a.pond:
            from research.teamplay.play import leg
        k = len(list(advice.glob("*.npz")))
        while time.time() < end and k < a.shifts and broken < 6:
            name, places = plan(k)
            shutil.rmtree(work, ignore_errors=True)
            begin = time.time()
            try:
                file = a.out / "brain.npz"
                code = json.loads((a.out / "brain.json").read_text(encoding="utf-8"))
                make = factory(file, style=style())
                line = [make() if places in (c, "both") else None for c in ("red", "blue")]
                opening = start(name, k)
                result = leg(work, opening, a.seconds, *line)
                with np.load(work / "tape.npz", allow_pickle=False) as z:
                    tape = dict(z)
                with np.load(work / "house.npz", allow_pickle=False) as z:
                    said = z["orders"], z["busy"]
                s = house.sheet(tape, opening, *said, 0, result["duration"])
            except Exception:
                broken += 1
                say(f"shift {k + 1} in {name} went wrong\n{traceback.format_exc()}")
                time.sleep(min(60, 2 ** broken))
                continue
            broken, ours = 0, ~s["his"] & (s["roles"][house.SEATS] > 0)
            row = dict(shift=k + 1, lineup=name, ours=places, start=opening.id, step=code["step"], frames=result["frames"], goal=result["goal"],
                       teams=[{q: t[q] for q in ("gf", "shots", "targets", "transfers", "controlTicks", "keptMoves")} for t in result["teams"]],
                       took=round(time.time() - begin, 1), **compare(s, ours))
            write(advice / f"shift-{k + 1:04d}.npz", dict(s, facts=np.array(json.dumps(row))))
            k += 1
            t = row["teams"]
            say(f"shift {k} {name} brain {places}, {result['frames'] / 30:.0f} s in {row['took']:.0f} s. Goals {t[0]['gf']}-{t[1]['gf']}, puck "
                f"{t[0]['controlTicks'] / 100:.0f}-{t[1]['controlTicks'] / 100:.0f} s, passes {t[0]['transfers']}-{t[1]['transfers']}. As he said: "
                f"keys {row['keys']}, stick {row['stick']} degrees off at the puck. Brain of step {code['step']}")
    shutil.rmtree(work, ignore_errors=True)
    return 0 if broken < 6 else 1


# ---- learning --------------------------------------------------------------------------------------------------------

class Advice:
    """The shifts so far as lessons, in the memory of the processor. New files are read as they come."""

    def __init__(self, folder, device, seed=0):
        self.folder, self.device, self.files, self.parts, self.rng = Path(folder), device, set(), [], np.random.default_rng(seed)

    def look(self):
        for f in sorted(self.folder.glob("*.npz")):
            if f.name in self.files:
                continue
            try:
                with np.load(f, allow_pickle=False) as z:
                    s = {k: z[k] for k in ("puck", "body", "flag", "hand", "roles", "time", "remaining", "body_past", "flag_past", "controls", "mask", "played")}
            except (OSError, ValueError, EOFError):
                continue                        # still being written
            s["body"], s["flag"] = np.concatenate([s.pop("body_past"), s["body"]]), np.concatenate([s.pop("flag_past"), s["flag"]])
            self.parts.append(s)
            self.files.add(f.name)
        return len(self.parts)

    def batch(self, n, length, mirror=.5):
        """n windows as unpack() of learn.py gives them. The last order is what was really played, not the advice."""
        import torch
        from . import learn, net, see
        long = np.array([max(len(s["puck"]) - length + 1, 0) for s in self.parts], float)
        late = np.linspace(.5, 1.5, len(long))                                      # the newer shifts a little more often
        picks = self.rng.choice(len(long), n, p=long * late / (long * late).sum())
        rows = {k: [] for k in ("puck", "body", "flag", "hand", "roles", "body3", "flag3", "time", "remaining", "controls", "mask", "played", "before")}
        for j in picks:
            s, t = self.parts[j], self.rng.integers(int(long[j]))
            w = slice(t, t + length)
            for k in ("puck", "time", "remaining", "controls", "mask", "played"):
                rows[k].append(s[k][w])
            rows["body"].append(s["body"][t + 3:t + 3 + length]), rows["flag"].append(s["flag"][t + 3:t + 3 + length])
            rows["body3"].append(s["body"][w]), rows["flag3"].append(s["flag"][w])
            rows["hand"].append(np.broadcast_to(s["hand"], (length, 10))), rows["roles"].append(np.broadcast_to(s["roles"], (length, 10)))
            rows["before"].append(s["played"][t - 1] if t else 0 * s["played"][0])
        b = {k: torch.from_numpy(np.stack(v)).to(self.device) for k, v in rows.items()}
        flat = lambda k: b[k].reshape(n * length, *b[k].shape[2:])
        obs = see.look(*map(flat, ("puck", "body", "flag", "hand", "roles", "body3", "flag3", "time", "remaining"))).view(n, length, 2, 4, -1)
        obs, c, played, before = learn.team(obs), learn.team(b["controls"]), learn.team(b["played"]), b["before"].reshape(-1, 4, 8)
        flip = torch.from_numpy(self.rng.random(2 * n) < mirror).to(self.device)[:, None, None]
        o, k = net.mirror(torch.ones_like(obs[0, 0, 0]), torch.ones_like(c[0, 0, 0]))
        obs, (c, played, before) = obs * torch.where(flip, o, 1.), (q * torch.where(flip, k, 1.) for q in (c, played, before))
        roles = b["roles"][:, 0][:, list(learn.SKATERS)].reshape(-1, 4)
        seen = torch.cat((net.encode(before)[None], net.encode(played)[:-1])) + 1
        seen[0] *= (before.abs().sum(-1, keepdim=True) > 0)
        return SimpleNamespace(obs=obs, roles=roles, controls=c, tokens=net.encode(c), mask=learn.team(b["mask"]) & (roles > 0),
                               who=torch.full((2 * n, 4), style(), device=self.device), last=seen, ahead=None, sure=None)


def school(a):
    """The process that learns. It never waits for the other one."""
    import torch
    from . import learn, net

    class School(learn.School):
        advice = Advice(a.out / "advice", None, a.seed)

        def lesson(self, n):
            if len(self.advice.parts) >= min(FEW, a.shifts) and self.advice.rng.random() < ADVICE:
                x = self.advice.batch(n, self.length)
            else:
                x = learn.unpack(self.book.batch(n, self.length))
            with self.amp():
                value, parts = learn.loss(self.brain, x)
            self.scaler.scale(value).backward()
            return parts, int(x.mask.sum())

        def keep(self):
            super().keep()
            self.slow.style = style()
            net.save(self.slow, self.out / "brain.part.npz", step=self.now["step"], decisions=self.now["read"])
            for k in range(40):
                try:
                    os.replace(self.out / "brain.part.npz", self.out / "brain.npz")
                    break
                except PermissionError:
                    time.sleep(.25)
            write(self.out / "brain.json", dict(step=self.now["step"], advice=len(self.advice.parts), minutes=round(self.now["spent"] / 60, 1)))

    begin, out = time.time(), a.out
    if not (out / "state.pt").exists() and a.brain and Path(a.brain).exists():
        say(f"I start from {Path(a.brain).as_posix()}")
        size = net.load(a.brain).config
    else:
        size = a.size
    s = School(a.lessons, out, 1e9, a.memory_gb, a.device, windows=a.windows, length=a.length, rate=a.rate, seed=a.seed, size=size, say=lambda t, flush=True: say(t))
    s.advice.device = s.device
    if not (out / "state.pt").exists() and a.brain and Path(a.brain).exists():
        for b in (s.brain, s.slow):
            b.load_state_dict(net.load(a.brain).state_dict())
    s.keep()
    kept, saved, told, mark = time.time(), time.time(), time.time(), (time.time(), s.now["read"])
    s.heard, s.lots, base = {}, 0, s.now["spent"]
    while time.time() - begin < 60 * a.minutes and (not a.smoke or s.now["step"] < 6 * (len(s.advice.parts) + 1)):
        s.step()
        s.now["spent"] = base + time.time() - begin
        if time.time() - saved > a.every:
            s.advice.look()
            s.keep()
            saved = time.time()
        if time.time() - told > 120 or a.smoke:
            t = {q: v / max(1, s.lots) for q, v in s.heard.items()}
            say(f"step {s.now['step']}, {len(s.advice.parts)} shifts of advice, " + " ".join(f"{q} {v:.3f}" for q, v in t.items())
                + f", {(s.now['read'] - mark[1]) / max(1e-3, time.time() - mark[0]):,.0f} decisions a second")
            s.heard, s.lots, told, mark = {}, 0, time.time(), (time.time(), s.now["read"])
        if time.time() - kept > 60 * KEEP:
            kept = time.time()
            (out / "brains").mkdir(exist_ok=True)
            shutil.copyfile(out / "brain.npz", out / "brains" / f"step-{s.now['step']:07d}.npz")
    s.advice.look()
    s.keep()
    return 0


# ---- both together -----------------------------------------------------------------------------------------------------

def table(folder):
    """The shifts so far in blocks: goals and more of our brain against the house player, one row for each block."""
    rows = []
    for f in sorted((folder / "advice").glob("shift-*.npz")):
        with np.load(f, allow_pickle=False) as z:
            rows.append(json.loads(str(z["facts"])))
    write(folder / "rounds.json", dict(format="phl.brain.apprentice.v1", shifts=rows))
    out, size = [], max(12, -(-len(rows) // 12))
    for i in range(0, len(rows), size):
        part = rows[i:i + size]
        duel = [r for r in part if r["ours"] != "both"]
        mine = [(r["teams"][r["ours"] == "blue"], r["teams"][r["ours"] == "red"]) for r in duel]
        total = lambda q: "-".join(str(sum(t[j][q] for t in mine)) for j in (0, 1))
        keys = [(r["keys"], r["moments"]) for r in part if r["moments"]]
        near = [r["stick"] for r in part if r["stick"] is not None]
        out.append(f"shifts {part[0]['shift']}-{part[-1]['shift']}: as he said {sum(k * n for k, n in keys) / max(1, sum(n for _, n in keys)):.1%}, stick "
                   f"{np.median(near) if near else float('nan'):.1f} degrees off at the puck. {len(duel)} against him: goals {total('gf')}, shots {total('shots')}, "
                   f"passes {total('transfers')}, puck {total('controlTicks')} ticks")
    return out


def together(a):
    """Starts both processes, starts one again that fell over, and ends them with the clock."""
    begin, end = time.time(), time.time() + 60 * a.minutes
    (a.out / "logs").mkdir(parents=True, exist_ok=True)
    more = ["--out", a.out, "--lessons", a.lessons, "--memory-gb", a.memory_gb, "--windows", a.windows, "--length", a.length, "--rate", a.rate, "--seed", a.seed,
            "--shifts", a.shifts, "--seconds", a.seconds, "--every", a.every, *(["--pond"] if a.pond else []), *(["--smoke"] if a.smoke else []),
            *(["--device", a.device] if a.device else []), *(["--size", a.size] if a.size else []), *(["--brain", a.brain] if a.brain else []),
            *(["--starts", a.starts] if a.starts else [])]
    running, falls = {}, dict(learn=0, play=0)

    def start(part):
        left = (end - time.time()) / 60
        log = (a.out / "logs" / f"{part}.txt").open("ab")
        running[part] = subprocess.Popen([sys.executable, "-m", "research.brain.apprentice", "--part", part, "--minutes", f"{left:.2f}", *map(str, more)], cwd=ROOT,
                                         stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1"))
        log.close()

    if not a.smoke or not (a.out / "brain.npz").exists():
        (a.out / "brain.json").unlink(missing_ok=True)
    start("learn")
    try:
        while time.time() < end + 60:
            time.sleep(1 if a.smoke else 5)
            if "play" not in running and (a.out / "brain.json").exists():
                start("play")                   # there is a brain to play with
            for part, p in list(running.items()):
                code = p.poll()
                if code is None or (code == 0 and time.time() < end - 60 and part == "learn" and not a.smoke):
                    continue
                if code and falls[part] < 5 and time.time() < end - 60:
                    falls[part] += 1
                    say(f"{part} fell over with code {code}, start number {falls[part] + 1}")
                    start(part)
            if all(p.poll() is not None for p in running.values()) and len(running) == 2:
                break
    finally:
        for p in running.values():
            if p.poll() is None:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                p.kill()
    lines = table(a.out)
    for t in lines:
        say("SUMMARY " + t)
    state = json.loads((a.out / "brain.json").read_text(encoding="utf-8")) if (a.out / "brain.json").exists() else {}
    say(f"SUMMARY apprentice: {len(list((a.out / 'advice').glob('*.npz')))} shifts, step {state.get('step')}, {(time.time() - begin) / 60:.0f} min, "
        f"restarts {falls['learn']} of the learning and {falls['play']} of the playing")
    return 0 if lines and state else 1


def main(argv=None):
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=Path("local/night"))
    p.add_argument("--minutes", type=float, default=480)
    p.add_argument("--brain", default="local/tonight/brain/brain.npz", help="the brain to begin with. Without it a new one")
    p.add_argument("--lessons", default="local/lessons", help="the folder of corpus.py, or the word toy")
    p.add_argument("--memory-gb", type=float, default=8, help="limit for the memory of the graphics card")
    p.add_argument("--pond", action="store_true", help="play in the pond, without the game")
    p.add_argument("--smoke", action="store_true", help="a few shifts of two seconds in the pond, a few steps of learning")
    p.add_argument("--shifts", type=int, default=100000, help="end after so many shifts")
    p.add_argument("--seconds", type=int, default=30, help="length of a shift")
    p.add_argument("--starts", default="", help="D: the public starts D01 to D06. Without it: moments of people's open games")
    p.add_argument("--size", default="", help="small, middle or big, for a new brain")
    p.add_argument("--windows", type=int, default=0)
    p.add_argument("--length", type=int, default=48)
    p.add_argument("--rate", type=float, default=3e-4)
    p.add_argument("--every", type=float, default=240, help="seconds between two brains for the player")
    p.add_argument("--device", default="")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--part", choices=("play", "learn"), help=SUPPRESS)
    a = p.parse_args(argv)
    a.device = a.device or None
    if a.smoke and not a.part:
        a.out = a.out if a.out != Path("local/night") else Path("local/apprentice-smoke")
        shutil.rmtree(a.out, ignore_errors=True)
    if a.smoke:
        a.pond, a.seconds, a.shifts, a.lessons, a.windows, a.length, a.every, a.brain, a.minutes, a.size = True, 2, 3, "toy", 2, 16, 5, "", min(a.minutes, 6), "small"
    a.out.mkdir(parents=True, exist_ok=True)
    if a.part:
        import torch
        torch.set_num_threads(1)
        return dict(play=player, learn=school)[a.part](a)
    return together(a)


if __name__ == "__main__":
    raise SystemExit(main())
