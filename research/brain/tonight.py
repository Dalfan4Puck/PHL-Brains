"""Tonight: one line teaches the first brain and plays it in the real game.

    python -m research.brain.tonight                      # Windows, the game as in SANDBOX.md, a CUDA card. About three hours
    python -m research.brain.tonight --smoke              # everything in small, also without a card and without the game. Two minutes

Eight parts, one after another. Each leaves one small file in local/tonight, and a part whose file says "done" is skipped. A small run has a folder of its own.
So after a stop, type the same line again. A part that fails is reported, and the later ones still run if they can.
At the end there are SUMMARY.md and three files to send back: tonight-1-brain.npz, the brain alone, so that somebody can foretell
its shifts before anybody looks at them, tonight-1.zip with everything we need, less than 100 MB, and tonight-1-tapes.zip with the
raw tapes, about 200 MB. Only files that our own code has written go into them.

This first process needs nothing but Python. Every part runs in a process of its own, so a crash or a hang costs only that part.
"""

from argparse import ArgumentParser, SUPPRESS
from pathlib import Path
import getpass
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
PARTS = "check", "hook", "rink", "lessons", "learn", "exam", "answers", "pack"
# Hard limits in minutes. Learning gets its own minutes and these on top. Normally they take 1, 2, 1, 15 to 40, 2, 45, 25 and 3
LIMIT = dict(check=8, hook=8, rink=5, lessons=55, learn=20, exam=80, answers=45, pack=20)
SIZE = 95e6                                     # bytes of the first zip
FEW = 10                                        # so many games are enough to learn from. In the small run two


class Halt(Exception):
    """There is no sense in going on. The text says why, and what to do."""


def say(text):
    print(f"{time.strftime('%H:%M')} {text}", flush=True)


def part(path):
    return path.with_name(path.name + ".part")


def finish(path):
    """The unfinished file gets its name. Windows may hold a file for a moment, so try again."""
    for k in range(40):
        try:
            return os.replace(part(path), path)
        except PermissionError:
            if k == 39:
                raise
            time.sleep(0.25)


def write(path, data):
    """Whole or not at all."""
    part(path).write_text(data if isinstance(data, str) else json.dumps(data, indent=1) + "\n", encoding="utf-8")
    finish(path)


def read(path):
    try:
        out = json.loads(path.read_text(encoding="utf-8"))
        return out if isinstance(out, dict) else {}
    except (OSError, ValueError):
        return {}


def tail(log, n=1, start=""):
    """The last lines of a log that say something."""
    try:
        rows = log.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    return [r.rstrip() for r in rows if r.strip() and r.startswith(start)][-n:]


def stop(p):
    """End a step that we have started, and the game that it has started."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    p.kill()
    p.wait(timeout=60)


def run(a, name, argv, minutes):
    """One step in its own process. Its words go into logs/NAME.txt. Returns what went wrong, or nothing."""
    log = a.folder / "logs" / f"{name}.txt"
    log.parent.mkdir(exist_ok=True)
    if name != "8-pack":                        # there is always time to pack
        minutes = min(minutes, (a.until - time.monotonic()) / 60 - LIMIT["pack"])
        if minutes < 0.5:
            return "no time left"
    begin = told = time.monotonic()
    while log.exists():                         # Windows does not move a file that somebody still writes. Then this step runs from an earlier start
        try:
            os.replace(log, next(p for j in range(1, 1000) if not (p := log.with_name(f"{name}.old-{j}.txt")).exists()))
        except PermissionError:
            if time.monotonic() - begin > 60 * minutes:
                raise Halt(f"{name} still runs from an earlier start. End that Python process, then type the same line again") from None
            if time.monotonic() - told > (5 if told == begin else 300):
                told = time.monotonic()
                say(f"  {name} still runs from an earlier start. I wait until it ends, at most {minutes:.0f} minutes")
            time.sleep(1)
    begin = told = time.monotonic()
    with log.open("wb") as out:
        p = subprocess.Popen([sys.executable, "-m", *map(str, argv)], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                             env=dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1", **(dict(OMP_NUM_THREADS="1") if a.smoke else {})))
        getattr(a, "kids", []).append(p)        # apprentice.py stops what is left when it ends
        try:
            while p.poll() is None:
                time.sleep(0.2 if time.monotonic() - begin < 20 else 2)
                now = time.monotonic()
                if now - begin > 60 * minutes:
                    stop(p)
                    return f"stopped at its limit of {minutes:.0f} minutes"
                if now - told > 900:
                    told = now
                    say(f"  {name}, {(now - begin) / 60:.0f} min: " + " ".join(tail(log))[:160])
        except KeyboardInterrupt:
            try:                                # the step has heard it too and may want to save something
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                stop(p)
            raise
        except BaseException:
            stop(p)
            raise
    return f"exit code {p.returncode}: " + clean(" | ".join(tail(log, 3)), secrets())[-600:] if p.returncode else ""        # a path that was cut is not found any more


def me(a, part):
    """The call of one part of this file."""
    return ["research.brain.tonight", "--part", part, "--folder", a.shown, "--memory-gb", a.memory_gb,
            "--way", a.way, *(["--smoke"] if a.smoke else []), *(["--no-game"] if a.no_game else [])]


# ---- the parts, as the first process sees them ---------------------------------------------------------------

NEEDED = "Python 3.11 to 3.13 with NumPy 2.3.5 and PyTorch 2.11.0 for CUDA, the one of examples/drive/TRAIN.md. The Python of SANDBOX.md has PyTorch for the processor only"


def lonely(a):
    """True if the public recordings have to be fetched and github.com does not answer. Many tools run commands without a network."""
    if a.smoke or a.packs or len(list(a.lessons.glob("G[0-9]*.npz"))) >= FEW or list((ROOT / "local" / "replays").glob("phl-*.zip")):
        return False
    from urllib.request import Request, urlopen

    from phl_brains.challenge.archive import RELEASE, catalog

    where = RELEASE + catalog()["packs"][8]["file"]
    for _ in range(3):
        try:
            with urlopen(Request(where, headers={"Range": "bytes=0-0", "User-Agent": "PHL-Brains"}), timeout=20) as answer:
                return not answer.read(1)
        except Exception as e:
            say(f"  github.com does not answer: {type(e).__name__} {e}")
            time.sleep(3)
    return True


def check(a):
    """Is everything there? Then three steps of learning on the card."""
    (a.folder / "found-check.json").unlink(missing_ok=True)
    trouble = [run(a, "1-check", me(a, "check"), LIMIT["check"])]
    found = read(a.folder / "found-check.json")
    if "torch" not in found or sys.version_info < (3, 11):
        raise Halt(f"NOTHING WAS STARTED. This Python {platform.python_version()} cannot do it: {trouble[0][-200:] or 'too old'}. Needed: {NEEDED}")
    if "card" not in found and not (a.smoke or a.allow_cpu):
        raise Halt(f"NOTHING WAS STARTED. PyTorch {found['torch']} in this Python finds no CUDA card. Needed: {NEEDED}. "
                   "With --allow-cpu it goes on without a card and learns for ten minutes")
    if found.get("card_free_gb", 99) < 4 and not (a.smoke or a.allow_cpu):
        raise Halt(f"NOTHING WAS STARTED. Other programs hold the graphics card, only {found['card_free_gb']} GB of its memory are free, and learning needs 4 or more. "
                   "Close them and type the same line again")
    if lonely(a):
        raise Halt("NOTHING WAS STARTED. github.com cannot be reached from this window, and the lessons need 1.3 GB of public recordings from there. "
                   "Allow this command to use the network, or name a folder that has the packs with --packs")
    for _ in range(2):                          # a card that is busy for a moment gets a second chance
        trouble.append(run(a, "1-smoke", ["research.brain.learn", "--smoke", "--out", f"{a.shown}/smoke", "--memory-gb", a.memory_gb, *on_the_card(found)], LIMIT["check"]))
        if not trouble[-1]:
            break
    if trouble[-1] and "card" in found and not a.smoke:
        raise Halt(f"NOTHING WAS STARTED. Three steps of learning do not work on {found['card']}, tried twice. The end of {a.shown}/logs/1-smoke.txt: "
                   + clean(" | ".join(tail(a.folder / "logs" / "1-smoke.txt", 8)), secrets())[-900:])
    return dict(state="failed" if trouble[-1] or trouble[0] else "done", trouble=trouble[:1] + trouble[-1:], **found)


def on_the_card(found):
    """Where there is a card, all learning is done there or not at all: a brain that has learned on the processor would look like a result."""
    return ["--device", "cuda"] if "card" in found else []


def hook(a):
    """A brain that knows nothing plays two shifts of two seconds, so that a loose wire shows before three hours are gone."""
    trouble = []
    if not a.no_game and "game" not in a.found:
        say("  the isolated copy of the game is not there. I make it with python -m phl_brains match setup, as in SANDBOX.md")
        trouble.append(run(a, "2-setup", ["phl_brains", "match", "setup"], 15))
    trouble.append(run(a, "2-hook", me(a, "hook"), LIMIT["hook"]))
    if any(trouble):
        say("  THE BRAIN COULD NOT PLAY IN THE GAME. The learning still runs, the exam will try again")
    return dict(state="failed" if any(trouble) else "done", trouble=trouble, **read(a.folder / "found-hook.json"))


def rink(a):
    """How many decisions a second the card can do. The night of self-play is planned with it."""
    trouble = [run(a, "3-rink", me(a, "rink"), LIMIT["rink"])]
    return dict(state="failed" if any(trouble) else "done", trouble=trouble, **read(a.folder / "found-rink.json"))


def games(a, k):
    """How many games of people there are to learn from. Check games and files that a stop has cut in half do not count."""
    found = a.folder / "found-lessons.json"
    found.unlink(missing_ok=True)
    trouble = run(a, f"{k}-count", me(a, "lessons"), 5)
    return dict(dict(games=0, bots=0), **read(found)), trouble


def lessons(a):
    """People's games in the shapes of the brain. What is there stays."""
    trouble = []
    argv = ["research.brain.corpus", "build", "--out", a.lessons_shown]
    argv += ["--smoke"] if a.smoke else ["--limit-minutes", 40, *(["--packs", a.packs] if a.packs else [])]
    for _ in range(2):
        trouble.append(run(a, "4-lessons", argv, LIMIT["lessons"]))
        count, wrong = games(a, 4)
        n = count["games"]
        if not trouble[-1] or n >= 100:
            break
    state = "failed" if n < (2 if a.smoke else FEW) else "done" if not trouble[-1] and (a.smoke or n >= 100) else "partly"
    return dict(state=state, **count, trouble=[wrong, *trouble], said=tail(a.folder / "logs" / "4-lessons.txt", 3, "SUMMARY"))


def learn(a):
    """It goes on from its last state, after a stop and after a crash."""
    count, wrong = games(a, 5)
    if count["games"] < (2 if a.smoke else FEW):
        return dict(state="failed", trouble=[wrong, f"only {count['games']} finished games of people, that is too few to learn from"])
    trouble = []
    argv = ["research.brain.learn", "--lessons", a.lessons_shown, "--out", f"{a.shown}/brain", "--minutes", a.minutes, "--memory-gb", a.memory_gb]
    argv += (["--windows", 2] if a.smoke else []) + on_the_card(a.found)
    for _ in range(3):
        trouble.append(run(a, "5-learn", argv, a.minutes + LIMIT["learn"]))
        said = tail(a.folder / "logs" / "5-learn.txt", 8, "SUMMARY")
        if trouble[-1].startswith("stopped at its limit") and newest(a):
            break                               # it hangs, but it has saved something
        early = [s for s in said if "ended early" in s]
        if not trouble[-1] and not early:
            break
        trouble[-1] = trouble[-1] or early[0]
    there = newest(a) is not None
    if not there and (a.folder / "brain" / "brain.npz").exists():
        trouble.append(f"the brain has only {learned(a.folder / 'brain' / 'brain.npz')} steps of learning, so it does not play")
    return dict(state="failed" if not there else "partly" if trouble[-1] else "done", trouble=trouble, said=said)


def exam(a):
    """56 shifts, or two with the brain that knows nothing when there is no other. After a crash it goes on with the next shift."""
    trouble, last = [], -1
    for _ in range(5):
        trouble.append(run(a, "6-exam", me(a, "exam"), LIMIT["exam"]))
        n = len(list((a.folder / "exam").glob("*-D*-*.json")))
        if not trouble[-1] or trouble[-1].startswith("stopped at its limit") or n <= last:
            break
        last = n
    found = read(a.folder / "found-exam.json")
    of = found.get("of", 1)                     # a part that was ended from outside has not counted its shifts itself
    played = min(of, sum(read(m).get("brain") == found.get("brain") for m in (a.folder / "exam").glob("*-D*-*.json")))
    return dict(found, state="done" if played == of else "partly" if played else "failed", trouble=trouble, played=played)


def answers(a):
    """What the house player would have done at every moment that our brain got into. These are lessons for the next brain.
    Shifts from D01 and D02 stay out of all lessons, so that they are clean for every exam."""
    argv = ["research.brain.house", f"{a.shown}/exam", "--minutes", LIMIT["answers"] - 8, "--out", f"{a.shown}/answers", *(["--all"] if a.smoke else [])]
    trouble = [run(a, "7-answers", argv, LIMIT["answers"])]
    n = len(list((a.folder / "answers").glob("*.npz")))
    return dict(state="done" if n and not trouble[0] else "partly" if n else "failed", trouble=trouble, sheets=n, said=tail(a.folder / "logs" / "7-answers.txt", 1, "SUMMARY"))


def pack(a):
    for old in ("SUMMARY.md", "found-pack.json"):
        (a.folder / old).unlink(missing_ok=True)
    trouble = [run(a, "8-pack", me(a, "pack"), LIMIT["pack"])]
    return dict(state="failed" if any(trouble) else "done", trouble=trouble, **read(a.folder / "found-pack.json"))


def learned(path):
    """How many steps of learning are in this brain. 0 if the file cannot be read. In plain Python, the file is made by net.save."""
    import zipfile

    try:
        with zipfile.ZipFile(path) as z:
            raw = z.read("settings.npy")
        return int(json.loads(raw[raw.index(b'{"'):])["notes"].get("step", 0))
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        return 0


def newest(a):
    """The brain that has learned something, if there is one. After fewer steps than this it knows nothing."""
    path = a.folder / "brain" / "brain.npz"
    return path if learned(path) >= (1 if a.smoke else 200) else None


def name_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path else "untrained"


# ---- the parts that this file does itself, each in its own process -------------------------------------------------

def find_check(a):
    import numpy as np
    import torch

    out = dict(python=platform.python_version(), system=platform.system(), numpy=np.__version__, torch=str(torch.__version__), processors=os.cpu_count(),
               free_gb=round(shutil.disk_usage(a.folder).free / 1e9, 1))
    if torch.cuda.is_available():
        card = torch.cuda.get_device_properties(0)
        out.update(card=card.name, card_gb=round(card.total_memory / 2 ** 30, 1), card_free_gb=round(torch.cuda.mem_get_info()[0] / 2 ** 30, 1))
    if os.name == "nt":
        from phl_brains.ctu import install, series
        try:
            install.installed(series.cached_version("B1692"))
            out["game"] = "B1692"
        except (ValueError, OSError) as e:
            out["no_game"] = str(e)
    from . import exam
    out["zero"] = len(json.loads((exam.HERE / "zero.json").read_text(encoding="utf-8")))
    write(a.folder / "found-check.json", out)
    print(json.dumps(out))
    if out["free_gb"] < 6:
        raise SystemExit("Less than 6 GB are free on this disk")


def find_hook(a):
    from . import exam

    begin, smoke = time.monotonic(), a.folder / "smoke" / "brain.npz"
    n = exam.play(a.folder / "hook", smoke if smoke.exists() else None, [("4v1", "D01", 0), ("4v1", "D01", 1)], seconds=2, game=not a.no_game)
    write(a.folder / "found-hook.json", dict(played=n, of=2, seconds=round(time.monotonic() - begin, 1), ms=[r["ms"] for r in exam.marks(a.folder / "hook")]))
    if n < 2:
        raise SystemExit("The untrained brain did not finish its two shifts")


def find_rink(a):
    """Seeing and deciding for many rinks at once, with the network of tonight. The physics of the rink come on top."""
    import torch

    from . import net, see
    from .learn import Toy

    device = "cuda" if torch.cuda.is_available() else "cpu"
    card = device == "cuda"
    if card:
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.memory_gb / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)))
    out, brain = dict(device=device, rows=[]), net.Brain(**net.SHAPES["middle" if card else "small"]).to(device).eval()
    for n in (1024, 4096, 16384) if card and not a.smoke else (64,):
        try:
            b = Toy(None, device).batch(n, 1)
            state = [getattr(b, k)[:, 0] for k in ("puck", "body", "flag", "hand", "roles", "body3", "flag3", "time", "remaining")]
            roles, memory, steps = state[4][:, [0, 1, 2, 3, 5, 6, 7, 8]].reshape(2 * n, 4), brain.start(2 * n, device), 0
            with torch.inference_mode(), torch.autocast(device, torch.bfloat16, enabled=card):
                begin = time.perf_counter()
                while time.perf_counter() - begin < (1 if a.smoke else 8):
                    memory = brain.act(see.look(*state).reshape(2 * n, 4, -1), roles, memory)[4]
                    steps += 1
                    if card:
                        torch.cuda.synchronize()
                took = time.perf_counter() - begin
            row = dict(rinks=n, rinks_a_second=round(n * steps / took), gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if card else 0)
        except RuntimeError as e:
            row = dict(rinks=n, trouble=str(e).splitlines()[0][:200])
        out["rows"].append(row)
        print(row, flush=True)
        write(a.folder / "found-rink.json", out)


def find_lessons(a):
    from .corpus import choose

    names = choose(a.lessons, "train")          # exactly what the learning will use
    people = sum(bool(re.fullmatch(r"[GE]\d+", n)) for n in names)
    write(a.folder / "found-lessons.json", dict(games=people, bots=len(names) - people))
    print(people, "games of people,", len(names) - people, "series of bots")


def find_exam(a):
    from . import exam

    brain, seconds = newest(a), 2 if a.smoke else 30
    shifts = [("4v1", "D01", 0), ("4v1", "D01", 1)]
    if a.smoke:
        shifts.append(("2v2", "D01", 0))
    elif brain:
        shifts = exam.plan()
    out = dict(brain=exam.sha(brain), of=len(shifts), played=0, asked=a.way)
    begun = [r.get("way", dict(name="odd")) for r in exam.marks(a.folder / "exam") if r.get("brain") == out["brain"]] if (a.folder / "exam").exists() else []
    out["way"] = begun[0] if begun else dict(name=a.way, **exam.WAYS[a.way])        # an exam keeps to one way, so a folder goes on as it has begun
    if out["way"].get("name") != a.way:
        say(f"SUMMARY This exam has begun in the way {out['way'].get('name')}, so it goes on like that and not {a.way}")
    write(a.folder / "found-exam.json", out)
    out["played"] = exam.play(a.folder / "exam", brain, shifts, seconds=seconds, minutes=LIMIT["exam"] - 15, game=not a.no_game, way=out["way"])
    write(a.folder / "found-exam.json", out)
    if out["played"] < len(shifts):
        raise SystemExit(f"{out['played']} of {len(shifts)} shifts")


def secrets():
    """Everything that names this machine or its owner, and what stands there instead. The longest first."""
    out = {}
    for path, word in ((ROOT, "REPO"), (Path.home(), "HOME"), (Path(tempfile.gettempdir()), "TEMP"), (Path(sys.prefix), "PYTHON"), (Path(sys.base_prefix), "PYTHON")):
        for text in {str(path), str(path.resolve()), path.as_posix(), path.resolve().as_posix()}:
            if len(text) > 3:
                out[text] = out[text.replace("\\", "\\\\")] = word
    try:
        user = getpass.getuser()
    except (OSError, ImportError, KeyError):
        user = None
    for name in [user, platform.node(), *(os.environ.get(k) for k in ("USERNAME", "USER", "COMPUTERNAME", "USERDOMAIN"))]:
        if name and len(name) > 2 and name.lower() not in ("root", "user", "admin", "game", "brain", "puck"):
            out[name] = "SOMEBODY"
    for text in list(out):                      # a program that writes JSON into a log spells letters outside plain English in another way
        for t in {text, text.lower(), text.upper()}:
            out[json.dumps(t)[1:-1]] = out[text]
    return sorted(out.items(), key=lambda x: -len(x[0]))


# Any other folder of a Windows machine, with one or two strokes between the names, also with blanks in them
WORD = r"""(?:[^\s\\/"'<>|:*?]|(?<=\w)'(?=\w))+"""
PLACE = re.compile(rf"(?<=\")[A-Za-z]:(?:\\+|/)[^\"\n]*|(?<=')[A-Za-z]:(?:\\+|/)[^'\n]*|(?<![A-Za-z0-9])[A-Za-z]:(?:\\+|/)(?:{WORD}(?: {WORD})*(?:\\+|/))*(?:{WORD})?")


def clean(text, names):
    """A name only where it stands alone, so that somebody called Sam does not change the word same."""
    for old, new in names:
        text = re.sub(rf"(?<![A-Za-z0-9]){re.escape(old)}(?![A-Za-z0-9])", new, text, flags=re.IGNORECASE)
    return PLACE.sub("PLACE", text)


def scrub(data, names):
    """clean() for every text in a result, before it is written: in a finished JSON file each stroke of a path stands twice."""
    if isinstance(data, dict):
        return {scrub(k, names): scrub(v, names) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [scrub(v, names) for v in data]
    return clean(data, names) if isinstance(data, str) else data


def small(path):
    """A tape at 30 Hz with everything, and from the 100 Hz physics the puck and what each player touched. A quarter of the size."""
    import io

    import numpy as np

    with np.load(path, allow_pickle=False) as t:
        keep = {k: t[k] for k in ("f", "b", "spin", "extra", "commands", "wrists") if k in t.files}
        if "ticks" in t.files:
            keep.update(puck100=t["ticks"][:, :19], touch100=t["ticks"][:, 19:619].reshape(-1, 10, 60)[:, :, 48:])
    out = io.BytesIO()
    np.savez(out, **keep)
    return out.getvalue()


# What CLAUDE-COACH expected before the brain had learned anything (issue 23): the middle, and the range for 8 of 10 tries
FORECAST = (("goals with 4 or 3 against 1", "1", "0 to 2"), ("shots there", "5", "2 to 12"), ("puck there, s a minute", "4", "2 to 8"),
            ("puck as the 1 against 3 or 4, s a minute", "1.5", "0 to 4"), ("puck in 5v5, s a minute", "3.5", "1 to 7"),
            ("key held and no progress, s a minute for each skater", "5", "2 to 10"), ("goals in all 56 shifts", "1-3", "0 to 3 - 1 to 7"))


FRESH = "D01", "D02"                            # no lesson begins there, see HELD in corpus.py


def came(rows):
    """The same seven numbers from the shifts that were played."""
    def pick(names, *men):
        return [r for r in rows if r["lineup"] in names and (not men or int(r["lineup"][2 * r["side"]]) in men)]

    def minutes(group):
        return max(sum(r["frames"] for r in group) / 1800, 1e-9)

    def goals(group):
        return f"{sum(r['mine']['gf'] for r in group)}-{sum(r['mine']['ga'] for r in group)}"

    def puck(group):
        return f"{sum(r['mine']['controlTicks'] for r in group) / 100 / minutes(group):.1f}" if group else "not played"

    many, one = pick(("4v1", "3v1"), 3, 4), pick(("4v1", "3v1"), 1)
    men = sum((4 if r["lineup"] == "5v5" else int(r["lineup"][2 * r["side"]])) * r["frames"] / 1800 for r in rows)
    return (str(sum(r["mine"]["gf"] for r in many)), str(sum(r["mine"]["shots"] for r in many)), puck(many), puck(one), puck(pick(("5v5",))),
            f"{sum(r['mine']['jam'] for r in rows) / max(men, 1e-9):.1f}",
            f"{goals(rows)}, from D01 and D02 {goals([r for r in rows if r['start'] in FRESH])}, from the others {goals([r for r in rows if r['start'] not in FRESH])}")


def about(path):
    """Which brain plays the exam: its size, what it has seen, and whose way to play it follows."""
    import numpy as np

    from .corpus import WHO

    with np.load(path, allow_pickle=False) as z:
        told, weights = json.loads(z["settings"].tobytes()), sum(z[k].size for k in z.files if k != "settings")
    shape, notes = told["config"], told.get("notes", {})
    try:
        from . import net
        size, room = next((k for k, s in net.SHAPES.items() if all(shape.get(q) == v for q, v in s.items())), "its own size"), net.LUCK
    except ImportError:
        size, room = "size not known", 64
    who, luck = shape["style"] % room, shape["style"] // room
    return (f"brain that plays: {size}, {weights:,} weights, learned from {notes.get('decisions', 0) / 1e6:.1f} million decisions in {notes.get('minutes', 0):.0f} min, "
            f"style {WHO[who] if who < len(WHO) else who} with {('unknown', 'bad', 'even', 'good')[luck]} luck, SHA-256 {name_of(path)[:16]}")


def summary(a, names):
    """At most 45 lines, each starts with SUMMARY. A block that breaks costs only its own lines."""
    from . import exam

    parts = {name: read(a.folder / f"{k}-{name}.json") for k, name in enumerate(PARTS, 1) if name != "pack"}
    rows = [r for r in exam.marks(a.folder / "exam") if r.get("brain") == parts["exam"].get("brain")] if (a.folder / "exam").exists() else []
    way, asked = rows[0].get("way", dict(name="odd")) if rows else dict(name="odd"), parts["exam"].get("asked", "odd")

    def state(name, r):
        more = (f" {r['games']} games and {r.get('bots', 0)} series of bots" if "games" in r else f" {r.get('played', 0)} of {r['of']} shifts" if "of" in r
                else f" {r['sheets']} shifts" if "sheets" in r else "")
        return f"{name} {r.get('state', 'not run')}{more} {r.get('minutes', 0):.0f} min"

    def head():
        c = parts["check"]
        try:
            commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip()[:10]
        except (OSError, subprocess.SubprocessError):
            commit = ""                         # git is not in the PATH
        yield f"tonight-1, commit {commit or 'unknown'}" + (". WITHOUT THE GAME, only a rehearsal of the wires" if a.no_game else "") + (". SMALL" if a.smoke else "")
        yield ", ".join(state(name, r) for name, r in parts.items())
        yield f"Python {c.get('python')}, NumPy {c.get('numpy')}, PyTorch {c.get('torch')}, {c.get('card', 'NO CARD')} {c.get('card_gb', 0)} GB with {c.get('card_free_gb', 0)} free, game {c.get('game', 'not found')}"

    def speed():
        if told := [f"{r['rinks']}: " + (f"{r['rinks_a_second']:,} ({r['gb']} GB)" if "gb" in r else r["trouble"][:60]) for r in parts["rink"].get("rows", [])]:
            yield "rinks side by side, and how many of them see and decide in a second: " + ", ".join(told)

    def learning():
        yield from (s.removeprefix("SUMMARY ") for s in parts["lessons"].get("said", [])[:1] + parts["learn"].get("said", [])[-5:])
        if newest(a):
            yield about(newest(a))

    def played():
        if not rows:
            return
        ms = sorted(r["ms"][0] for r in rows)
        yield (("exam: the brain" if newest(a) else "exam: A BRAIN THAT KNOWS NOTHING")
               + f" in every place of its side against the house player. One decision for a line takes {ms[len(ms) // 2]:.1f} ms")
        if way.get("name") != "odd" or asked != "odd":
            yield (f"way to play: {way.get('name')}, " + (f"it never sees its last order, dice {' '.join(f'{h:g}' for h in way.get('heat', (1, .5, .5, .5)))}" if way.get("hide")
                                                         else "half of the starts hide its last order, dice as learned")
                   + ("" if way.get("name") == asked else f". {asked} was asked for, but this exam had begun like that"))
        yield from exam.told(rows)

    def orders():
        """Does it play better when it cannot see its own last order? The halves have other starts, so the house player of the same shifts stands in brackets."""
        base = {(z["lineup"], z["start"], z["side"]): z for z in json.loads((exam.HERE / "zero.json").read_text(encoding="utf-8"))}

        def cells(group):
            a, b = ({k: sum(r[who][k] for r in group) for k in ("gf", "shots", "controlTicks", "jam")} for who in ("mine", "theirs"))
            minutes = max(sum(r["frames"] for r in group) / 1800, 1e-9)
            men = max(sum((4 if r["lineup"] == "5v5" else int(r["lineup"][2 * r["side"]])) * r["frames"] for r in group) / 1800, 1e-9)
            return (f"{a['gf']}-{b['gf']}", f"{a['shots']}-{b['shots']}", f"{a['controlTicks'] / 100 / minutes:.1f}-{b['controlTicks'] / 100 / minutes:.1f}",
                    f"{a['jam'] / men:.1f}")

        for hidden, word in (False, "sees its last order"), (True, "does not see it"):
            here = [r for r in rows if r.get("hide") == hidden]
            if here:
                old = cells([base[k] for r in here if (k := (r["lineup"], r["start"], r["side"])) in base])
                goals, shots, puck, stuck = (f"{now} ({then})" for now, then in zip(cells(here), old))
                yield (f"{word}, starts {' '.join(sorted({r['start'] for r in here}))}: {len(here)} shifts, goals {goals}, shots {shots}, puck {puck} s a minute, "
                       f"stuck {stuck} s a minute for each skater, his own last keys again {sum(r['same'] or 0 for r in here) / len(here):.0%}")

    def foretold():
        if rows:
            told = [f"{what}: {middle} ({wide}), came {now}" for (what, middle, wide), now in zip(FORECAST, came(rows))]
            yield from ("forecast" + (": " if way.get("name") == "odd" else " for the way odd: ") + " | ".join(told[k:k + 2]) for k in range(0, len(told), 2))

    def wrong():
        yield from [f"WENT WRONG in {name}: {' '.join(t.split())}" for name, r in parts.items() for t in r.get("trouble", [])[-1:] if t][:5]

    out = []
    for block in head, speed, learning, played, orders, foretold, wrong:
        try:
            out += block()
        except Exception as e:
            out.append(f"the block {block.__name__} of this summary failed: {type(e).__name__} {e}")
    return ["SUMMARY " + clean(line, names).encode("ascii", "replace").decode()[:300] for line in out]


def find_pack(a):
    """Whatever is broken, the rest gets into the package."""
    import zipfile

    names, target, tapes, left = secrets(), a.folder / "tonight-1.zip", a.folder / "tonight-1-tapes.zip", []
    told = summary(a, names)
    write(a.folder / "SUMMARY.md", "\n".join(told) + "\n")
    marks = [(m, a.folder / "exam" / read(m).get("folder", "?")) for m in sorted((a.folder / "exam").glob("*-D*-*.json"))]
    texts = [a.folder / f"{k}-{name}.json" for k, name in enumerate(PARTS, 1) if name != "pack"] + [a.folder / "brain" / "learn.json"]
    texts += [p for p in sorted((a.folder / "logs").glob("[1-7]-*.txt")) if "setup" not in p.name]      # that one talks about the game's folders
    plain = [m for m, _ in marks] + [where / "score.json" for _, where in marks]      # only numbers and names of shifts

    def put(z, path, data=None, **how):
        """One file, as it is or as data() makes it. What cannot be read is named and left out."""
        name = path.relative_to(a.folder).as_posix()
        try:
            if path.exists():
                z.write(path, name, **how) if data is None else z.writestr(name, data(), **how)
        except Exception as e:
            left.append(f"{name} {type(e).__name__}")

    def text(path):
        """Without the names. A JSON file is opened for that, then it can still be read afterwards."""
        raw = path.read_text(encoding="utf-8", errors="replace")
        return json.dumps(scrub(json.loads(raw), names), indent=1) if path.suffix == ".json" else clean(raw, names)

    with zipfile.ZipFile(part(target), "w", zipfile.ZIP_LZMA) as z:
        for path in [*texts, *plain]:
            put(z, path, lambda: text(path))
        put(z, a.folder / "brain" / "brain.npz")
        for m, where in marks:                  # the answers hold the states at 30 Hz. Without them a small tape goes in
            sheet = a.folder / "answers" / f"{where.name}.npz"
            if part(target).stat().st_size > SIZE - 4e6:
                left.append(f"{m.stem} too big")
            elif sheet.exists():
                put(z, sheet, compress_type=zipfile.ZIP_STORED)
            else:
                put(z, where / "tape.npz", lambda: small(where / "tape.npz"))
        z.writestr("SUMMARY.md", "\n".join(told) + "\n")
    with zipfile.ZipFile(part(tapes), "w", zipfile.ZIP_STORED) as z:
        for path in plain:
            put(z, path, lambda: text(path))
        for _, where in marks:
            put(z, where / "tape.npz")
    back, alone = [], a.folder / "tonight-1-brain.npz"
    if newest(a):
        shutil.copyfile(newest(a), part(alone))
    for path in (*([alone] if newest(a) else []), target, tapes):
        finish(path)
        back.append(dict(file=f"{a.shown}/{path.name}", bytes=path.stat().st_size, sha256=name_of(path)))
    told.append("SUMMARY send back " + ", ".join(f"{clean(f['file'], names)} ({f['bytes'] / 1e6:.1f} MB, SHA-256 {f['sha256'][:16]})" for f in back)
                + (f". Left out: {len(left)}, {', '.join(left[:3])}" if left else ""))
    write(a.folder / "SUMMARY.md", "\n".join(told) + "\n")
    write(a.folder / "found-pack.json", dict(files=back, left_out=left))


# ---- the first process ---------------------------------------------------------------------------------------------

def lock(folder):
    """Two of these in one folder would spoil each other's files. The system lets go of the lock when we end, however we end."""
    f = (folder / "lock").open("a", encoding="utf-8")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        raise SystemExit("This line already runs in this folder") from None
    return f


def main():
    for s in (sys.stdout, sys.stderr):          # an old Windows window does not know every character
        s.reconfigure(errors="replace")
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--folder", type=Path, help="Without it local/tonight, for a small run or a rehearsal local/tonight-small")
    p.add_argument("--minutes", type=float, help="of learning. Without it 60 with a card, 10 without")
    p.add_argument("--memory-gb", type=float, default=8, help="limit for the memory of the card")
    p.add_argument("--packs", type=Path, help="a folder that already has the downloaded replay packs (1.3 GB)")
    p.add_argument("--limit-minutes", type=float, default=270, help="for everything together")
    p.add_argument("--again", nargs="*", default=[], choices=PARTS, help="do these parts again. What they made before is kept under another name")
    p.add_argument("--smoke", action="store_true", help="everything in small, also on a processor")
    p.add_argument("--no-game", action="store_true", help="a rehearsal of the wires in place of the game")
    p.add_argument("--allow-cpu", action="store_true", help="go on without a card")
    p.add_argument("--way", choices=("odd", "calm"), default="odd", help="how the brain plays its exam. odd: half of the starts hide its last order. "
                   "calm: all of them, with milder dice for the feet. An exam that has begun keeps its way")
    p.add_argument("--part", choices=("check", "hook", "rink", "lessons", "exam", "pack"), help=SUPPRESS)
    a = p.parse_args()

    def show(path):
        return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()

    a.folder = (ROOT / (a.folder or ("local/tonight-small" if a.smoke or a.no_game else "local/tonight"))).resolve()
    a.shown = show(a.folder)
    a.folder.mkdir(parents=True, exist_ok=True)
    a.lessons = a.folder / "lessons" if a.smoke else ROOT / "local" / "lessons"
    a.lessons_shown = show(a.lessons)
    if a.part:
        return dict(check=find_check, hook=find_hook, rink=find_rink, lessons=find_lessons, exam=find_exam, pack=find_pack)[a.part](a)

    held = lock(a.folder)
    if os.name == "nt":                         # ask Windows to stay awake as long as this process lives. It changes no setting
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        except (AttributeError, OSError, ValueError, ctypes.ArgumentError):
            say("  Windows may fall asleep in between. The same line goes on afterwards")
    a.until, a.found, done, names = time.monotonic() + 60 * a.limit_minutes, {}, {}, secrets()
    work = dict(check=check, hook=hook, rink=rink, lessons=lessons, learn=learn, exam=exam, answers=answers, pack=pack)
    learned = read(a.folder / "5-learn.json").get("state") == "done" and "learn" not in a.again
    for k, name in enumerate(PARTS, 1):
        path = a.folder / f"{k}-{name}.json"
        out, begin = read(path), time.monotonic()
        there = out.get("state") == "done" or (name == "lessons" and learned)
        if name == "exam" and out.get("brain") != name_of(newest(a)):
            there = False                       # another brain has to play again
        if name == "answers" and done["exam"].get("fresh"):
            there = False
        if there and name not in a.again and name != "pack":
            out["fresh"] = False
            say(f"{k} {name} is done already")
        else:
            say(f"{k} {name} begins")
            made = a.folder / dict(learn="brain").get(name, name)
            if name in a.again and name in ("hook", "learn", "exam", "answers") and made.exists():
                os.replace(made, next(q for j in range(1, 1000) if not (q := a.folder / f"{made.name}.old-{j}").exists()))
            try:
                out = work[name](a)
            except KeyboardInterrupt:
                say("Stopped. The same line goes on from here")
                raise SystemExit(1) from None
            except Halt as e:
                print(clean(f"SUMMARY {e}", names), flush=True)
                raise SystemExit(1) from None
            except Exception:
                out = dict(state="failed", trouble=[traceback.format_exc()])
            out.update(fresh=True, minutes=round((time.monotonic() - begin) / 60, 1), trouble=[t for t in out.get("trouble", []) if t])
            out = scrub(out, names)
            try:
                write(path, out)
            except OSError as e:
                print(f"SUMMARY the disk is full or cannot be written ({shutil.disk_usage(a.folder).free / 1e9:.1f} GB free): {e.strerror}. "
                      "Make room and type the same line again, nothing is lost", flush=True)
                raise SystemExit(1) from None
            say(f"{k} {name}: {out['state']} after {out['minutes']:.0f} min" + "".join(f"\n      {clean(t, names)[:400]}" for t in out["trouble"]))
        done[name] = out
        if name == "check":
            a.found = out
            a.minutes = a.minutes or (0.4 if a.smoke else 60 if "card" in out else 10)
            a.no_game = a.no_game or a.smoke and "game" not in out
    plain = ["SUMMARY tonight-1. The table could not be written, so here is what each part said"]
    plain += [f"SUMMARY {name} {r.get('state')} {r.get('minutes', 0)} min {clean(' '.join(' '.join(r.get('trouble', [])).split()), names)[:200]}" for name, r in done.items()]
    for line in tail(a.folder / "SUMMARY.md", 45, "SUMMARY") or plain:
        print(line, flush=True)
    held.close()
    if a.smoke:                                 # a small run is a test, so every part has to work
        return 0 if all(r["state"] == "done" for r in done.values()) else 1
    return 1 if "failed" in (done["learn"]["state"], done["exam"]["state"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
