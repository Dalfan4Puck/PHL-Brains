"""The plug is pulled while the long runs of the night work. Nobody watches them, so the same line has to go on afterwards.

Two short tests run in every check. The plug is pulled in the middle of the learning, and the next start writes into a window that stands
still. And it is pulled while the package is being written. The long ones (eleven starts with a stop planned in each, stops in the first run, a window that is gone, and a second night that
begins with the brain of the first) take 25 minutes of two processors. They run only when they are asked for:

    PLUGS=1 python -m unittest tests.test_break_night            on Windows: set PLUGS=1

Run them in a process of their own. They need PyTorch and the house weights. On Windows they also end the first process alone. Its children
live on there and hold files open, and such a file cannot be moved or deleted.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
from threading import Thread
import time
import unittest
import zipfile

from phl_brains.ctu import assets

try:
    import torch
except ImportError:
    torch = None

ROOT, WINDOWS = Path(__file__).resolve().parents[1], os.name == "nt"
HOUSE = (assets.CACHE / assets.NAME).exists()
LONG = bool(os.environ.get("PLUGS"))


def damaged(folder):
    """The finished files that cannot be read. Half a file may only lie there under the name of a .part, or in the folder of a shift
    that has no mark beside it: no table reads such a shift, and it is played again in another folder."""
    import numpy as np
    bad = []
    for p in sorted(Path(folder).rglob("*")):
        if p.name in ("tape.npz", "house.npz", "score.json") and not any(json.loads(m.read_text(encoding="utf-8")).get("folder") == p.parent.name for m in p.parent.parent.glob("*-D*-*.json")):
            continue
        try:
            if p.suffix == ".npz":
                with p.open("rb") as f, np.load(f, allow_pickle=False) as z:
                    [z[k] for k in z.files]
            elif p.suffix == ".pt":
                torch.load(p, map_location="cpu", weights_only=True)
            elif p.suffix == ".json":
                json.loads(p.read_text(encoding="utf-8"))
        except (FileNotFoundError, PermissionError):
            pass
        except Exception as e:
            bad.append(f"{p.relative_to(folder)}: {type(e).__name__}")
    return bad


class Plugs(unittest.TestCase):
    """The tools. No tests of its own."""
    SMALL = ("--pond", "--device", "cpu", "--lessons", "toy", "--size", "small", "--windows", 2, "--length", 16, "--games", 2, "--shifts", 4, "--seconds", 2, "--every", 3, "--first", 0, "--warm", 0)

    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="night ü ")).resolve()
        self.folder, self.starts, self.story = self.home / "night", 0, []       # its package is called night-1
        self.addCleanup(shutil.rmtree, self.home, ignore_errors=True)

    def start(self, module, *more):
        self.starts += 1
        self.born, self.told = time.time(), self.home / f"start-{self.starts}.txt"
        with self.told.open("wb") as out:
            return subprocess.Popen([sys.executable, "-m", module, "--folder", str(self.folder), *map(str, more)], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out,
                                    stderr=subprocess.STDOUT, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, start_new_session=not WINDOWS)

    def pull(self, p, everybody):
        if not everybody:
            p.kill()
        elif WINDOWS:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            os.killpg(p.pid, signal.SIGKILL)
        p.wait(60)

    def night(self, plugs, module, *more, minutes=8, look=None):
        """plugs: the name of a log, how long after its first word, and whether everybody dies or only the first process."""
        for name, wait, everybody in plugs:
            p, log = self.start(module, *more), self.folder / "logs" / f"{name}.txt"
            while p.poll() is None and time.time() - self.born < 60 * minutes and not (log.exists() and log.stat().st_mtime > self.born and log.stat().st_size):
                time.sleep(.05)
            time.sleep(wait)
            alive = p.poll() is None
            if alive:
                self.pull(p, everybody or not WINDOWS)
            self.story.append(f"{name} {'all' if everybody else 'first'} {'killed' if alive else f'had ended with {p.returncode}'} after {time.time() - self.born:.0f} s")
            self.assertEqual(damaged(self.folder), [], self.story)
        p = self.start(module, *more)
        try:
            code = p.wait(60 * minutes)
        except subprocess.TimeoutExpired:
            self.pull(p, True)
            code = "no end"
        text = self.told.read_text(encoding="utf-8", errors="replace")
        self.story.append(f"the last start: {code} after {time.time() - self.born:.0f} s")
        print(f"\n{module}: " + "; ".join(self.story), flush=True)
        logs = "\n".join(f"--- {q.name}\n{q.read_text(encoding='utf-8', errors='replace')[-1500:]}" for q in sorted((self.folder / "logs").glob("*.txt"))) if code else ""
        self.assertEqual(code, 0, f"{self.story}\n{text[-3000:]}\n{logs[-12000:]}")
        self.assertIn("SUMMARY", text)
        self.assertNotIn("Traceback", text)
        self.assertEqual(damaged(self.folder), [], self.story)
        if look:
            look(text)
        for _ in range(60):                     # nobody is left who still holds a file
            shutil.rmtree(self.folder, ignore_errors=True)
            if not self.folder.exists():
                break
            time.sleep(1)
        # the yardstick of an earlier start ends itself when the clock has stood still for five minutes
        held = [str(q.relative_to(self.folder)) for q in self.folder.rglob("*") if q.is_file() and "bar" not in q.relative_to(self.folder).parts and q.name != "bar.txt"] if self.folder.exists() else []
        self.assertEqual(held, [], "somebody still holds these files")

    def loop(self, plugs, *more, **options):
        """The line of the night with small numbers and without the game. --smoke would begin from nothing at every start."""
        self.night(plugs, "research.brain.apprentice", *self.SMALL, "--tonight", "local/tonight", *more, **options)

    def deaf(self, way, minutes=5, key=True, before=()):
        """The loop writes into a pipe. After its first words nobody reads any more (full), or the other end is gone (closed).
        key: when everything is done somebody presses a key in the window, and it shows what has waited. before: a stop in an earlier start."""
        folder, (ear, mouth) = self.folder, os.pipe()
        for name, wait in before:
            p, log = self.start("research.brain.apprentice", *self.SMALL, "--tonight", "local/tonight", "--no-exam", "--limit-minutes", 30), folder / "logs" / f"{name}.txt"
            while p.poll() is None and time.time() - self.born < 60 * minutes and not (log.exists() and log.stat().st_size):
                time.sleep(.05)
            time.sleep(wait)
            self.assertIsNone(p.poll(), self.told.read_text(encoding="utf-8", errors="replace")[-2000:])
            self.pull(p, True)
            self.assertEqual(damaged(folder), [])
        begin, p = time.time(), subprocess.Popen([sys.executable, "-m", "research.brain.apprentice", "--folder", str(folder), *map(str, self.SMALL), "--tonight", "local/tonight",
                                                  "--no-exam", "--limit-minutes", "30"], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=mouth, stderr=subprocess.STDOUT,
                                                 env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, start_new_session=not WINDOWS)
        there = lambda: (folder / "SUMMARY.md").exists() and any(folder.glob("*.zip"))
        stuff, over, oldest = None, [], 0.
        try:
            self.assertTrue(os.read(ear, 1))
            if way == "full":
                def fill():
                    while not over:
                        os.write(mouth, b"." * 256)
                stuff = Thread(target=fill, daemon=True)
                stuff.start()
            else:
                os.close(mouth), os.close(ear)
            while time.time() - begin < 60 * minutes and p.poll() is None and not there():
                time.sleep(.5)
                if (folder / "clock.json").exists():
                    oldest = max(oldest, time.time() - (folder / "clock.json").stat().st_mtime)
            done, took = there(), time.time() - begin
            if stuff and key:
                over.append(True)
                Thread(target=lambda: [None for _ in iter(lambda: os.read(ear, 65536), b"")], daemon=True).start()
            try:
                code = p.wait(60 if key else 200)
            except subprocess.TimeoutExpired:
                code = "no end"
            played = len(list((folder / "shifts").glob("[0-9]*.json")))
            print(f"\n{way}: {played} shifts, summary and zip {'there' if done else 'MISSING'} after {took:.0f} s, the clock was {oldest:.0f} s old at the most, exit code {code}", flush=True)
            self.assertTrue(done, f"{way}: no summary after {took:.0f} s, {played} shifts, exit code {code}")
            self.assertLess(oldest, 120)
            if way == "full":
                self.assertEqual(code, 0)
        finally:
            if p.poll() is None:
                self.pull(p, True)


@unittest.skipIf(torch is None, "needs PyTorch")
@unittest.skipUnless(HOUSE, "needs the house weights")
class Night(Plugs):
    def test_a_plug_and_then_a_window_that_stands_still(self):
        """A click into a Windows console stops everything that wants to write into it. The night goes on without its words."""
        self.deaf("full", before=[("learn", .5)])

    def test_a_plug_in_the_middle_of_the_packing(self):
        """Half a package never has the name of a whole one, and the next start makes a whole one."""
        import numpy as np
        noise, target, hit = np.random.default_rng(1), self.folder / "night-1.zip", []
        half, line = target.with_name(target.name + ".part"), ("research.brain.apprentice", "--part", "pack", "--pond", "--lessons", "toy")
        (self.folder / "advice").mkdir(parents=True)
        for k in range(20):
            np.savez(self.folder / "advice" / f"{k:04d}.npz", x=noise.integers(0, 256, 3_000_000, dtype=np.uint8))
        for old, size in ((False, 1), (False, 20e6), (True, 1), (True, 5e6), (True, 40e6)):     # an older package is there, bytes of the new one so far
            if old:
                self.assertEqual(self.start(*line).wait(120), 0, self.told.read_text(encoding="utf-8", errors="replace")[-2000:])
                before = target.read_bytes()
            p = self.start(*line)
            while p.poll() is None:
                try:
                    if half.stat().st_size >= size:
                        break
                except OSError:
                    pass
                time.sleep(.001)
            hit.append(p.poll() is None)
            self.pull(p, True)
            self.assertEqual(target.exists() and target.read_bytes(), old and before, "half a package has the name of a whole one")
        self.assertEqual(hit, [True] * 5, "the plug came too late")
        self.assertTrue(half.exists())
        self.assertEqual(self.start(*line).wait(120), 0, self.told.read_text(encoding="utf-8", errors="replace")[-2000:])
        with zipfile.ZipFile(target) as z:
            self.assertIsNone(z.testzip())
            self.assertEqual(len([n for n in z.namelist() if n.startswith("advice/")]), 20)
        self.assertFalse(half.exists())


@unittest.skipIf(torch is None, "needs PyTorch")
@unittest.skipUnless(HOUSE, "needs the house weights")
class Long(Plugs):
    def test_the_first_run_goes_on(self):
        self.night([("5-learn", .5, False), ("6-exam", 1, True)], "research.brain.tonight", "--smoke")

    def test_the_window_is_gone(self):
        self.deaf("closed")

    def test_nobody_ever_presses_a_key(self):
        self.deaf("full", key=False)

    def test_many_stops(self):
        self.loop([("try-learn", 1, False), ("try-0", .5, True), ("learn", .1, True), ("learn", 5, False), ("play-1", 1, False), ("play-0", 1.5, True), ("play-1", 4, False), ("learn", 9, True),
                   ("exam-0", .5, False), ("exam-1", 3, True), ("8-pack", .1, False)], "--limit-minutes", 40, look=self.exams)

    def exams(self, text):
        """After stops in the middle of an exam there is one whole exam of the brain that goes home, and no other shift counts."""
        from research.brain import exam, tonight
        step, halls = tonight.learned(self.folder / "night-1-brain.npz"), {q.name: exam.marks(q) for q in self.folder.glob("exam-*")}
        print("exams: " + ", ".join(f"{name} {len(rows)} shifts of {len({r['brain'] for r in rows})} brain" for name, rows in halls.items()) + f". The brain that goes home has step {step}", flush=True)
        self.assertEqual({r["brain"] for r in halls[f"exam-{step}"]}, {exam.sha(self.folder / "night-1-brain.npz")})
        self.assertEqual(len(halls[f"exam-{step}"]), len(exam.plan()), text[-1500:])
        self.assertNotIn("EXAM HAS ONLY", text)
        self.assertNotIn("MIXED", text)


RUN2 = "d65f507e0ba4301054873657c3ffc647f92a415a"        # the code that played the first night


def shot(folder):
    """What is in a folder: name -> (number that tells one content from another, time of the last change). A lock has no content."""
    return {p.relative_to(folder).as_posix(): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns) for p in sorted(folder.rglob("*")) if p.is_file() and p.name != "lock"}


def slow(folder):
    """The weights that he plays with, from the state of his learning."""
    return torch.load(folder / "brain" / "state.pt", map_location="cpu", weights_only=True)["slow"]


def far(new, old):
    """How far they have moved, as a part of their size. An input that the old brain did not have does not count."""
    return float(sum((new[k][..., :old[k].shape[-1]] - old[k]).square().sum() for k in old) / sum(old[k].square().sum() for k in old)) ** .5


@unittest.skipIf(torch is None, "needs PyTorch")
@unittest.skipUnless(HOUSE, "needs the house weights")
class Second(Plugs):
    """The next night has a folder of its own and begins with the brain of the night before."""

    @classmethod
    def setUpClass(cls):
        """A small first night, played by the code of run 2."""
        cls.place = Path(tempfile.mkdtemp(prefix="run2-")).resolve()
        code = cls.place / "code"
        for line in (["git", "fetch", "-q", "--depth", "1", "origin", RUN2], ["git", "worktree", "add", "-q", "--detach", str(code), RUN2]):
            subprocess.run(line, cwd=ROOT, check=line[1] != "fetch")
        done = subprocess.run([sys.executable, "-m", "research.brain.apprentice", "--folder", str(cls.place / "night"), *map(str, cls.SMALL[:-2]), "--tonight", str(cls.place / "nothing")],
                              cwd=code, env={**os.environ, "PYTHONPATH": str(code), "CUDA_VISIBLE_DEVICES": ""}, capture_output=True, timeout=900)
        subprocess.run(["git", "worktree", "remove", "--force", str(code)], cwd=ROOT)
        if done.returncode:
            raise AssertionError(done.stdout[-3000:].decode(errors="replace") + done.stderr[-2000:].decode(errors="replace"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.place, ignore_errors=True)

    def first(self, home=None):
        return Path(shutil.copytree(self.place / "night", (home or self.home) / "night"))

    def learn(self, home, old, *more, card=False):
        """Only the process that learns, for some seconds."""
        folder = home / "night-2"
        for name in ("rounds", "shifts", "advice", "comments", "logs"):
            (folder / name).mkdir(parents=True, exist_ok=True)
        line = ["-m", "research.brain.apprentice", "--part", "learn", "--folder", str(folder), "--tonight", str(old), *map(str, self.SMALL), "--first", ".05", "--warm", ".05", "--minutes", ".12", *map(str, more)]
        p = subprocess.run([sys.executable, *(["-m", "tools.pretend_card"] if card else []), *line], cwd=ROOT, env={**os.environ, **({} if card else {"CUDA_VISIBLE_DEVICES": ""})}, capture_output=True, timeout=900)
        text = (p.stdout + p.stderr).decode(errors="replace")
        return p.returncode, text, folder

    def test_a_first_night_that_is_broken(self):
        weights = slow(self.place / "night")
        half = lambda q: q.write_bytes(q.read_bytes()[:q.stat().st_size // 2])
        ways = dict(whole=lambda f: None, no_state=lambda f: (f / "brain/state.pt").unlink(), half_a_state=lambda f: half(f / "brain/state.pt"), half_a_brain=lambda f: half(f / "brain/brain.npz"),
                    only_state=lambda f: (f / "brain/brain.npz").unlink(), half_a_lesson=lambda f: half(min((f / "advice").glob("*.npz"))), no_brain_folder=lambda f: shutil.rmtree(f / "brain"), no_folder=shutil.rmtree)
        for name, spoil in ways.items():
            with self.subTest(name):
                home = self.home / name
                old = self.first(home)
                spoil(old)
                was = shot(old) if old.exists() else {}
                code, text, folder = self.learn(home, old)
                moved = far(slow(folder), weights) if (folder / "brain" / "state.pt").exists() else -1
                told = [x[:230] for x in text.splitlines() if any(q in x for q in ("has learned", "cannot", "weights", "Error", "left out"))]
                print(f"first night {name}: exit {code}, distance to his weights {moved:.0%}, came.json {(folder / 'brain' / 'came.json').exists()} | " + " | ".join(told), flush=True)
                self.assertEqual(shot(old) if old.exists() else {}, was)
                self.assertEqual(code, 0, text[-1500:])
                if name not in ("no_brain_folder", "no_folder"):
                    self.assertLess(moved, .5)

    def test_an_old_brain_on_a_pretended_card(self):
        old, weights = self.first(), slow(self.place / "night")
        for k in (1, 2):
            code, text, folder = self.learn(self.home, old, "--minutes", 1, "--every", 10, card=True)
            print(f"pretended card, start {k}: exit {code}, distance to his weights {far(slow(folder), weights) if (folder / 'brain' / 'state.pt').exists() else -1:.0%} | "
                  + " | ".join(x[:260] for x in text.splitlines() if any(q in x for q in ("has learned", "SUMMARY", "Error", "weights"))), flush=True)
            self.assertEqual(code, 0, text[-2500:])

    def test_the_second_night(self):
        from research.brain import exam, tonight
        now = lambda folder: json.loads(torch.load(folder / "brain" / "state.pt", map_location="cpu", weights_only=True)["now"])
        begin = time.time()
        old, self.folder = self.first(), self.home / "night-2"
        was, before, weights = shot(old), now(old), slow(old)
        line = ("research.brain.apprentice", *self.SMALL, "--shifts", 8, "--warm", 1, "--tonight", old, "--limit-minutes", 90)
        self.story.append(f"the first night: step {before['step']}, {before['spent']:.0f} s learned, {time.time() - begin:.0f} s")

        held = tonight.lock(old)                # the first night still packs
        code = self.start(*line).wait(120)
        held.close()
        self.assertEqual((code, [q.name for q in self.folder.rglob("*") if q.is_file()]), (1, ["first.txt"]), self.told.read_text(encoding="utf-8", errors="replace")[-600:])
        self.assertIn("still runs", self.told.read_text(encoding="utf-8", errors="replace"))

        done, last = {}, before["step"]         # what is played once stays as it is

        def look(name):
            nonlocal done, last
            self.assertEqual(damaged(self.folder), [], self.story)
            self.assertEqual(shot(old), was, f"{name}: somebody wrote into the folder of the first night")
            marks = {}
            for q in ("shifts", "exam-*"):
                for p in self.folder.glob(f"{q}/*.json"):
                    text = p.read_text(encoding="utf-8")
                    marks[p.relative_to(self.folder).as_posix(), json.loads(text).get("brain")] = text
            # an exam may be played anew by another file of the best brain. The same file never plays the same shift twice
            self.assertEqual([k for k, v in done.items() if marks.get(k, v if k[1] else None) != v], [], f"{name}: played twice")
            here = now(self.folder) if (self.folder / "brain" / "state.pt").exists() else before
            self.assertGreaterEqual(here["step"], last, f"{name}: learned steps are lost")
            done, last = marks, here["step"]
            self.story[-1] += f" (step {here['step']}, {here['spent'] - before['spent']:.0f} s of this night learned, {sum(k[0].startswith('shifts') for k in marks)} shifts and {sum(k[0].startswith('exam') for k in marks)} of the exam there, brain to play with: {(self.folder / 'newest.npz').exists()})"
            print(self.story[-1], flush=True)
            return here

        def stop(name, wait, everybody, ready=lambda: True):
            p, log = self.start(*line), self.folder / "logs" / f"{name}.txt"
            while p.poll() is None and time.time() - self.born < 400 and not (ready() if name == "8-pack" else log.exists() and log.stat().st_mtime > self.born and log.stat().st_size and ready()):
                time.sleep(.01)                 # the packing writes no word before it has ended
            time.sleep(wait)
            alive = p.poll() is None
            if alive:
                self.pull(p, everybody or not WINDOWS)
            self.story.append(f"{name} {'all' if everybody else 'first'} {'killed' if alive else f'had ended with {p.returncode}'} after {time.time() - self.born:.0f} s")
            if not alive:
                print(ascii(self.told.read_text(encoding="utf-8", errors="replace")[-3000:]), flush=True)
            return look(name)

        for wait in (3, 14):                    # in the minutes in which he learns to do without the feeling of his stick
            here = stop("learn", wait, True)
            self.assertFalse((self.folder / "newest.npz").exists() or any((self.folder / "shifts").iterdir()), f"he plays before he has learned it: {here['spent'] - before['spent']}")
        self.assertEqual(json.loads((self.folder / "brain" / "came.json").read_text())["step"], before["step"])
        here = stop("play-0", 1.5, True)
        self.assertGreater(here["spent"] - before["spent"], 59)
        stop("play-1", 4, False)
        stop("exam-0", 3, True, lambda: any(self.folder.glob("exam-*/*.json")))
        stop("exam-1", 1, False)
        noise = self.folder / "logs" / "zz.txt"
        noise.write_text(os.urandom(20_000_000).hex(), encoding="ascii")
        stop("8-pack", 0, True, (self.folder / "night-2.zip.part").exists)
        noise.unlink(missing_ok=True)
        p = self.start(*line)
        code = p.wait(600)
        text = self.told.read_text(encoding="utf-8", errors="replace")
        self.story.append(f"the last start: {code} after {time.time() - self.born:.0f} s")
        here = look("the end")
        print("\nsecond night: " + "; ".join(self.story), flush=True)
        print("\n".join(ascii(x[:420]) for x in text.splitlines() if x.startswith("SUMMARY")), flush=True)
        self.assertEqual(code, 0, text[-3000:])
        self.assertNotIn("Traceback", text)
        rows = [json.loads(q.read_text(encoding="utf-8")) for q in sorted((self.folder / "shifts").glob("[0-9]*.json"))]
        self.assertEqual([r["shift"] for r in rows], list(range(1, 9)))
        self.assertFalse([r for r in rows if r.get("broken")])
        step = tonight.learned(self.folder / "night-2-brain.npz")
        marks = exam.marks(self.folder / f"exam-{step}")
        self.assertEqual((len(marks), len({r["brain"] for r in marks}), len({json.dumps(r["way"]) for r in marks})), (len(exam.plan()), 1, 1))
        size = far(slow(self.folder), weights)
        print(f"his weights have moved by {size:.0%} of their size in {here['step'] - before['step']} steps", flush=True)
        self.assertLess(size, .5)
        with zipfile.ZipFile(self.folder / "night-2.zip") as z:
            self.assertIsNone(z.testzip())


if not LONG:
    del Long
    Second.test_a_first_night_that_is_broken = Second.test_an_old_brain_on_a_pretended_card = None      # FOR ONE RUN ONLY


if __name__ == "__main__":
    unittest.main()
