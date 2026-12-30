"""The plug is pulled while the long runs of the night work. Nobody watches them, so the same line has to go on afterwards.

One short test runs in every check: the plug is pulled in the middle of the learning, and the next start writes into a window that stands
still. The long ones (eleven stops in a row, stops in the first run, a window that is gone) take 13 minutes of two processors. They run
only when they are asked for:

    PLUGS=1 python -m unittest tests.test_break_night            on Windows: set PLUGS=1

Run them in a process of their own. They need PyTorch and the house weights. On Windows they also end the first process alone. Its children
live on there and hold files open, and such a file cannot be moved or deleted.
"""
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
    SMALL = ("--pond", "--device", "cpu", "--lessons", "toy", "--size", "small", "--windows", 2, "--length", 16, "--games", 2, "--shifts", 4, "--seconds", 2, "--every", 3, "--first", 0)

    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="night ü ")).resolve()
        self.folder, self.starts, self.story = self.home / "run", 0, []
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
        self.night(plugs, "research.brain.apprentice", *self.SMALL, "--tonight", self.home / "nothing", *more, **options)

    def deaf(self, way, minutes=5, key=True, before=()):
        """The loop writes into a pipe. After its first words nobody reads any more (full), or the other end is gone (closed).
        key: when everything is done somebody presses a key in the window, and it shows what has waited. before: a stop in an earlier start."""
        folder, (ear, mouth) = self.folder, os.pipe()
        for name, wait in before:
            p, log = self.start("research.brain.apprentice", *self.SMALL, "--tonight", self.home / "nothing", "--no-exam", "--limit-minutes", 30), folder / "logs" / f"{name}.txt"
            while p.poll() is None and time.time() - self.born < 60 * minutes and not (log.exists() and log.stat().st_size):
                time.sleep(.05)
            time.sleep(wait)
            self.assertIsNone(p.poll(), self.told.read_text(encoding="utf-8", errors="replace")[-2000:])
            self.pull(p, True)
            self.assertEqual(damaged(folder), [])
        begin, p = time.time(), subprocess.Popen([sys.executable, "-m", "research.brain.apprentice", "--folder", str(folder), *map(str, self.SMALL), "--tonight", str(self.home / "nothing"),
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


if not LONG:
    del Long


if __name__ == "__main__":
    unittest.main()
