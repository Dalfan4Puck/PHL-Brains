"""The plug is pulled while the long runs of the night work. Nobody watches them, so the same line has to go on afterwards.

Run python -m unittest tests.test_break_night. It needs PyTorch and the house weights and takes some minutes. On Windows it also
ends the first process alone. Its children live on there and hold files open, and such a file cannot be moved or deleted.
"""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

from phl_brains.ctu import assets

try:
    import torch
except ImportError:
    torch = None

ROOT, WINDOWS = Path(__file__).resolve().parents[1], os.name == "nt"
HOUSE = (assets.CACHE / assets.NAME).exists()


def damaged(folder):
    """The finished files that cannot be read. Half a file may only lie there under the name of a .part."""
    import numpy as np
    bad = []
    for p in sorted(Path(folder).rglob("*")):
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


@unittest.skipIf(torch is None, "needs PyTorch")
@unittest.skipUnless(HOUSE, "needs the house weights")
class Night(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="night ü ")).resolve()
        self.asked = self.folder = self.home / "run"
        self.starts, self.story = 0, []
        self.addCleanup(shutil.rmtree, self.home, ignore_errors=True)

    def start(self, module):
        self.starts += 1
        self.born, self.told = time.time(), self.home / f"start-{self.starts}.txt"
        with self.told.open("wb") as out:
            return subprocess.Popen([sys.executable, "-m", module, "--smoke", "--folder", str(self.asked)], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out,
                                    stderr=subprocess.STDOUT, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, start_new_session=not WINDOWS)

    def pull(self, p, everybody):
        if not everybody:
            p.kill()
        elif WINDOWS:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            os.killpg(p.pid, signal.SIGKILL)
        p.wait(60)

    def night(self, module, plugs, minutes=6):
        """plugs: the name of a log, how long after its first word, and whether everybody dies or only the first process."""
        if module.endswith("apprentice"):       # a small loop writes beside the folder of a night, never into it
            self.asked, self.folder = self.folder, self.folder.with_name("run-smoke")
        for name, wait, everybody in plugs:
            p, log = self.start(module), self.folder / "logs" / f"{name}.txt"
            while p.poll() is None and time.time() - self.born < 60 * minutes and not (log.exists() and log.stat().st_mtime > self.born and log.stat().st_size):
                time.sleep(.05)
            time.sleep(wait)
            alive = p.poll() is None
            if alive:
                self.pull(p, everybody or not WINDOWS)
            self.story.append(f"{name} {'all' if everybody else 'first'} {'killed' if alive else f'had ended with {p.returncode}'} after {time.time() - self.born:.0f} s")
            self.assertEqual(damaged(self.folder), [], self.story)
        p = self.start(module)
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
        for _ in range(60):                     # nobody is left who still holds a file
            shutil.rmtree(self.folder, ignore_errors=True)
            if not self.folder.exists():
                break
            time.sleep(1)
        self.assertFalse(self.folder.exists(), f"somebody still holds {[str(q.relative_to(self.folder)) for q in self.folder.rglob('*')][:9]}")

    def test_the_first_run_goes_on(self):
        self.night("research.brain.tonight", [("5-learn", .5, False), ("6-exam", 1, True)])

    def test_the_loop_of_the_night_goes_on(self):
        self.night("research.brain.apprentice", [("learn", 3, False), ("play-0", 2, True), ("exam-0", 1, False)])

    def test_many_stops(self):
        """An experiment for one evening, not for every check."""
        self.night("research.brain.apprentice", [("check", .2, False), ("learn", .1, True), ("learn", 1, False), ("learn", 5, False), ("learn", 7, True), ("play-1", .5, False),
                                                 ("play-0", 1.5, False), ("play-1", 4, True), ("learn", 9, False), ("exam-0", .3, True), ("exam-1", 2, False), ("8-pack", .1, False), ("8-pack", .5, True)])


if __name__ == "__main__":
    unittest.main()
