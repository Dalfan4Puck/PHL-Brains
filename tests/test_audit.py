"""Publish and audit a made-up series, then change one thing at a time. No game or PyTorch needed."""

import gzip
import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from phl_brains import FORMAT, MEMORY, Result, blank, compile_brain
from phl_brains.ctu import record, report, series
from tests.test_match import fixture
from tests.test_scoring import shift

try:
    import numpy as np
except ImportError:
    np = None


def brain(name, speed):
    """Sprint above a speed. Pitch follows a counter in memory, so a replay has to carry memory along."""
    rule = dict(when=[">", "speed", speed], set=dict(sprint=1, pitch="mem.0"))
    counter = {"0": ["+", "mem.0", 1]}
    return compile_brain(json.dumps(dict(format=FORMAT, name=name, rules=[rule], memory=counter)))


BRAINS = brain("Candidate", 4.5), brain("Opponent", 6.5)


def save(folder, mode="5v5", measured=None, tape=None):
    """Write the files of a finished series the way the runner does, then publish it."""
    spec, legs = fixture(mode)
    spec.update(brains=[b.digest for b in BRAINS], traces=True, tapes=tape is not None)
    folder.mkdir()
    series.store(folder / "series.json", spec)
    records = []
    for j, leg in enumerate(legs):
        leg.update(measured or {})
        home = folder / f"shift-{j + 1:02d}-made-up"
        home.mkdir()
        (home / "unity.log").write_bytes(b"made up\n")
        series.store(home / "rink.json", [[0] * 43] * (leg["frames"] + 1))
        if tape:
            np.savez(home / "tape.npz", **tape)
        for slot, player in enumerate(leg["players"]):
            entry = BRAINS[slot ^ (j % 2)]
            totals, memory, fired = record.Fingerprints(), (0.0,) * MEMORY, 0
            with gzip.open(home / (report.SIDES[slot] + ".jsonl.gz"), "xb") as log:
                for t in range(leg["frames"]):
                    line = series.encoded(dict(blank(), time=t / 30, speed=float(t % 10))) + b"\n"
                    action = entry.step(json.loads(line), memory)
                    memory = action.memory
                    fired += bool(action.fired)
                    totals.append(line, action)
                    log.write(line)
            player.update(brain=entry.digest, fired=fired, **totals.seal())
        files = {name: series.sha(home / name) for name in series.outputs(spec)}
        records.append(dict(series=series.fingerprint(spec), directory=home.name, result=leg, files=files))
        series.store(series.record_file(folder, j), records[-1])
    with redirect_stdout(io.StringIO()):
        series.publish_local(folder, spec, records)
    return spec, records


def put(folder, name, value, *keys):
    """Change one field of a saved JSON file."""
    path = folder / name
    doc = node = json.loads(path.read_bytes())
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value
    path.write_bytes(series.encoded(doc) + b"\n")


def flip(folder, name):
    """Change one byte near the end of a file."""
    path = folder / name
    data = bytearray(path.read_bytes())
    data[-2] ^= 1
    path.write_bytes(data)


def audit(folder, brains=BRAINS):
    out = io.StringIO()
    with redirect_stdout(out):
        series.audit(folder, brains)
    return out.getvalue()


class Receipts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        home = tempfile.TemporaryDirectory()
        cls.addClassCleanup(home.cleanup)
        cls.home = Path(home.name)
        save(cls.home / "run")

    def rejects(self, message, edit, *args, brains=BRAINS):
        """Make one edit in a fresh copy of the series. The audit has to name the problem."""
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "run"
            shutil.copytree(self.home / "run", folder)
            edit(folder, *args)
            with self.assertRaisesRegex(ValueError, message):
                audit(folder, brains)

    def test_untouched_series_passes(self):
        self.assertIn("Checked 2 shifts and 360 decisions.", audit(self.home / "run"))
        for mode in ("1v0", "1v0-g"):
            save(self.home / mode, mode)
            self.assertIn("Checked 2 shifts and 180 decisions.", audit(self.home / mode))

    def test_publish_never_replaces_a_changed_file(self):
        folder = self.home / "again"
        spec, records = save(folder)
        with redirect_stdout(io.StringIO()):
            series.publish_local(folder, spec, records)
            for name in ("result.json", "scorecard.md", "match.brain.html"):
                before = (folder / name).read_bytes()
                flip(folder, name)
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Refusing to replace"):
                    series.publish_local(folder, spec, records)
                (folder / name).write_bytes(before)

    def test_one_changed_log_line(self):
        def edit(folder, j, color, change, reseal):
            log = folder / f"shift-{j:02d}-made-up" / f"{color}.jsonl.gz"
            lines = gzip.decompress(log.read_bytes()).splitlines(True)
            lines[40] = series.encoded(dict(json.loads(lines[40]), **change)) + b"\n"
            log.write_bytes(gzip.compress(b"".join(lines)))
            if reseal:
                put(folder, f"shift-{j:02d}.json", series.sha(log), "files", log.name)

        # The brains never read stamina. A matching file hash does not hide the edit.
        for j in (1, 2):
            for color in report.SIDES:
                with self.subTest(shift=j, color=color):
                    self.rejects(f"Changed shift receipt {j}", edit, j, color, dict(stamina=0.5), False)
                    self.rejects("log and saved decisions", edit, j, color, dict(stamina=0.5), True)
        self.rejects("observation time", edit, 1, "red", dict(time=2.0), True)

    def test_one_changed_receipt_field(self):
        player = ("result", "players", 0)
        for value, *keys, message in (
            ("0", "series", "Changed shift receipt 1"),
            ("0", "files", "unity.log", "Changed shift receipt 1"),
            ("shift-02-made-up", "directory", "Unexpected shift directory"),
            ("shift-01-made-up/../shift-01-made-up", "directory", "Unexpected shift directory"),
            (0, *player, "fired", "log and saved decisions"),
            ("0", *player, "observations", "log and saved decisions"),
            ("0", *player, "decisions", "log and saved decisions"),
            (1, *player, "changed", "Summary and shift receipts differ"),
            (0, "result", "goal", "Summary and shift receipts differ"),
            (119, "result", "metrics", 0, "controlTicks", "Summary and shift receipts differ"),
        ):
            with self.subTest(keys=keys):
                self.rejects(message, put, "shift-01.json", value, *keys)

    def test_one_changed_file(self):
        for name, message in (
            ("scorecard.md", "Changed scorecard"),
            ("shift-01-made-up/unity.log", "Changed shift receipt 1"),
            ("shift-02-made-up/rink.json", "Changed shift receipt 2"),
        ):
            with self.subTest(name=name):
                self.rejects(message, flip, name)
        self.rejects("receipts differ", put, "result.json", 2, "summary", "goals", 0)
        self.rejects("Changed shift receipt 1", put, "series.json", "0", "runner")

    def test_audit_needs_the_same_brains_and_saved_logs(self):
        self.rejects("Audit requires", lambda folder: None, brains=BRAINS[::-1])
        for key, value in (("format", "other"), ("traces", False), ("starts", [["D01", "pose"]] * 25)):
            with self.subTest(key=key):
                self.rejects("Audit requires", put, "series.json", value, key)

    def test_receipts_hash_fixed_bytes(self):
        action = Result(dict(yaw=1.5, drive=1.0), (0.0, 2.0), frozenset(("yaw", "drive")), (1, 3))
        line = b'[{"drive":1.0,"yaw":1.5},[0.0,2.0],["drive","yaw"],[1,3]]\n'
        self.assertEqual(record.decision_line(action), line)
        totals = record.Fingerprints()
        for _ in range(2):
            totals.append(b"seen\n", action)
        expected = dict(observations=b"seen\n" * 2, decisions=line * 2)
        self.assertEqual(totals.seal(), {k: sha256(v).hexdigest() for k, v in expected.items()})


@unittest.skipUnless(np is not None, "Optional NumPy checks for physics tapes")
class Tapes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from phl_brains.ctu import score, tracking

        home = tempfile.TemporaryDirectory()
        cls.addClassCleanup(home.cleanup)
        cls.home = Path(home.name)
        frames, ticks = shift()
        cls.tape = {k: np.stack([getattr(v, k) for v in frames]) for k in ("f", "b", "spin", "extra")}
        cls.tape.update(ticks=ticks, commands=np.zeros((90, 10, 12)), wrists=np.zeros((300, 10, 4)))
        metrics, events = score.measure(frames, ticks)
        track = tracking.from_game(frames, [1, 1, 2, 2, 3] * 2)
        cls.measured = dict(goal=1, metrics=metrics, events=events, tracking=track)
        cls.leg = dict(fixture()[1][0], **cls.measured)

    def rejects(self, message, leg=(), **arrays):
        path = self.home / "tape.npz"
        np.savez(path, **{k: v for k, v in (self.tape | arrays).items() if v is not None})
        with self.assertRaisesRegex(ValueError, message):
            series.audit_tape(path, dict(self.leg, **dict(leg)))

    def test_audit_recomputes_both_clocks(self):
        folder = self.home / "run"
        save(folder, measured=self.measured, tape=self.tape)
        self.assertIn("Recomputed both clocks", audit(folder))
        put(folder, "shift-02.json", 118, "result", "metrics", 0, "controlTicks")
        with self.assertRaisesRegex(ValueError, "disagrees with the physics tape"):
            audit(folder)
        flip(folder, "shift-01-made-up/tape.npz")
        with self.assertRaisesRegex(ValueError, "Changed shift receipt 1"):
            audit(folder)

    def test_score_must_match_the_tape(self):
        metrics = [dict(row) for row in self.measured["metrics"]]
        metrics[1]["shots"] += 1
        for change in (
            dict(goal=0),
            dict(metrics=metrics),
            dict(events=self.measured["events"][1:]),
            dict(tracking=dict(self.measured["tracking"], loose=0)),
        ):
            with self.subTest(field=[*change]):
                self.rejects("physics tape", change)
        ticks = self.tape["ticks"].copy()
        ticks[:3, 19 + 50 : 19 + 58] = 0  # Remove the first touch.
        self.rejects("physics tape", ticks=ticks)

    def test_tape_must_be_complete(self):
        self.rejects("Incomplete", wrists=None)
        self.rejects("field ticks", ticks=self.tape["ticks"][:-1])
        self.rejects("field commands", commands=np.full((90, 10, 12), np.nan))
        b = self.tape["b"].copy()
        b[40, 0, 4] += 0.01
        self.rejects("Misaligned", b=b)

    def test_fixture_has_every_setting_of_a_real_series(self):
        """test_match compares each of these, so a new setting has to be compared as well."""
        from phl_brains.ctu import openings

        deck = openings.schedule(["D03"])
        with patch.dict(sys.modules, torch=SimpleNamespace(__version__="0")):
            spec = series.specification(dict(game="B1692", ctu="trial"), deck, BRAINS, 90, True, True)
        self.assertEqual(spec.keys(), fixture()[0].keys() | {"traces", "tapes"})
