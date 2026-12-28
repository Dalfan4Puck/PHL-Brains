"""Fixed observations let a creator check edits without sharing a brain."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from phl_brains import FORMAT, BrainError, blank, compile_brain
from phl_brains.__main__ import main, starter
from phl_brains.review import compare, observations


def shift(n, start=0):
    return io.BytesIO(b"".join(json.dumps(dict(blank(), time=i/30)).encode()+b"\n"
                               for i in range(start, start+n)))


def make(rules, memory=None):
    return compile_brain(json.dumps(dict(format=FORMAT, name="Draft", rules=rules, memory=memory or {})))


class Review(unittest.TestCase):
    def test_identity(self):
        rush = compile_brain(starter("rush"))
        review = compare(rush, rush, shift(30))
        self.assertEqual(review["changed"], 0)
        self.assertEqual(review["ticks"], 30)

    def test_independent_memory_and_counts(self):
        a = make([{"set": {"pivot": "mem.0"}}], {"0": 1})
        b = make([{"set": {"sprint": 1, "pivot": "mem.0"}}], {"0": 0})
        q = compare(a, b, shift(4))
        self.assertEqual(q["counts"]["pivot"], 3)
        self.assertEqual(q["counts"]["sprint"], 4)
        self.assertEqual(q["changed"], 4)
        self.assertEqual(q["events"][0]["controls"], {"sprint": [0., 1.]})
        self.assertEqual(q["events"][1]["controls"]["pivot"], [1., 0.])

    def test_wrist_assignment_masks_finer_host_stroke(self):
        q = compare(make([]), make([{"set": {"roll": 0, "sprint": 0}}]), shift(1))
        self.assertEqual(q["events"][0]["controls"], {"roll": [None, 0.]})

    def test_require_complete_ordered_clock(self):
        p = make([])
        with self.assertRaises(BrainError):
            compare(p, p, shift(3, start=1))
        for lines in (b"", b"[]", b"{}\n"*901, b" "*65537):
            with self.assertRaises(BrainError):
                list(observations(io.BytesIO(lines)))

    def test_compare_cli(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as out:
            src, draft, log = (Path(tmp)/name for name in ("old", "new", "log"))
            src.write_bytes(make([]).canonical)
            draft.write_bytes(make([{"set": {"drive": 1}}]).canonical)
            log.write_bytes(shift(3).read())
            self.assertEqual(main(["compare", str(draft), "--against", str(src), "--log", str(log)]), 0)
            self.assertIn("3 of 3 decisions differ", out.getvalue())
            self.assertIn("drive 0->1", out.getvalue())
