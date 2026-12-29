"""Fixed observations let a creator check edits without sharing a brain."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zlib

from phl_brains import FORMAT, BrainError, blank, compile_brain
from phl_brains.__main__ import main, starter
from phl_brains.review import compare, observations


def shift(n, start=0):
    return io.BytesIO(b"".join(json.dumps(dict(blank(), time=i/30)).encode()+b"\n"
                               for i in range(start, start+n)))


def make(rules, memory=None):
    return compile_brain(json.dumps(dict(format=FORMAT, name="Draft", rules=rules, memory=memory or {})))


class Review(unittest.TestCase):
    def errors(self, data, name="log.jsonl"):
        """What replay and compare each print about a bad log."""
        found = []
        with TemporaryDirectory() as tmp:
            brain, log = Path(tmp)/"brain", Path(tmp)/name
            brain.write_bytes(make([]).canonical)
            log.write_bytes(data)
            for command in (["replay", str(brain)], ["compare", str(brain), "--against", str(brain)]):
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
                    self.assertEqual(main([*command, "--log", str(log)]), 1)
                found.append(err.getvalue().strip())
        return found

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

    def test_errors_name_the_line_in_the_file(self):
        lines = shift(60).readlines()
        cut = b"".join([*lines[:56], lines[56][:200]+b"\n", *lines[57:]])
        self.assertEqual(self.errors(cut), ["Log line 57 is not a valid observation. Use one JSON object per line."]*2)
        partial = json.loads(lines[2])
        del partial["speed"]
        lines[2] = json.dumps(partial).encode()+b"\n"
        self.assertEqual(self.errors(b"".join(lines)), ["Log line 3. Expected a complete skater observation "
                                                   "and eight memory cells."]*2)
        with self.assertRaisesRegex(BrainError, "^Log line 2. Compare needs a full shift"):
            compare(make([]), make([]), io.BytesIO(lines[0]+lines[4]))

    def test_blank_lines_may_only_end_a_log(self):
        def read(data):
            return len(list(observations(io.BytesIO(data))))
        for end in (b"\n", b" \r\n\t\n", b"\n"*65536):
            self.assertEqual(read(b"{}\n"*10 + end), 10)
        self.assertEqual(read(b"{}\n"*900 + b"\n\n"), 900)
        for end in (b"\n{}\n", b"\n"*65537):
            with self.assertRaisesRegex(BrainError, "^Log line 11 is not"):
                read(b"{}\n"*10 + end)
        for data, message in ((b"{}\n"*900 + b"\n{}", "at most 900"), (b" \n\n", "log is empty")):
            with self.assertRaisesRegex(BrainError, message):
                read(data)

    def test_damaged_gzip_logs(self):
        packer = zlib.compressobj(wbits=31)
        cut = packer.compress(shift(3).read()) + packer.flush(zlib.Z_SYNC_FLUSH)
        self.assertEqual(self.errors(cut, "log.jsonl.gz"), ["Log line 4 cannot be read. The file is incomplete, "
                                                       "damaged or not gzip. Copy it again."]*2)
        # No deflate block starts with these bits, so zlib itself has to give up. The next two have
        # a wrong checksum and no compression at all.
        for data in (cut + b"\xff"*8, cut + packer.flush()[:-8] + bytes(8), shift(3).read()):
            for message in self.errors(data, "log.jsonl.gz"):
                self.assertRegex(message, "^Log line [1-4] cannot be read")

    def test_compare_cli(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as out:
            src, draft, log = (Path(tmp)/name for name in ("old", "new", "log"))
            src.write_bytes(make([]).canonical)
            draft.write_bytes(make([{"set": {"drive": 1}}]).canonical)
            log.write_bytes(shift(3).read())
            self.assertEqual(main(["compare", str(draft), "--against", str(src), "--log", str(log)]), 0)
            self.assertIn("3 of 3 decisions differ", out.getvalue())
            self.assertIn("drive 0->1", out.getvalue())
