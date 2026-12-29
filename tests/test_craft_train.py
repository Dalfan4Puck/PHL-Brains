"""Exercise the public download contract without a network request."""

import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipIf
from unittest.mock import patch
from hashlib import sha256

try:
    import numpy as np
except ImportError:
    np = None
else:
    from examples.craft import train


@skipIf(np is None, "Requires NumPy")
class DownloadTests(TestCase):
    def test_explicit_download_checks_content_and_never_overwrites(self):
        with TemporaryDirectory() as folder:
            base = Path(folder) / "data"
            src = b"numeric table"
            calls = []

            def get(url, timeout):
                calls.append((url, timeout))
                return io.BytesIO(src)

            table = ("human.npz", len(src), sha256(src).hexdigest())
            with patch.dict(train.ARTIFACTS, {"reach": table}):
                file = train.fetch(base, "reach", get)
                self.assertEqual(file.read_bytes(), src)
                self.assertEqual(train.fetch(base, "reach", get), file)
                self.assertEqual(calls, [(train.URL + "human.npz", 120)])
                file.write_bytes(b"changed")
                with self.assertRaises(FileExistsError):
                    train.fetch(base, "reach", get)
                self.assertEqual(file.read_bytes(), b"changed")

    def test_reject_partial_and_wrong_hash(self):
        with TemporaryDirectory() as folder:
            for payload in (b"short", b"forged", b"longest"):
                table = ("contact.npz", 6, sha256(b"public").hexdigest())
                with patch.dict(train.ARTIFACTS, {"contact": table}), self.assertRaises(ValueError):
                    train.fetch(Path(folder), "contact", lambda *a, **kw: io.BytesIO(payload))
            self.assertFalse((Path(folder) / "contact.npz").exists())

    def test_cannot_load_a_different_table(self):
        with TemporaryDirectory() as folder:
            base = Path(folder)
            with self.assertRaises(ValueError):
                train.dataset(base, "unlisted")
            for kind, (name, *_) in train.ARTIFACTS.items():
                (base / name).write_bytes(b"bad")
                with self.assertRaises(ValueError):
                    train.dataset(base, kind)
