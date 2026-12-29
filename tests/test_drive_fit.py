"""The training split, raw release measurements and candidate inputs stay separate."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from io import BytesIO
from hashlib import sha256
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None
else:
    from examples.drive import ROOT, train, choose, check, trial


@unittest.skipIf(np is None, "Requires NumPy")
class FitTests(unittest.TestCase):
    def test_games(self):
        use = train.training_games(np.arange(1, 129))
        self.assertEqual(list(np.where(use)[0] + 1), list(range(59, 85)) + list(range(90, 105)))

    def test_boundaries(self):
        y = np.zeros((1, 5, 11), "f")
        y[0, :, :4] = 1
        y[0, :, 5] = [32.0, 32.0, 31.999, 39.0, 39.0]
        y[0, :, 7] = [18, 19, 14, 0, 15]
        y[0, :, 8] = -1.4
        q = train.labels(y, np.array([-1.0], "f"))[0]
        np.testing.assert_array_equal(q[:, 5], [1, 1, 0, 1, 1])
        np.testing.assert_array_equal(q[:, 7], [1, 0, 0, 0, 1])
        np.testing.assert_array_equal(q[:, 8], [0, 0, 0, 0, 1])
        np.testing.assert_allclose(q[:, 26], 1.4 / 3.0)

    def test_candidates(self):
        start = check.data()["obs"][0]
        d = dict(
            obs=start[None].astype("f"),
            arms=choose.offer(start)[None, :16],
            spin=np.zeros(1, "f"),
            results=np.zeros((1, 16, 11), "f"),
            game=np.array([59]),
            source=np.array([0]),
        )
        before = train.grouped(d)
        d["results"][0, 1, :6] = [1, 1, 1, 0, 0, 34.0]
        after = train.grouped(d)
        self.assertEqual(before["x"].shape, (1, 16, 388))
        self.assertEqual(before["y"].shape, (1, 16, 32))
        np.testing.assert_array_equal(before["x"], after["x"])
        self.assertFalse(np.array_equal(before["y"], after["y"]))

    def test_local_weights(self):
        skater = check.practice()
        before = skater.digest
        trial.replace(skater, draw=ROOT / "draw.npz", strike=ROOT / "strike.npz")
        self.assertEqual(skater.digest, before)
        with self.assertRaises(ValueError):
            trial.local_weights(ROOT / "draw.npz", "strike")

    def test_pick_one_per_pose(self):
        from examples.release import moving

        d = moving.data()
        head = np.flatnonzero(d["game"] == 85)[:3]
        obs, arms, spin = (d[k][head] for k in ("obs", "arms", "spin"))
        skater = check.practice()
        score = trial.select(skater, obs, arms, spin)
        self.assertEqual(score.shape, (3, 22))
        np.testing.assert_allclose(
            trial.select(skater, obs, arms[:, ::-1], spin), score[:, ::-1], rtol=2e-5, atol=4e-5
        )
        np.testing.assert_array_equal(trial.indices(skater, obs, arms, spin), score.argmax(1))
        y = d["outcomes"][head]
        np.testing.assert_array_equal(
            trial.fields(y), train.labels(y, np.ones(3, "f"))[:, :, [2, 3, 5, 6, 7]]
        )

    def test_fetch(self):
        with (
            TemporaryDirectory() as tmp,
            patch.dict(train.ARTIFACTS, {"draw": ("check.npz", 4, sha256(b"data").hexdigest())}),
        ):
            root = Path(tmp)
            with self.assertRaises(ValueError):
                train.fetch(root, "draw", lambda *a, **kw: BytesIO(b"data2"))
            self.assertFalse((root / "check.npz").exists())
            p = train.fetch(root, "draw", lambda *a, **kw: BytesIO(b"data"))
            self.assertEqual(p.read_bytes(), b"data")
            self.assertEqual(train.fetch(root, "draw", lambda *a, **kw: self.fail()), p)
            p.write_bytes(b"file")
            with self.assertRaises(FileExistsError):
                train.fetch(root, "draw", lambda *a, **kw: self.fail())
            self.assertEqual(p.read_bytes(), b"file")
