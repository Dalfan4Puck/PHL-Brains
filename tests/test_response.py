"""Small checks for Response. No game, download or card is needed."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory


@unittest.skipUnless(find_spec("numpy") and find_spec("torch"), "Uses match packages")
class ResponseTests(unittest.TestCase):
    def test_catch_changes_with_only_velocity(self):
        import numpy as np

        from research.response.hands import approach

        o = np.zeros(152, "f")
        o[10] = 1.0
        o[14] = 1.0
        o[16] = 3.16
        o[17] = 3.16
        o[18] = 0.04
        o[4] = 6.6
        o[20] = 3.45
        o[24:26] = [-0.21, 1.8]
        y = []
        for v in [-2.2, 0.0, 2.2]:
            o[19] = v
            arm, w = approach(o, o[13:15], None)
            y.append(arm[2])
            self.assertGreater(w, 0.9)
            self.assertGreater(arm[1], 30.0)
        self.assertLess(y[0], y[1])
        self.assertLess(y[1], y[2])
        # The same play reflected for the other hand.
        o[10] = -1.0
        o[19] *= -1
        o[24] *= -1
        self.assertAlmostEqual(approach(o, o[13:15], None)[0][2], -y[2], places=4)

    def test_flight_toward_the_net_from_the_wing(self):
        import numpy as np

        from research.response.finish import NET, beam

        # The skater is right of the net. The hard shot on the diagonal
        # has much less speed along the rink than the clear miss.
        o = np.zeros(152, "f")
        o[10] = o[14] = 1.0
        o[11] = 16.0
        o[12] = NET - 7.0
        o[130] = 35.0
        y = np.zeros((3, 3, 6), "f")
        y[:, :, 3] = 0.04
        y[:, :, 0] = [-16.0, 0.0, 16.0]
        y[:, :, 1] = [7.0, 23.0, 7.0]
        score, quality, power, miss, *_ = beam(o, y, np.zeros((3, 3, 3), "f"))
        self.assertEqual(score.argmax(), 0)
        self.assertLess(abs(miss[0]), 0.01)
        self.assertGreater(power[0], 17.0)
        self.assertGreater(quality[0], 0.45)

    def test_wrist_speed_limits(self):
        import numpy as np

        from research.response.flight import sample_actions

        rng = np.random.default_rng(37)
        for prev in ([-4, 61, 83], [0, 46, 0], [3, 47, -38]):
            start = np.array(prev, "f")
            c = sample_actions(start, 137, rng)
            first = np.broadcast_to(start, (len(c), 1, 3))
            diff = np.diff(c, axis=1, prepend=first)
            self.assertTrue(np.all(abs(diff) <= [1.0, 14.0, 27.0]))
            self.assertTrue(np.all(c >= [-4, -12, -92.5]))
            self.assertTrue(np.all(c <= [4, 70, 92.5]))
            self.assertTrue(np.array_equal(c[:, :, 0], np.rint(c[:, :, 0])))

    def test_only_nine_development_rushes(self):
        from research.response.__main__ import rushes

        rows = rushes()
        self.assertEqual(len(rows), 9)
        self.assertEqual(sum(q.focus == 5 for q in rows), 5)
        self.assertTrue(all(q.kind in ("rush", "carry") and q.id.startswith("1v1-G") for q in rows))

    def test_assets_checked_before_loading(self):
        from research.response import CHECKSUMS, verify

        with TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                verify(folder)
            (Path(folder) / next(iter(CHECKSUMS))).write_bytes(b"x")
            with self.assertRaises(ValueError):
                verify(folder)

    def test_local_smoke_if_weights_present(self):
        import numpy as np
        import torch

        from research.response import CHECKSUMS, skater
        from research.response.__main__ import rushes
        from research.teamplay import observe

        folder = Path("local/response")
        if not all((folder / k).is_file() for k in CHECKSUMS):
            self.skipTest("optional inference weights absent")
        original = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, original)
        torch.set_num_threads(1)
        out = []
        for side in [0, 1]:
            q = next(q for q in rushes() if q.focus == side * 5)
            o, r = observe(q.b[-1], q.b[-4], q.f[-1, 4:10], q.roles, side, 0, 480)
            saved = o.copy()
            a = skater(folder)
            a.reset()
            z = np.stack([a.step(o, r) for _ in range(4)])
            self.assertTrue(np.array_equal(o, saved))
            self.assertEqual(z.shape, (4, 4, 8))
            self.assertTrue(np.isfinite(z).all())
            self.assertTrue(np.all(z[:, 1:] == 0))
            out.append(z)
            with self.assertRaises(ValueError):
                a.step(o, np.array([1, 1, 0, 0]))
            self.assertEqual(len(a.pupil.base.who.brain.pick[0]._forward_hooks), 0)
        self.assertFalse(np.array_equal(*out))

    def test_mismatched_replays_are_rejected(self):
        from research.response.compare import paired

        a = {"race": (("initial", [1, 0], 0, 120), {"moving": 4})}
        b = {"race": (("initial", [1, 0], 0, 120), {"moving": 9})}
        self.assertEqual(paired(a, b), {"race": 5})
        for bad in (
            {},
            {"race": (("changed", [1, 0], 0, 120), {"moving": 8})},
            {"race": (("initial", [1, 0], 5, 120), {"moving": 4})},
        ):
            with self.assertRaises(ValueError):
                paired(a, bad)

    def test_loose_race_requires_first_control(self):
        import numpy as np

        from research.response.__main__ import loose
        from research.response.pickups import opening

        self.assertEqual(len(loose()), 15)
        self.assertEqual(opening(np.array([-1, 5, 5, -1, 0, 0, 0]), 0), ("theirs", 1, 2))
        self.assertEqual(opening(np.r_[np.full(200, -1), 5], 5), ("loose", None, 0))
        self.assertEqual(opening(np.r_[-1, np.zeros(50)], 0), ("ours", 1, 50))

    def test_recovery_uses_two_coordinates(self):
        import numpy as np
        import torch

        from research.response import CHECKSUMS, RECOVERY, skater
        from research.response.__main__ import rushes
        from research.teamplay import observe

        folder = Path("local/response")
        if not all((folder / name).is_file() for name in CHECKSUMS | RECOVERY):
            self.skipTest("optional recovery files absent")
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        q = next(q for q in rushes() if q.id == "1v1-G102-13974")
        o, r = observe(q.b[-1], q.b[-4], q.f[-1, 4:10], q.roles, 0, 0, 480)
        # Place the puck against the measured blade so the forecast runs.
        o[0, 15:17] = o[0, 24:26]
        o[0, 17] = np.linalg.norm(o[0, 15:17])
        o[0, 18] = 0.08
        o[0, 29] = 0.10
        o[0, 9] = 0
        a = skater(folder, "teacher", 907, "recovery")
        a.reset()
        for _ in range(6):
            a.step(o, r)
        self.assertEqual(np.shape(a.pupil.goal), (2,))
        self.assertTrue(np.isfinite(a.pupil.goal).all())
