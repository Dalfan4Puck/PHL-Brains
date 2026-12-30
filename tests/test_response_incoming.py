"""Regression checks for loose-puck timing, eye-hand feedback, and public inference."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path


@unittest.skipUnless(find_spec("numpy"), "Uses NumPy")
class Feedback(unittest.TestCase):
    def test_no_contact_or_short_control(self):
        import numpy as np

        from research.response.deflections import summary

        control = np.ones(120, bool)
        speed = np.full(120, 5.0)
        touch = np.zeros(120, bool)
        self.assertEqual(summary(control, touch, speed)["hit"], 0)
        touch[54] = True
        self.assertEqual(summary(control, touch, speed)["clean"], 1)
        control[103] = False
        self.assertEqual(summary(control, touch, speed)["clean"], 0)
        control[103] = True
        touch[54] = False
        touch[55] = True
        self.assertEqual(summary(control, touch, speed)["clean"], 0)

    def test_reset_is_identical_for_a_bare_and_wrapped_player(self):
        from types import SimpleNamespace

        from research.response.deflections import reset

        bare = SimpleNamespace(seed=77, shifts=3)
        bare.reset = lambda: setattr(bare, "shifts", bare.shifts + 1)
        shell = SimpleNamespace(pupil=SimpleNamespace(base=SimpleNamespace(who=bare)), reset=bare.reset)
        for n, player in enumerate((bare, shell, bare)):
            reset(player, 9 - n)
            self.assertEqual((bare.seed, bare.shifts), (9 - n, 1))

    def test_reference_sees_only_the_shown_puck(self):
        from types import SimpleNamespace

        import numpy as np

        from research.response.deflections import Reference

        if not find_spec("torch"):
            self.skipTest("PyTorch required")
        ref = object.__new__(Reference)
        orders = np.zeros((10, 12), "f")
        seen = []
        ref.entry = None
        ref.team = SimpleNamespace(
            step=lambda q: seen.append(q.f.copy()) or orders,
            skating=SimpleNamespace(wrists=lambda frame, j, u: {0: "original"}),
        )
        frame = SimpleNamespace(f=np.zeros(12), spin=np.zeros(7), extra=np.zeros((10, 12)))
        disk = np.arange(6, dtype="f")
        _, path = ref.decision(frame, disk, np.zeros((10, 48)), 2)
        self.assertEqual(path, {0: "original"})
        np.testing.assert_array_equal(seen[0][4:10], disk)
        np.testing.assert_array_equal(frame.f, np.zeros(12))

    def test_bad_start_rejected_before_loading(self):
        from research.response.deflections import FILE, samples

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / FILE).write_bytes(b"other version")
            with self.assertRaisesRegex(ValueError, "Wrong deflection"):
                samples(tmp)

    def test_handedness_and_velocity_matter(self):
        import numpy as np

        from research.response import meet

        n = 18
        p = np.array([0.0, 42.0, 10.0], "f")
        foot = np.array([[0.0, 1.0, 1.0, 0.0, 0.0]], "f")
        o = np.zeros(152, "f")
        o[14] = 1.0
        o[2] = o[4] = 6.0
        o[15:19] = [0.12, 2.6, 2.61, 0.08]
        o[24:27] = [-0.42, 1.62, 0.07]
        paths = np.zeros((1, 5, 10), "f")
        paths[0, :, 0] = np.arange(1, 6) * (0.4 / 3.0)
        paths[0, :, 2] = 2.4 - np.arange(5) * 0.45
        paths[0, :, 7] = 6.0
        for hand in [1.0, -1.0]:
            o[10] = hand
            banks = []
            for delta in [-2.0, 2.0]:
                paths[0, :, 1] = delta * paths[0, :, 0] * hand
                paths[0, :, 3] = delta * hand
                o[19] = delta
                bank = meet.plans(o, p, foot, paths, 0.2, n, np.random.default_rng(713))
                banks.append(bank)

                def repeat(x):
                    return np.repeat(x[None], n, axis=0)

                feats = meet.features(repeat(o), repeat(p), repeat(foot[0]), bank, 0.2, repeat(paths[0]))
                self.assertEqual(feats.shape, (n, 230))
                self.assertTrue(np.isfinite(feats).all())
                change = np.diff(bank, axis=1, prepend=np.broadcast_to(p, (n, 1, 3)))
                self.assertTrue(np.all(np.abs(change) <= [1.0001, 9.501, 16.801]))
            self.assertGreater(float(np.mean(banks[1][:, 3, 2] - banks[0][:, 3, 2])), 0.0)


if __name__ == "__main__":
    unittest.main()
