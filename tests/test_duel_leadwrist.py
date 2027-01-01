"""Checks for off-puck neural smoothing and independent goal audit."""

import unittest

try:
    import torch  # noqa: F401
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy and PyTorch") from exc

from research.duel import calm, leadwrist as lead, goalpath


class Smoothing(unittest.TestCase):
    def test_motion_labels(self):
        start = np.array([[0, 14, 31]], "f")
        end = np.array([[1, 10, 46]], "f")
        immediate = np.array([[0, 8, 46]], "f")
        later = np.array([[0, 9, 31]], "f")
        np.testing.assert_allclose(lead.reverse(start, end, immediate, later), [[1, 0, 0.30]], atol=1e-6)
        np.testing.assert_array_equal(lead.reverse(start, start, end, end), 0.0)

    def test_active_window(self):
        old = np.tile([0, 12.0, 11.0], (4, 1)).astype("f")
        cmd = old + [1, 7, -12]
        returning = np.tile([0.8, 0.60, 0.08], (4, 1)).astype("f")
        out = lead.regulate(old, cmd, returning, np.array([0, 0.4, 0, 0]), np.array([0, 0, 0.3, 0.12]))
        np.testing.assert_allclose(out[0], [0, 14.8, -1.0])
        np.testing.assert_array_equal(out[1:], cmd[1:])
        self.assertTrue(((np.minimum(old, cmd) <= out) & (out <= np.maximum(old, cmd))).all())

    def test_view_agrees_with_guard(self):
        views = np.zeros((3, 152), "f")
        views[:, 10] = [-1, 1, -1]
        y = lead.sensors(views, views, views, np.zeros((3, 3)), np.zeros((3, 3)), np.ones((3, 8)))
        self.assertEqual(y.shape, (3, lead.WIDTH))
        np.testing.assert_array_equal(y[:, :129], calm.features(views, views, views))
        self.assertTrue(np.isfinite(y).all())


class Goals(unittest.TestCase):
    def test_deflection_needs_no_additional_contacts(self):
        touches = np.zeros((17, 10), bool)
        shot = dict(tick=4, actor=5, result="keeper")
        touches[4, 5] = True
        touches[13:15, 4] = True

        def measure():
            return goalpath.sequence(touches, [shot], 5)["path"]

        self.assertEqual(measure(), "only keeper after attempt")
        touches[12, 0] = True
        self.assertEqual(measure(), "other")
        touches[15, 5] = True
        self.assertEqual(measure(), "later attacking touch")
        self.assertEqual(shot["result"], "keeper")
