"""Offline LEVEL viewer. All examples use artificial contact intervals."""

import unittest

import numpy as np

from research.response.sight.level_review import pose, retouch


class Review(unittest.TestCase):
    def test_repeat_traces_last_touch_before_gap(self):
        hit = np.zeros((65, 10))
        who = np.zeros_like(hit)
        who[:, 3] = 1
        hit[[10, 11, 13, 16, 17], 3] = 1
        self.assertEqual(retouch(hit, who, 3, 0, 10), (16, 2))
        hit[15, 2] = 1
        self.assertEqual(retouch(hit, who, 3, 0, 10), (-1, 0))

    def test_no_false_markers(self):
        hit = np.zeros((66, 10))
        who = np.zeros_like(hit)
        self.assertEqual(retouch(hit, who, 0, -1, -1), (-1, 0))
        who[:, 0] = 1
        hit[[61, 64], 0] = 1
        self.assertEqual(retouch(hit, who, 0, 0, 61), (-1, 0))
        self.assertEqual(retouch(hit, who, 0, 2, 61), (64, 2))

    def test_camera_preserves_blade_centre(self):
        body = np.zeros((5, 10, 13), dtype="f")
        body[..., 1] = 7
        body[..., 5] = 1
        body[..., 7:10] = [0.9, 0.2, 8.1]
        converted = pose(body, np.ones(10))
        self.assertEqual(converted.shape, (5, 10, 14))
        np.testing.assert_array_equal(converted[..., 8:11], body[..., 7:10])
        np.testing.assert_array_equal(converted[..., 2], body[..., 1])
