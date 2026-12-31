import unittest

try:
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest("Requires NumPy") from exc

from research.duel import hunt


def shift(n=135):
    b = np.zeros((n, 10, 14))
    h = np.zeros((n, 10, 8))
    disk = np.zeros((n, 6))
    disk[:, 0] = 8
    owner = np.full(n, -1)
    return b, h, disk, owner, []


class LoosePuck(unittest.TestCase):
    def test_mirrored(self):
        fields = shift()
        a = hunt.cost(*fields, 0)
        np.testing.assert_array_equal(a, hunt.cost(*fields, 1))
        self.assertTrue((a > 0).all())
        fields[0][:, 0, 4] = 5
        self.assertFalse(hunt.cost(*fields, 0).any())
        np.testing.assert_array_equal(a, hunt.cost(*fields, 1))

    def test_growing_gap_and_stall_more_costly_than_recovery(self):
        fields = shift()
        fields[0][:45, 0, 11] = -7.0
        fields[0][45:90, 0, 11] = 7.0
        times = hunt.cost(*fields, 0)
        self.assertGreater(times[0], times[-1])
        self.assertGreater(times[-1], times[60])

    def test_owned_or_airborne(self):
        fields = shift()
        fields[3][:4] = 5
        fields[3][30:40] = 0
        fields[2][70:80, 1] = 0.36
        times = hunt.cost(*fields, 0)
        self.assertFalse(times[:21].any())
        self.assertTrue(times[21:30].all())
        self.assertFalse(times[30:57].any())
        self.assertTrue(times[57:70].all())
        self.assertFalse(times[70:80].any())

    def test_grace_on_own_touch_and_shot(self):
        fields = shift()
        fields[1][0, 0, :2] = 1
        fields[-1].append(dict(actor=0, tick=49, toward=True))
        times = hunt.cost(*fields, 0)
        self.assertFalse(times[:36].any())
        self.assertTrue(times[36:49].all())
        self.assertFalse(times[49:].any())
        self.assertTrue(hunt.cost(*fields, 1).all())

    def test_clear_while_behind(self):
        fields = shift()
        fields[0][:, 5, 6] = -3
        fields[3][:20] = 5
        fields[1][20, 0, :2] = 1
        times = hunt.cost(*fields, 0)
        self.assertFalse(times[:120].any())
        self.assertTrue(times[120:].all())
        self.assertTrue(hunt.cost(*fields, 1)[100:].all())

    def test_closing_speed_separates_body_and_puck(self):
        track = np.zeros((4, 64), int)
        track[0, 8] = 5000
        track[1:, 8] = [-50, 30, 30]
        track[1:, 0] = [-100, 0, 0]
        track[0, 11] = -1000
        row = dict(hold=[0, 0, 0, 1], opp=[1, 0, 0, 0])
        record = dict(track=track.tolist(), rows={"0": row})
        result = hunt.closing(record, 0)
        # We skate toward the puck and it still gets away. Two loose ticks follow.
        np.testing.assert_allclose(result[:7], [1, 5, 5, 5, 1, 0, 1], atol=1e-7)
        np.testing.assert_allclose(result[7:], [2, -6, 6, 6, 2, 2, 0], atol=1e-7)

    def test_last_tick(self):
        self.assertEqual(hunt.cost(*shift(1), 0).shape, (1,))

    def test_film_time_and_inconsistent_control(self):
        track = np.zeros((5, 64), int)
        track[0, 8] = 10000
        track[3, 8] = 100
        row = dict(hold=[1, 0, 0, 0, 0], opp=[0, 1, 0, 0, 0])
        record = dict(track=track.tolist(), rows={"0": row})
        np.testing.assert_allclose(hunt.physical(record, 0), [5, 50.2, 1, 1, 3, 3, 1, 5])
        row["opp"][0] = 1
        with self.assertRaises(ValueError):
            hunt.physical(record, 0)
