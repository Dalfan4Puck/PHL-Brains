"""The stick angles of recorded players: python -m research.brain.wrists"""
import json
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None
else:
    from benchmarks.pond import bodies
    from research.brain import wrists


def skaters(T=240, warm=30):
    """Ten of them on curves, the angles that they are given and the blades that these angles make."""
    T += warm                                           # the first second, when the stick still comes from nowhere, is cut off
    t, i = np.arange(T)[:, None] / 30, np.arange(10)
    yaw, speed = .3 * i + np.sin(t * .7 + i), 3 + .5 * i + np.sin(t + i)
    front = np.stack([np.sin(yaw), np.cos(yaw)], -1)
    body, flag, hand = np.zeros((T, 10, 13), "f4"), np.zeros((T, 10, 7), "f4"), np.where(i % 2, 1., -1.)
    body[..., 2:4], body[..., 4:6] = front * speed[..., None], front
    body[..., :2] = np.cumsum(body[..., 2:4], 0) / 30
    aim = np.stack([35 + 25 * np.sin(2.5 * t + i), 60 * np.sin(4 * t + 2 * i)], -1).astype("f4")
    man = wrists.Arm(body, flag, hand)
    man.at = np.broadcast_to(np.array([.5, 0, 1.5], "f4")[:, None, None], man.at.shape)
    blade = man.swing(np.concatenate([aim[:1], aim[:-1]]))            # the angles of a decision are reached at the next tick
    for c in range(3):
        body[..., 7 + c] = man.place[c, man.end] + sum(blade[k] * axis[c, man.end] for k, axis in enumerate((man.right, man.up, man.front)))
    body[..., 10:] = np.gradient(body[..., 7:10], 1 / 30, axis=0)
    return body[warm:], flag[warm:], hand, aim[warm:]


@unittest.skipIf(np is None, "NumPy needed")
class Wrists(unittest.TestCase):
    def test_finds_the_angles_that_moved_the_blade(self):
        body, flag, hand, true = skaters()
        roles = np.tile([1, 1, 2, 2, 1, 1, 1, 2, 2, 0], (len(body), 1))
        flag[100, 3, 3] = 1                             # one falls for a moment
        aim, sure, off = wrists.infer(body, flag, hand, roles)
        wrong = np.abs(aim - true)[sure]
        self.assertLess(np.median(wrong), .1)
        self.assertLess(np.quantile(wrong, .99), 1.5)
        self.assertLess(np.nanmedian(off), .001)
        self.assertGreater(sure[20:-10, :9].mean(), .95)
        self.assertFalse(sure[99:102, 3].any() or sure[-3:].any() or sure[:, 9].any() or aim[:, 9].any())

    def test_a_cut_in_the_recording_is_two_games(self):
        body, flag, hand, _ = skaters()
        roles = np.ones((len(body), 10), int)
        both = wrists.infer(body, flag, hand, roles, [0, 90, 240])[0]
        late = wrists.infer(body[90:], flag[90:], hand, roles[90:])[0]
        np.testing.assert_allclose(both[90:], late, atol=1e-3)

    def test_same_stick_as_the_pond(self):
        contact = json.loads((Path(bodies.__file__).parent / "contact.json").read_text(encoding="utf-8"))
        np.testing.assert_allclose(wrists.SPRING, contact["SPRING"])
        for name in ("LEAN", "OFF", "AHEAD", "TOP", "LENGTH", "FLOOR", "LOW", "HIGH"):
            np.testing.assert_allclose(getattr(wrists, name), getattr(bodies, name), err_msg=name)
