"""Distinguish a safe second, an actual takeaway and a touch that did not last."""

import unittest
from research.duel.follow import follow


def after(ours=(), theirs=(), duration=100, held=False):
    tag = dict(tick=50, beaten=True, separated=True, held=held)
    return list(follow([tag], ours, [(21, 50), *theirs], 50 + duration))[0]


class Follow(unittest.TestCase):
    def test_two_spells_deny_a_return_without_a_clean_steal(self):
        h = after([(50, 91), (102, 146)])
        self.assertTrue(h["broken"] and h["denied"])
        self.assertEqual(h["ourTicks"], 85)
        self.assertEqual(h["run"], 44)
        self.assertFalse(h["recovery"])

    def test_return_ends_credit(self):
        h = after([(50, 85), (93, 149)], [(91, 93)])
        self.assertEqual(h["back"], 41)
        self.assertEqual(h["ourTicks"], 35)
        self.assertFalse(h["denied"] or h["broken"] or h["recovery"])
        h = after([(51, 101)], [(149, 150)], held=True)
        self.assertTrue(h["recovery"])
        self.assertFalse(h["denied"])

    def test_censored_goal_never_earns_a_stop(self):
        self.assertFalse(after(duration=99)["denied"])
        self.assertTrue(after()["denied"])
        self.assertFalse(after()["broken"])

    def test_bad_ownership_cannot_hide_a_return(self):
        with self.assertRaises(ValueError):
            after([(49, 51)])
        with self.assertRaises(ValueError):
            after([(50, 100)])
        with self.assertRaises(ValueError):
            after([(50, 53)], [(52, 54)])
