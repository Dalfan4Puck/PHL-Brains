"""The situations that the brain starts from: the same cut as in our matches, the rules of the mirror, and what is what."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import numpy as np
    from research.brain import starts as lib
except ImportError:
    np = None
try:
    import torch
    from research.brain import see
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]


def scene(n, seed=0):
    """Made up play: everybody glides over the ice, the puck too."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)[:, None] / 30
    puck, body, flag = np.zeros((n, 6), "f4"), np.zeros((n, 10, 13), "f4"), rng.integers(-1, 2, (n, 10, 7))
    puck[:, 3:6] = rng.uniform(-1.5, 1.5, 3) * [1, 0, 1]
    puck[:, :3] = rng.uniform(-8, 8, 3) * [1, 0, 1] + puck[:, 3:6] * t
    for j in range(10):
        body[:, j, 2:4] = rng.uniform(-1.5, 1.5, 2)
        body[:, j, :2] = rng.uniform(-12, 12, 2) + body[:, j, 2:4] * t
        turn = rng.uniform(-np.pi, np.pi)
        body[:, j, 4:6], body[:, j, 6] = (np.sin(turn), np.cos(turn)), rng.random()
        body[:, j, 7:10] = np.c_[body[:, j, 0] + np.sin(turn), np.full(n, .05), body[:, j, 1] + np.cos(turn)]
        body[:, j, 10:13] = body[:, j, [2, 6, 3]] * [1, 0, 1]
    return puck, body, flag


def still(n=60, **places):
    """Everybody far away, except for the players named: slot = (x, z, vx, vz, blade x, blade z)."""
    puck, body = np.zeros((n, 6), "f4"), np.zeros((n, 10, 13), "f4")
    body[:, :, 0], body[:, :, 5], body[:, :, 7] = 40, 1, 40
    body[:, [4, 9], 0], body[:, 4, 1], body[:, 9, 1] = 0, -39, 39
    body[:, [4, 9], 7], body[:, 4, 9], body[:, 9, 9] = 0, -38, 38
    t = np.arange(n) / 30
    for slot, (x, z, vx, vz, bx, bz) in places.items():
        j = int(slot[1:])
        body[:, j, :4] = np.c_[x + vx * t, z + vz * t, np.full(n, vx), np.full(n, vz)]
        body[:, j, 7], body[:, j, 9] = bx + vx * t, bz + vz * t
    return puck, body


@unittest.skipUnless(np, "NumPy is not installed")
class CutTests(unittest.TestCase):
    @unittest.skipUnless(torch, "PyTorch is not installed")
    def test_same_men_as_in_our_matches(self):
        from phl_brains.ctu.openings import Opening, adapt
        with np.load(ROOT / "phl_brains/ctu/openings.npz", allow_pickle=False) as f:
            d = dict(f)
        for j in range(len(d["focus"])):
            p = Opening("D01", "rush", int(d["focus"][j]), d["f"][j], d["b"][j], d["roles"][j], d["spin"][j])
            for line in ("1v0", "1v1", "2v1", "1v3", "4v1", "3v4", "4v3"):
                want = adapt(p, line + "-g")
                f, b = p.f[-1], np.stack((p.b[-1], p.b[-4]))
                (body, flag, hand), puck = see.compact(b), f[None, 4:10]
                s = dict(puck=puck, body=body[:1], flag=flag[:1], hand=hand[:1], roles=p.roles[None], puck3=p.f[-4][None, 4:10], body3=body[1:], flag3=flag[1:])
                order, focus = lib.nearest(puck, s["body"], np.array([p.focus])), p.focus
                if line == "1v0" and focus > 4:
                    s, order = lib.turned(s), order[:, np.r_[5:10, 0:5]]
                got = lib.cut(s, *lib.lineup(line), order)
                body, flag, hand = see.compact(np.stack((want.b[-1], want.b[-4])))
                for a, b in ((got["roles"][0], want.roles), (got["hand"][0], hand[0]), (got["puck"][0], want.f[-1, 4:10]), (got["body"][0], body[0]),
                             (got["body3"][0], body[1]), (got["flag"][0], flag[0]), (got["flag3"][0], flag[1])):
                    np.testing.assert_allclose(a, b, atol=1e-4, err_msg=f"{j} {line}")

    @unittest.skipUnless(torch, "PyTorch is not installed")
    def test_turned_and_mirrored(self):
        puck, body, flag = scene(40, 3)
        now, past = np.arange(10, 40), np.arange(7, 37)
        hand = np.random.default_rng(0).choice([-1., 1.], 10)
        s = dict(puck=puck[now], body=body[now], flag=flag[now].astype("f4"), hand=np.tile(hand, (30, 1)), roles=np.tile(lib.ROLES, (30, 1)),
                 puck3=puck[past], body3=body[past], flag3=flag[past].astype("f4"))

        def look(s):
            t = {k: torch.as_tensor(np.asarray(s[k], "f4")) for k in ("puck", "body", "flag", "hand", "body3", "flag3")}
            return see.look(t["puck"], t["body"], t["flag"], t["hand"], torch.as_tensor(s["roles"]), t["body3"], t["flag3"], 0., 30.).numpy()

        seen = look(s)
        np.testing.assert_allclose(look(lib.turned(s)), seen[:, ::-1], atol=1e-3)
        from phl_brains import FIELDS
        # in the mirror right is left: these numbers change their sign, all others stay
        flips = np.array([k.endswith((".right", ".vr", "_right", ".stick_right")) or k in ("vr", "hand", "x") for k in FIELDS[:152]])
        flips[FIELDS.index("attack_right")] = True
        np.testing.assert_allclose(look(lib.mirrored(s)), seen * np.where(flips, -1, 1), atol=1e-3)
        for change in (lib.turned, lib.mirrored):
            twice = change(change(s))
            for k, v in s.items():
                np.testing.assert_allclose(twice[k], v, atol=1e-6)


@unittest.skipUnless(np, "NumPy is not installed")
class KindTests(unittest.TestCase):
    def main(self, puck, body, at=40):
        fits, side, play, who = lib.situations(puck, body)
        return lib.KINDS[lib.main_kind(fits)[at]], side[at], play[at], who[at]

    def test_loose_pucks_by_place(self):
        for (x, z), want in (((0, 5), "loose open"), ((21.5, 5), "loose boards"), ((18, 42), "loose corner"), ((0, 43), "loose behind"), ((2, 35), "loose front")):
            puck, body = still(p0=(x - 6, z - 6, 0, 0, x - 5, z - 5))
            puck[:, 0], puck[:, 2] = x, z
            self.assertEqual(self.main(puck, body)[0], want)

    def test_with_the_puck(self):
        t = np.arange(60) / 30
        # alone, one man back, a man at his side in his own half
        for start, others, want in ((0, {}, "breakaway"), (0, dict(p5=(1, 35, 0, 0, 1, 34)), "rush"), (-22, dict(p5=(3, -20, 0, 6, 1.6, -20.5)), "pressure")):
            puck, body = still(p0=(0, start, 0, 6, 0, start + 1), **others)
            puck[:, 2], puck[:, 5] = start + 1.2 + 6 * t, 6
            kind, side, play, who = self.main(puck, body)
            self.assertEqual((kind, side, who), (want, 1, 0), want)
            self.assertTrue(play[0])
            self.assertEqual(play[4], bool(others))

    def test_pass_and_battle(self):
        t = np.arange(60) / 30
        puck, body = still(p0=(-10, 0, 0, 0, -9, 0), p1=(10, 0, 0, 0, 9, 0))
        puck[:, 0] = np.clip(-9 + 12 * (t - .3), -9, 9)
        puck[:, 3] = 12 * (abs(puck[:, 0]) < 9)
        self.assertEqual(self.main(puck, body, 30)[0], "pass")
        puck, body = still(p0=(-2, 0, 0, 0, -.5, 0), p5=(2, 0, 0, 0, .6, 0))
        self.assertEqual(self.main(puck, body)[0], "battle")


@unittest.skipUnless(np, "NumPy is not installed")
class StartTests(unittest.TestCase):
    def test_from_games_to_starts(self):
        """Two made up games: one to learn from, one for exams."""
        def game(name):
            puck, body, flag = scene(600, int(name[1:]))
            return SimpleNamespace(puck=puck, body=body, flag=flag, hand=np.where(np.arange(10) % 3, 1, -1)[None], start=np.array([0, 600]),
                                   stretches=lambda: [slice(0, 600)])

        with tempfile.TemporaryDirectory() as folder, patch("research.replays.load", game):
            lib.build(folder, games=(1, 85), quiet=True)
            for line, there in (("1v0", (1, 0)), ("4v1", (4, 1)), ("1v4", (1, 4)), ("3v2", (3, 2)), ("5v5", (4, 4)), ("4v4", (4, 4)), ("2v1-g", (2, 1))):
                a, b = (lib.starts(line, 64, seed=5, folder=folder) for _ in range(2))
                for k in a:
                    np.testing.assert_array_equal(a[k], b[k])
                self.assertEqual({k: v.shape for k, v in a.items() if v.ndim > 1},
                                 dict(puck=(64, 6), body=(64, 10, 13), flag=(64, 10, 7), hand=(64, 10), roles=(64, 10), puck3=(64, 6), body3=(64, 10, 13), flag3=(64, 10, 7)))
                self.assertEqual(set(a["game"]), {1})
                self.assertEqual(set(lib.starts(line, 8, split="exam", folder=folder)["game"]), {85})
                on = a["roles"] > 0
                self.assertTrue((on[:, :4].sum(1) == there[0]).all() and (on[:, 5:9].sum(1) == there[1]).all() and on[:, 9].all())
                self.assertTrue((on[:, 4] == bool(there[1])).all())
                for k in ("body", "body3", "flag", "flag3", "hand"):
                    self.assertFalse(np.asarray(a[k])[~on].any())
                # three decisions lie between the two pictures
                np.testing.assert_allclose((a["puck"] - a["puck3"])[:, [0, 2]], .1 * a["puck"][:, [3, 5]], atol=6e-3)
            with self.assertRaises(ValueError):
                lib.starts("0v2", 4, folder=folder)
            with self.assertRaises(ValueError):
                lib.starts("1v1", 4, kind="dance", folder=folder)
            lib.library.cache_clear()

    def test_closed_games_are_never_read(self):
        self.assertEqual((min(lib.LEARN), max(lib.LEARN), len(lib.LEARN)), (1, 104, 99))
        self.assertFalse(set(lib.LEARN) & set(lib.EXAM))
        self.assertEqual(lib.EXAM, (85, 86, 87, 88, 89))


if __name__ == "__main__":
    unittest.main()
