"""The habits of the house player, the nasty starts and the test "does he see the others?"."""
from importlib.util import find_spec
from pathlib import Path
import hashlib
import json
import unittest

STUDY = Path(__file__).resolve().parents[1] / "research/weak_spots"
NUMPY, TORCH = find_spec("numpy"), find_spec("torch")


def shift(seconds=5., **men):
    """A made-up shift. men: slot = (x, z, speed x, speed z). Nobody moves by himself, the puck lies at the blade of slot 0"""
    import numpy as np
    from research.brain.exam import Shift
    n, roles = round(30 * seconds) + 1, np.zeros(10, int)
    body, flag, puck = np.zeros((n, 10, 13)), np.zeros((n, 10, 7)), np.zeros((n, 6))
    t = np.arange(n) / 30
    for name, (x, z, vx, vz) in men.items():
        i = int(name[1:])
        roles[i] = 3 if i % 5 == 4 else 1
        body[:, i, 0], body[:, i, 1], body[:, i, 2], body[:, i, 3] = x + vx * t, z + vz * t, vx, vz
        body[:, i, 5], body[:, i, 6] = 1 if i < 5 else -1, 1
        body[:, i, 7], body[:, i, 9] = body[:, i, 0], body[:, i, 1] + (1.5 if i < 5 else -1.5)
        body[:, i, 10], body[:, i, 12] = vx, vz
    puck[:, 0], puck[:, 2], puck[:, 3], puck[:, 5] = body[:, 0, 7], body[:, 0, 9], body[:, 0, 2], body[:, 0, 3]
    s = Shift("", "", 0, puck, body, flag, roles, 0)
    s.hand = (roles > 0) * 1.
    return s


@unittest.skipUnless(NUMPY, "NumPy is not installed")
class WeakSpotsTest(unittest.TestCase):
    def test_free_road(self):
        from research.weak_spots import habits, starts
        fast = shift(p0=(5, 5, 0, 6), p5=(-15, 0, 0, 0), p4=(0, -39, 0, 0), p9=(0, 39, 0, 0))
        asked = [m for m in starts.moments(fast, 0) if m[0] == "go"]
        self.assertEqual([(q, slot, yes) for q, _, slot, yes in asked], [("go", 0, True)])
        slow = shift(p0=(5, 5, 0, 2), p5=(-15, 0, 0, 0), p4=(0, -39, 0, 0), p9=(0, 39, 0, 0))
        self.assertEqual([yes for q, *_, yes in starts.moments(slow, 0) if q == "go"], [False])
        shut = shift(p0=(5, 5, 0, 6), p5=(1, 36, 0, 0), p4=(0, -39, 0, 0), p9=(0, 39, 0, 0))
        self.assertEqual([m for m in starts.moments(shut, 0) if m[0] == "go"], [])
        for s, road in ((fast, True), (shut, False)):       # the same road, seen by the side that leaves it open
            c, _ = habits.habits(s, 1)
            self.assertEqual(c["road"] > 3, road)

    def test_both_sides_and_both_colours_are_the_same_game(self):
        import numpy as np
        from research.weak_spots import habits, starts
        s = shift(p0=(5, 5, 0, 6), p1=(-3, 33, 0, 0), p5=(-15, 0, 1, 0), p6=(0, -10, 0, 0), p4=(0, -39, 0, 0), p9=(0, 39, 0, 0))
        turned = shift(p0=(5, 5, 0, 6))
        other = [5, 6, 7, 8, 9, 0, 1, 2, 3, 4]
        turned.body, turned.flag, turned.roles = s.body[:, other].copy(), s.flag[:, other], s.roles[other]
        turned.body[..., [0, 1, 2, 3, 4, 5, 7, 9, 10, 12]] *= -1
        turned.puck = s.puck * np.array([-1, 1, -1, -1, 1, -1])
        for side in (0, 1):
            self.assertEqual(habits.habits(s, side)[0], habits.habits(turned, 1 - side)[0])
            self.assertEqual([m[:2] + m[3:] for m in starts.moments(s, side)], [m[:2] + m[3:] for m in starts.moments(turned, 1 - side)])

    def test_starts_file(self):
        import numpy as np
        from research.weak_spots import starts
        told = json.loads((STUDY / "results.json").read_text(encoding="utf-8"))["starts"]
        self.assertEqual(hashlib.sha256((STUDY / "starts.json").read_bytes()).hexdigest(), told["sha256"])
        a = starts.load()
        self.assertEqual(len(a["side"]), told["number"])
        self.assertEqual(a["body"].shape[1:], (10, 13))
        self.assertEqual({k for k in starts.FIELDS}, {k for k in a} - {"side", "slot", "question", "lineup", "film"})
        self.assertEqual(set(a["question"]), set(starts.QUESTIONS))
        there = a["roles"] > 0
        self.assertTrue((np.abs(a["body"][there][:, :2]) <= (22.6, 46)).all())
        self.assertEqual(np.abs(a["body"][~there]).max(), 0)
        for lineup, roles, side in zip(a["lineup"], a["roles"], a["side"]):
            k = int(side)
            ours, theirs = (roles[k * 5:k * 5 + 4] > 0).sum(), (roles[5 - k * 5:9 - k * 5] > 0).sum()
            self.assertEqual(lineup, f"{ours}v{theirs}")

    def test_free_roads(self):
        import numpy as np
        from research.brain import exam
        from research.weak_spots import roads, starts
        learn, test = roads.roads(), roads.roads(split="test")
        self.assertEqual((len(learn), len(test)), (61, 23))
        self.assertTrue(all(p.id.startswith("EXAM-") for p in test) and not any(p.id.startswith("EXAM") for p in learn))    # the loop learns from no start called EXAM. corpus.py knows these shifts, so it is no clean test
        self.assertEqual(len(roads.roads(slow=True)), 19)
        shift = lambda p: tuple(p.id.removeprefix("EXAM-").split("-")[1:3])
        self.assertFalse({shift(p) for p in learn} & {shift(p) for p in test})
        self.assertTrue(all(int(shift(p)[1]) > 4 for p in learn + test))        # shifts 1 to 4 of each line-up begin at D01 and D02
        for p in learn[::5] + test[::5]:
            with self.subTest(opening=p.id):
                self.assertEqual((p.b.shape, p.f.shape), ((34, 10, 48), (34, 12)))
                self.assertTrue(np.isfinite(p.b).all() and np.abs(np.diff(p.b[:, :, 4:7], axis=0)).max() < .5)
                s = exam.from_tape(dict(f=np.concatenate([p.f[:1], p.f]), b=np.concatenate([p.b[:1], p.b])), dict(roles=p.roles, start="", goal=0), 0)
                v = starts.View(s, p.focus // 5)
                self.assertTrue((starts.off_line(v.p[-1:], v.net[None], v.x[-1:, v.theirs]) > 2).all())
                self.assertEqual(v.gap[-1].argmin(), p.focus)

    def test_free_roads_of_any_stretch(self):
        import numpy as np
        from research.brain import exam
        from research.weak_spots import roads, starts
        found = 0
        for p in roads.roads()[::6]:
            s = exam.from_tape(dict(f=np.concatenate([p.f[:1], p.f]), b=np.concatenate([p.b[:1], p.b])), dict(roles=p.roles, start="", goal=0), 0)
            marks = roads.begins(s.puck, s.body, s.flag, s.roles)
            for side in (0, 1):
                self.assertEqual([k for q, k, _ in starts.situations(starts.View(s, side)) if q == "go"], np.flatnonzero(marks[:, side]).tolist())
            found += marks.sum()
        self.assertGreater(found, 5)

    def test_how_he_loses_the_puck(self):
        import numpy as np
        from research.brain.exam import Shift
        from research.weak_spots import lost
        n, t = 120, np.arange(120) / 30
        for case, why in (("alone", "alone"), ("a man", "front"), ("a pass", "sent")):
            with self.subTest(case=case):
                puck, body, flag = np.zeros((n, 6)), np.zeros((n, 10, 13)), np.zeros((n, 10, 7))
                roles = np.array([1, 0, 0, 0, 3, 1, 0, 0, 0, 3])
                puck[:, 2] = np.where(t < 2, 3 * t, 6 + (12 if case == "a pass" else 1) * (t - 2))      # he carries it for two seconds with 3 m/s
                puck[:, 5] = np.where(t < 2, 3, 12 if case == "a pass" else 1)
                me = np.where(t < 2, 3 * t - 1, 5 - 3 * (t - 2))                                        # then he turns back and it goes on without him
                him = np.where(t < 3, 6 if case == "a man" else 30, puck[:, 2] + .5)                    # the rival has it from the third second on
                for slot, z, look in ((0, me, 1), (5, him, -1)):
                    body[:, slot, 1], body[:, slot, 5], body[:, slot, 9] = z, look, z + look
                    body[:, slot, 3] = body[:, slot, 12] = np.gradient(z, t)
                body[:, 5, 9] = np.where(t < 3, him - 1 if case != "a man" else 6.5, puck[:, 2])
                body[t >= 3, 5, 3] = puck[t >= 3, 5]
                body[:, 4, 1], body[:, 9, 1] = -39, 39
                ours = lost.carries(Shift("1v1", "", 0, puck, body, flag, roles, 0), 0)
                self.assertEqual([(r["end"], r["why"]) for r in ours], [("lost", why)])

    def test_how_every_possession_ends(self):
        from research.weak_spots import ends
        others = dict(p5=(-15, 0, 0, 0), p4=(0, -39, 0, 0), p9=(0, 39, 0, 0))
        alone = shift(p0=(0, 10, 0, 3), **others)
        (p,) = ends.possessions(alone, 0, [])
        self.assertEqual((p["group"], p["end"], p["unused"], p["second"]), ("alone", "end of the shift", "shot", False))
        (p,) = ends.possessions(alone, 0, [dict(event="shot", actor=0, tick=480)])
        self.assertEqual((p["end"], p["unused"]), ("shot", None))
        wide = shift(p0=(-16, 27, 0, 0), p1=(4, 30, 0, 0), **others)            # the mate stands free in the middle
        (p,) = ends.possessions(wide, 0, [])
        self.assertEqual((p["group"], p["unused"]), ("more men", "pass"))
        self.assertIn("| Best chance not used: a pass | 1 | 0 | 0 | 0 | 1 |", ends.table([p]))
        shut = shift(p0=(-16, 27, 0, 0), p1=(4, 30, 0, 0), **{**others, "p5": (3, 29, 0, 0)})
        self.assertNotEqual(ends.possessions(shut, 0, [])[0]["unused"], "pass")

    def test_only_the_others_change(self):
        import numpy as np
        from research.weak_spots import notice
        films = notice.films()
        self.assertEqual(sum(f["has"] for f in films), len(films) / 2)
        for f in films[::9]:
            me, old = f["slot"], notice.only(f)
            for case in notice.ALL:
                new = notice.change(old, me, case, np.random.default_rng(0))
                if new is None:
                    self.assertIn(case, ("one rival left", "mates gone"))
                    continue
                with self.subTest(film=f["film"], case=case):
                    self.assertTrue(np.array_equal(new["body"][:, me], old["body"][:, me]) and np.array_equal(new["flag"][:, me], old["flag"][:, me]))
                    self.assertEqual(np.array_equal(new["puck"], old["puck"]), case != notice.PUCK)
                    self.assertEqual(any(not np.array_equal(new[k], old[k]) for k in notice.STATE), True)
                    self.assertTrue((np.abs(new["body"][..., :2]) <= (22.6, 46)).all())

    def test_the_mirror_swaps_left_and_right(self):
        import numpy as np
        from research.weak_spots import notice
        f = notice.only(notice.films()[0]) | {}
        me, rival = 0, 5
        f["roles"][:] = [1, 0, 0, 0, 3, 1, 0, 0, 0, 3]
        f["body"][:, me, :6], f["body"][:, rival, :6] = (2, 3, 0, 1, 0, 1), (5, 8, 1, 0, 0, -1)
        f["body"][:, rival, [7, 9]] = 5, 6.5
        new = notice.change(f, me, "rivals on the other side")
        np.testing.assert_allclose(new["body"][-1, rival, [0, 1, 2, 3, 5, 7, 9]], [-1, 8, -1, 0, -1, -1, 6.5], atol=1e-5)

    def test_who_reacts_passes_and_who_does_not_fails(self):
        import numpy as np
        from research.weak_spots import notice
        films = notice.films()[::4]

        def blind(some):
            return np.stack([np.repeat(f["puck"][None, notice.LAG:, :1] > 0, 8, -1) for f in some], 1).astype(float)

        def nervous(some):                       # every step of anybody changes his keys
            return np.stack([np.repeat((f["body"][None, notice.LAG:, 5:9, 0].sum(-1, keepdims=True) * 1000).round(), 8, -1) for f in some], 1)

        def sees(some):
            return np.stack([np.repeat((np.linalg.norm(f["body"][None, notice.LAG:, 5:9, :2], axis=-1).max(-1, keepdims=True) / 8).round(), 8, -1) for f in some], 1)
        house = notice.measure(sees, films)
        for player, passes in ((blind, False), (nervous, False), (sees, True)):
            ok, line = notice.verdict(notice.measure(player, films), house)
            self.assertEqual(ok, passes, line)

    def test_page(self):
        text = " ".join((STUDY / "README.md").read_text(encoding="utf-8").replace("**", "").split())
        r = json.loads((STUDY / "results.json").read_text(encoding="utf-8"))
        from research.weak_spots import run
        for part in run.rows_of_the_page(r):
            with self.subTest(text=part):
                self.assertIn(part, text)


@unittest.skipUnless(NUMPY and TORCH, "PyTorch is not installed")
class NoticeTest(unittest.TestCase):
    def test_a_brain_that_knows_nothing_does_not_pass(self):
        import torch
        from research.brain import net
        from research.weak_spots import notice
        torch.manual_seed(0)
        brain, films = net.Brain(**net.SHAPES["small"]).eval(), notice.films()[::9]
        ok, line, table = notice.check(brain, films)
        self.assertFalse(ok, line)
        with torch.no_grad():                    # the same brain asked one film at a time, as a line in the game
            from research.brain.player import Player
            one = notice.of_line(lambda: Player(brain, heat=0, fine=False))(films[:2])
            many = notice.of_brain(brain, heat=0)(films[:2])
        self.assertTrue((one[0] == many[0]).all())


if __name__ == "__main__":
    unittest.main()
