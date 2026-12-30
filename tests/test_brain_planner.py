"""CODEX's planner Read at the puck, in the loop: who plays, what becomes a lesson, and what a night says about it. His nine files are not needed here."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as Some
import unittest
from unittest import mock

try:
    import numpy as np
    import torch
except ImportError:
    torch = None

NIGHT = ["--part", "play", "--seconds", "1", "--shifts", "4", "--turn", "0", "--games", "1"]


class Hand:
    """Stands in for his files: he always gives the same order, and from the tenth to the fifteenth he is in a swing."""
    order = [1, 1, 0, 0, 0, 0, 25, -60]

    def __init__(self, folder=None):
        self.pupil, self.events = Some(base=Some()), []
        self.reset()

    def reset(self):
        self.plan, self.k, self.idle, self.n = None, 0, 0, 0

    def step(self, obs, mask):
        self.n, self.k = self.n + 1, self.k + (self.plan is not None)
        self.plan = "a shot" if 10 <= self.n < 16 else None
        if self.n == 10:
            self.events.append("begins")
        return np.where(mask[:, None] > 0, self.order, 0).astype("f4")


@unittest.skipUnless(torch, "needs PyTorch")
class ThePlanner(unittest.TestCase):
    def paper(self):
        """A game of paper with a stand-in for Read, who always has the first man of a side."""
        from contextlib import ExitStack
        from tests import test_brain_apprentice as base
        both = ExitStack()
        both.enter_context(base.TheApprentice.paper(self))
        for what, new in (("arm", Hand), ("verify", lambda folder, **_: folder), ("select", lambda obs, roles, *_: int(np.flatnonzero(roles)[0]))):
            both.enter_context(mock.patch(f"research.response.team.{what}", new))
        both.enter_context(mock.patch("research.brain.planner.weights", lambda folder=None: folder))
        return both

    def night(self, d):
        from research.brain import net
        place = Path(d) / "night"
        for name in ("rounds", "shifts", "advice"):
            (place / name).mkdir(parents=True)
        net.save(net.Brain(d=32, layers=1, heads=2, wide=2, cells=16), place / "newest.npz")
        return place

    def test_he_plays_at_the_puck_and_his_orders_are_the_words(self):
        from research.brain import apprentice as a, helper, tonight
        with tempfile.TemporaryDirectory() as d, self.paper(), redirect_stdout(StringIO()) as said, mock.patch.object(helper, "Helping", side_effect=AssertionError("the teacher helps too")):
            place = self.night(d)
            self.assertEqual(a.main(["--folder", str(place), "--hands", "read", *NIGHT]), 0, said.getvalue())
            rows = [tonight.read(place / "shifts" / f"{k:04d}.json") for k in range(1, 5)]
            shelf = a.Shelf(dict(advice=[place / "advice"]), out=["loose", "roads"])
            shelf.look()
            files = [dict(np.load(place / "advice" / f"{k:04d}.npz", allow_pickle=False)) for k in range(1, 5)]
        self.assertEqual(len(shelf.parts["advice"]), 4, said.getvalue())
        for r, z, s in zip(rows, files, shelf.parts["advice"]):
            self.assertEqual((r["hands"], r["helped"], r["given"]), ("read", False, [0, 0]))
            sides = [k for k in (0, 1) if r["ours"] in (a.PLACES[k], "both")]
            n, his, j = len(z["puck"]), z["gave"] >= 4, [int(np.flatnonzero(z["roles"][5 * k:5 * k + 4])[0]) for k in sides]
            self.assertEqual((r["read"]["decisions"], r["read"]["his"], int(his.sum())), (n * len(sides),) * 3)
            for k, seat in zip(sides, j):
                np.testing.assert_allclose(z["played"][:, k, seat], [Hand.order] * n, atol=1e-4)
                self.assertEqual(np.flatnonzero(z["gave"][:, k, seat] == 5).tolist(), list(range(9, 16)))
                np.testing.assert_allclose(s["controls"][:, k, seat, 5:], [Hand.order[5:]] * n, atol=1e-4)
                np.testing.assert_array_equal(s["controls"][:, k, seat, :5], z["controls"][:, k, seat, :5])
                np.testing.assert_array_equal(s["read_keys"][:, k, seat] > 0, z["mask"][:, k, seat])
                from research.brain import stale
                roads = stale.roads(s["puck"], s["body"], s["flag"], s["roles"])
                omit = set(np.flatnonzero(roads[:, k, seat])) | set(range(9, 16))
                self.assertEqual(set(np.flatnonzero(~s["mask"][:, k, seat])), omit)
            self.assertTrue(s["not_ours"][his].all())
            self.assertFalse(s.get("shown"))
        self.assertIn("Read had one of our men in 100%", "\n".join(a.table(rows, "round 1,")))

    def test_feet_are_targets_and_played_feet_are_context(self):
        from research.brain import apprentice as a, learn, net
        with tempfile.TemporaryDirectory() as d, self.paper(), redirect_stdout(StringIO()):
            place = self.night(d)
            self.assertEqual(a.main(["--folder", str(place), "--hands", "read", *NIGHT]), 0)
            shelf = a.Shelf(dict(advice=[place / "advice"]), out=["loose", "roads"])
            shelf.look()
            for flip in (0., 1.):
                x = shelf.batch("advice", 2, 20, mirror=flip)
                changed = (x.context[..., 0] != x.tokens[..., 0]) & x.mask
                self.assertTrue(changed.any())
                self.assertTrue(torch.equal(x.context[..., 1:], x.tokens[..., 1:]))
                self.assertTrue(torch.equal(x.tokens, net.encode(x.controls)))
                # Only the recorded, mirrored keys may condition the observed wrist.
                foot = torch.tensor(Hand.order, dtype=torch.float32)
                if flip:
                    foot *= net.mirror(torch.ones_like(x.obs[0, 0, 0]), torch.ones(8))[1]
                self.assertTrue((x.context[..., 0][changed] == net.encode(foot)[0]).all())
                brain = net.Brain(d=32, layers=1, heads=2, wide=2, cells=16)
                with mock.patch.object(brain, "scores", wraps=brain.scores) as score:
                    loss, parts = learn.loss(brain, x)
                    self.assertTrue(torch.equal(score.call_args.args[1], x.context[x.mask]))
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                x.valid_feet[:] = False
                _, parts = learn.loss(brain, x)
                self.assertEqual(parts["feet"].item(), 0.)
                self.assertGreater(parts["yaw"].item(), 0.)

    def test_clear_lanes_do_not_reinforce_played_feet_or_wrist(self):
        from research.brain import apprentice as a
        with tempfile.TemporaryDirectory() as d, self.paper(), redirect_stdout(StringIO()):
            place = self.night(d)
            self.assertEqual(a.main(["--folder", str(place), "--hands", "read", *NIGHT]), 0)
            shelf = a.Shelf(dict(advice=[place / "advice"]), out=["roads"])
            with np.load(place / "advice" / "0001.npz", allow_pickle=False) as z:
                free = np.zeros_like(z["mask"])
                free[1:6] = True
            with mock.patch("research.brain.stale.roads", return_value=free):
                shelf.look()
            self.assertTrue(shelf.parts["advice"])
            for s in shelf.parts["advice"]:
                self.assertFalse(s["mask"][free].any())
                self.assertTrue(s["not_ours"][free].all())

    def test_without_the_switch_nothing_is_different(self):
        from research.brain import apprentice as a, tonight
        with tempfile.TemporaryDirectory() as d, self.paper(), redirect_stdout(StringIO()) as said, mock.patch("research.response.team.Team", side_effect=AssertionError("he plays")):
            place = self.night(d)
            self.assertEqual(a.main(["--folder", str(place), *NIGHT]), 0, said.getvalue())
            rows = [tonight.read(place / "shifts" / f"{k:04d}.json") for k in range(1, 5)]
        self.assertEqual([("hands" in r, "read" in r, r["helped"]) for r in rows], [(False, False, a.helped(k)) for k in range(4)])

    def test_the_exam_with_him_and_the_same_file_alone(self):
        from research.brain import apprentice as a, exam
        with tempfile.TemporaryDirectory() as d, self.paper(), redirect_stdout(StringIO()):
            place, given = self.night(d), {}
            for way in ("read", "blind"):
                self.assertEqual(exam.play(place / way, place / "newest.npz", [("2v2", "D01", 1)], seconds=1, way=way), 1)
                with np.load(next((place / way).glob("*/tape.npz"))) as z:
                    given[way] = z["commands"][:, 5:9, :8]
            marks = exam.marks(place / "read")
        self.assertEqual((marks[0]["way"]["name"], marks[0]["way"]["hands"]), ("read", "read"))
        np.testing.assert_allclose(given["read"][:, 0], [Hand.order] * 30, atol=1e-4)
        self.assertFalse(np.allclose(given["blind"][:, 0], [Hand.order] * 30, atol=1))
        for line, way in ((["--hands", "read"], "read"), ([], "blind")):
            with mock.patch.object(exam, "play", return_value=28) as play, tempfile.TemporaryDirectory() as d:
                a.main(["--folder", d, "--part", "exam", "--turn", "0", "--games", "2", *line])
            self.assertEqual(play.call_args.kwargs["way"], way)

    def test_the_way_of_the_night_is_his_too(self):
        from research.brain import net
        from research.brain.player import factory
        with tempfile.TemporaryDirectory() as d, self.paper():
            net.save(net.Brain(d=32, layers=1, heads=2, wide=2, cells=16), Path(d) / "brain.npz")
            make = factory(Path(d) / "brain.npz", "read", style=7, seed=5, numb=False, hide=True, heat=[1, 0, 0, 0])
            one, two = make(), make()
            self.assertRaises(AttributeError, factory(Path(d) / "brain.npz", "read", wings=2))
        self.assertIsNot(one, two)
        self.assertEqual((one.actor.style, one.actor.seed, one.actor.numb, one.actor.hide, one.actor.heat), (7, 5, False, True, [1, 0, 0, 0]))
        self.assertIsNone(one.actor.hands)                      # no shooter beside him

    def test_which_shots_of_his_are_words(self):
        from research.brain import swing
        from research.brain.stale import NET
        T, seat = 200, (slice(None), 1, 2)                      # a blue man, his goal lies at the red end
        gave = np.zeros((T, 2, 4), "i1")
        gave[10:190, 1, 2] = swing.READ
        for a in (40, 80, 120, 160):
            gave[a:a + 8, 1, 2] = swing.AIMS
        s = dict(puck=np.zeros((T, 6)), controls=np.zeros((T, 2, 4, 8)), played=np.zeros((T, 2, 4, 8)), mask=np.ones((T, 2, 4), bool))
        s["mask"][:, 1, 2] = False                              # his stick never did what the teacher said
        s["played"][:, 1, 2, 7] = 10. * (np.arange(T) % 12)
        s["puck"][:, 2] = -(NET - 20)
        s["puck"][85:95, 2] = -(NET - 14)
        shots = [dict(kind="shot", slot=7, sample=t, left=t) for t in (47, 88)] + [dict(kind="pass", slot=7, sample=140, left=128), dict(kind="shot", slot=1, sample=60, left=60)]
        busy = np.zeros((T, 2, 4), "i1")
        with mock.patch.object(swing, "sent", return_value=shots):
            swing.learned(s, gave, busy)
        no = set(range(10)) | set(range(190, T)) | set(range(79, 91)) | set(range(120, 128)) | set(range(160, 168))         # near, a pass with no shot in it, nothing
        self.assertEqual(set(np.flatnonzero(~s["mask"][seat]).tolist()), no)
        np.testing.assert_array_equal(s["controls"][10:190, 1, 2, 5:], s["played"][10:190, 1, 2, 5:])
        self.assertFalse(s["controls"][10:190, 1, 2, :5].any())
        self.assertTrue((s["read_keys"][10:190, 1, 2] == -1).all())
        self.assertEqual(np.flatnonzero(busy[seat] == 16).tolist(), list(range(38, 50)))
        self.assertEqual(swing.taught(s, busy), [(47, 1, 2, 6)])
        self.assertTrue(s["mask"][:, 0].all() and not s["controls"][:, 0].any())

    def test_a_pass_left_when_the_man_lost_the_puck(self):
        from research.brain import exam, swing
        events = [dict(kind="carry", sample=5, end=20, slot=1), dict(kind="carry", sample=30, end=40, slot=1), dict(kind="pass", sample=55, slot=1, to=2), dict(kind="shot", sample=70, slot=2)]
        s = {k: None for k in ("puck", "body", "flag", "roles")}
        with mock.patch.object(exam, "count", return_value=(None, events)):
            self.assertEqual([(e["kind"], e["left"]) for e in swing.sent(s)], [("pass", 40), ("shot", 70)])

    def test_does_he_learn_from_him(self):
        from research.brain import planner
        far, near = (dict(decisions=100, his=50, began=1, shots=1, targets=0, passes=0, keys=k, stick=s) for k, s in ((10, 2000), (40, 500)))
        self.assertEqual((planner.near([far]), planner.near([near])), ("20% and 40 degrees", "80% and 10 degrees"))
        self.assertIn("in 50% of 200 decisions and began 2 shots", planner.line([far, near]))


@unittest.skipUnless(torch, "needs PyTorch")
class HisFiles(unittest.TestCase):
    def test_the_list_is_the_one_of_codex(self):
        from research import response
        from research.brain import planner
        self.assertEqual({n: sha for files in planner.FILES.values() for n, (_, sha) in files.items()}, response.CHECKSUMS | response.RECOVERY | response.JOINT | response.RELEASE)

    def test_a_missing_file_is_fetched_and_a_wrong_one_stops_the_start(self):
        from research.brain import apprentice as a, planner
        body, asked = b"a file", []
        files = {"read-1": {"one.npz": (len(body), sha256(body).hexdigest())}}

        class Answer(StringIO):
            read = lambda self, n: body

        with tempfile.TemporaryDirectory() as d, mock.patch.object(planner, "FILES", files), mock.patch("research.response.verify", lambda folder, **_: folder), \
                mock.patch("examples.drive.duels.urlopen", lambda url, timeout: asked.append(url) or Answer()):
            folder = Path(d) / "response"
            self.assertEqual(planner.weights(folder), folder)
            self.assertEqual(asked, [f"{planner.BASE}read-1/one.npz"])
            planner.weights(folder)
            self.assertEqual(len(asked), 1)                     # it is there
            (folder / "one.npz").write_bytes(b"other!")
            self.assertRaises(ValueError, planner.weights, folder)
            with mock.patch.object(planner, "weights", side_effect=ValueError("wrong")), mock.patch.object(a, "together", side_effect=AssertionError("it starts")):
                self.assertRaisesRegex(SystemExit, "I DO NOT START", a.main, ["--folder", str(Path(d) / "night"), "--hands", "read"])


if __name__ == "__main__":
    unittest.main()
