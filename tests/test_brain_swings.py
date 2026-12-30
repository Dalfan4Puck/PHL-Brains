"""Training demonstrations at the ordinary teamplay boundary. No game or CUDA."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Record
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import torch
except ImportError:
    torch = None


class Student:
    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1
        self.seen = []

    def step(self, obs, roles):
        self.seen.append((obs.copy(), roles.copy()))
        u = np.zeros((4, 8), "f")
        u[roles > 0, 0] = -1
        return u


class Host:
    """Like the house, clears release just before the hook sees its last command."""
    def __init__(self, events):
        self.events = events
        self.skating = Record(benches=(Record(), Record()), plan=np.zeros((10, 14), "f"))

    def step(self, frame):
        t = int(frame.f[0])
        u = np.zeros((10, 12), "f")
        u[:, 6] = 30
        self.skating.plan.fill(0)
        for b in self.skating.benches:
            b.tick = t + 1
            b.release = None
        for start, seat, kind in self.events:
            age = t - start
            if 0 <= age < 12:
                b = self.skating.benches[seat // 5]
                self.skating.plan[seat, 10] = kind
                b.sent, b.swung = start, (start if kind == 6 else -1)
                if age < 11:
                    b.release = Record(actor=seat, receiver=-1 if kind == 6 else 1, controls=[None] * 12)
                u[seat, :8] = [1, 0, 1, 0, 0, 2, 43 + age, 4 * age - 20]
        return u


@unittest.skipUnless(torch, "needs NumPy and PyTorch")
class TeacherSwings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from phl_brains.ctu import openings
        cls.play = openings.schedule(["D03"], "2v2-g")[0]
        cls.one = openings.schedule(["D03"], "2v1-g")[0]
        cls.duel = openings.schedule(["D03"], "1v1-g")[0]

    def roll(self, events=((0, 0, 2), (3, 5, 6)), n=18, *, both=True, guided=True, play=None, miss=None):
        from research.brain import house, swings
        from research.teamplay import Shift
        play = play or self.play
        students = (Student(), Student() if both else None)
        demo = swings.Lesson(play, n, students, guided)
        ear = house.Ear(Host(events), demo.hear)
        hook = Shift(play, n, *demo.players)
        tape = dict(b=np.repeat(play.b[-1:], n, 0), f=np.repeat(play.f[-1:], n, 0),
                    commands=np.zeros((n, 10, 12), "f"), extra=np.zeros((n, 10, 12), "f"))
        for t in range(n):
            tape["f"][t, 0] = t
            if t:
                tape["extra"][t, :, :2] = tape["commands"][t - 1, :, 6:8]
            frame = Record(f=tape["f"][t], b=tape["b"][t])
            commands = ear.step(frame)
            packets = {i: np.full((3, 3), 77., "f") for i in (0, 4, 5, 9)}
            tape["commands"][t], path = hook.step(frame, commands, packets)
            self.assertEqual(set(path), {4, 9} if both else {4, 5, 9})
        if miss:
            tape["extra"][miss] += 6
        sheet = house.sheet(tape, play, np.stack(ear.orders), np.stack(ear.busy), duration=n)
        sheet["ours"] = hook.mask[house.SEATS]
        facts, labels = demo.review(sheet)
        facts.update(start=play.id, link=[])
        return Record(s=sheet, facts=facts, labels=labels, students=students, demo=demo)

    def test_first_to_twelfth_row_both_sides_then_immediate_handback(self):
        from research.teamplay import observe
        q = self.roll()
        for side, start, name in [(0, 0, "passes"), (1, 3, "shots")]:
            row = q.s["played"][:, side]
            self.assertEqual(q.students[side].resets, 1)
            self.assertEqual(len(q.students[side].seen), 18)
            expected, roles = observe(self.play.b[-1], self.play.b[-4], self.play.f[-1, 4:10], self.play.roles, side, 0, 18)
            np.testing.assert_array_equal(q.students[side].seen[0][0], expected)
            np.testing.assert_array_equal(q.students[side].seen[0][1], roles)
            np.testing.assert_array_equal(q.labels["demo"][start:start + 12, side, 0], np.arange(1, 13))
            np.testing.assert_array_equal(row[start:start + 12, 0, 6], 43 + np.arange(12))
            self.assertTrue((row[start + 12:, 0, 0] == -1).all())
            self.assertTrue((row[:start, 0, 0] == -1).all())
            self.assertTrue((row[:, 1, 0] == -1).all())
            self.assertEqual(q.facts["swings"][name], dict(starts=1, room=1, whole=1, valid=1, decisions=12, usable=12))
        self.assertEqual(np.count_nonzero(q.labels["demo"]), 24)
        self.assertTrue(q.s["mask"][q.labels["demo"] > 0].all())
        q.s["played"][0, 0, 0, 7] += 1
        with self.assertRaisesRegex(ValueError, "rink"):
            q.demo.review(q.s)

    def test_no_takeover_from_a_busy_flag_or_in_the_middle_of_a_swing(self):
        from research.brain import swings
        lesson = swings.Lesson(self.play, 30, (Student(), None), True)
        host = Host([(0, 0, 2), (12, 0, 6)])
        for t in range(24):
            u = host.step(Record(f=[t]))
            if t == 0:
                host.skating.benches[0].release.actor = 1
            if t == 17:
                host.skating.plan[0, 10] = 0
            lesson.hear(t, host.skating, u)
        np.testing.assert_array_equal(np.nonzero(lesson.phase[:, 0, 0])[0], np.arange(12, 17))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            lesson.hear(23, host.skating, u)

    def test_only_the_releasing_seat_and_no_silent_repair_of_illegal_proposals(self):
        q = self.roll(events=((0, 1, 6), (12, 1, 6)), n=25)
        np.testing.assert_array_equal(q.labels["demo"][:24, 0, 1], np.tile(np.arange(1, 13), 2))
        self.assertTrue((q.s["played"][:, 0, 0, 0] == -1).all())
        self.assertEqual(q.s["played"][24, 0, 1, 0], -1)
        from research.brain import swings
        student, host = Student(), Host([(0, 0, 6)])
        lesson = swings.Lesson(self.play, 30, (student, None), True)
        lesson.players[0].reset()
        u = host.step(Record(f=[0]))
        lesson.hear(0, host.skating, u)
        bad = np.zeros((4, 8), "f")
        bad[0, 1] = 5
        with patch.object(student, "step", return_value=bad), self.assertRaisesRegex(ValueError, "Illegal"):
            lesson.players[0].step(np.zeros((4, 152)), self.play.roles[:4])

    def test_a_short_shift_and_a_lost_mask_are_not_whole_lessons(self):
        q = self.roll(n=13, miss=(2, 0, 0))
        counts = q.facts["swings"]
        self.assertEqual(counts["passes"], dict(starts=1, room=1, whole=1, valid=0, decisions=12, usable=2))
        self.assertEqual(counts["shots"], dict(starts=1, room=0, whole=0, valid=0, decisions=10, usable=10))
        self.assertFalse(q.s["mask"][2:12, 0, 0].any())
        self.assertTrue(q.s["mask"][12, 0, 0])
        self.assertEqual(q.s["mask"].shape[0], 13)

    def test_link_opponents_and_ordinary_shifts_are_never_taken_over(self):
        q = self.roll(play=self.one)
        self.assertIs(q.demo.players[1], q.students[1])
        self.assertEqual(q.facts["swings"]["shots"]["starts"], 0)
        self.assertFalse(q.labels["demo"][:, 1].any())
        self.assertTrue((q.s["played"][:, 1, 0, 0] == -1).all())
        q = self.roll(play=self.duel)
        self.assertTrue(q.facts["scheduled"])
        self.assertFalse(q.facts["guided"])
        self.assertNotIn("demo", q.labels)
        self.assertEqual(q.demo.players, q.students)
        q = self.roll(both=False)
        self.assertFalse(q.labels["demo"][:, 1].any())
        self.assertEqual(q.facts["swings"]["seats"], 2)
        q = self.roll(guided=False)
        self.assertEqual(q.demo.players, q.students)
        self.assertNotIn("demo", q.labels)
        self.assertFalse(q.facts["guided"])
        self.assertEqual(q.facts["swings"]["shots"]["valid"], 0)
        self.assertTrue((q.s["played"][:, :, 0, 0] == -1).all())

    def save(self, folder, q, **changes):
        from research.brain import apprentice as a
        record = {k: q.s[k] for k in (*a.STATE, "ours")}
        record.update(q.labels, facts=np.array(json.dumps(q.facts)))
        a.save(Path(folder) / "a.npz", record | changes)

    def test_real_observations_actual_history_no_outcome_or_good_style(self):
        from research.brain import apprentice as a, learn, net
        q = self.roll(miss=(2, 0, 0))
        with TemporaryDirectory() as d:
            self.save(d, q)
            shelf = a.Shelf(dict(advice=[d]), teacher_swings=True)
            self.assertEqual(shelf.look(), dict(comments=0, advice=1, deeds=0))
            self.assertEqual(shelf.parts["advice"][0]["demos"], [3])
            self.assertIsNone(shelf.batch("advice", 1, 12, only=[0]))
            self.assertIsNone(shelf.batch("deeds", 1, 12))
            self.assertEqual(shelf.width(48, 0), 12)
            x = shelf.batch("advice", 1, 18, mirror=0)
            self.assertTrue((x.who == a.style("teacher")).all())
            self.assertIsNone(x.ahead)
            self.assertIsNone(x.luck)
            for side, student in enumerate(q.students):
                obs = np.stack([o for o, _ in student.seen])
                np.testing.assert_allclose(x.obs[:, side].numpy(), obs, atol=2e-3)
            np.testing.assert_array_equal(x.mask.numpy(), q.s["mask"])
            np.testing.assert_array_equal(x.last[1:].numpy(), net.encode(torch.from_numpy(q.s["played"][:-1])).numpy() + 1)
            np.testing.assert_array_equal(x.controls.numpy(), q.s["controls"])
            self.assertFalse(x.last[0].any())
            value, parts = learn.loss(net.Brain(d=32, layers=1, heads=2, wide=2, cells=16), x)
            self.assertTrue(torch.isfinite(value))
            self.assertNotIn("good", parts)
            value.backward()
            again = a.Shelf(dict(advice=[d]), teacher_swings=True, read=shelf.remember())
            self.assertEqual(again.look()["advice"], 1)
            self.assertEqual(again.remember(), shelf.remember())
            self.assertEqual(a.Shelf(dict(advice=[d])).look()["advice"], 0)

    def test_do_not_accept_unmarked_mismatched_or_scored_demonstrations(self):
        from research.brain import apprentice as a
        q = self.roll()
        with TemporaryDirectory() as d:
            shelf = a.Shelf({}, teacher_swings=True)
            for changes in (dict(goal=np.zeros(18)), dict(facts=np.array('{"start":"D03"}')),
                            dict(played=np.zeros_like(q.s["played"])), dict(ours=np.zeros((2, 4), bool)),
                            dict(demo=q.labels["demo"][1:]), dict(busy=np.zeros_like(q.labels["busy"]))):
                self.save(d, q, **changes)
                self.assertIsInstance(shelf.open(Path(d) / "a.npz", "advice"), str)

    def test_windows_often_contain_the_whole_lesson_including_edge_launches(self):
        from research.brain import apprentice as a
        q = self.roll(events=((0, 0, 6), (48, 5, 6)), n=60)
        with TemporaryDirectory() as d:
            self.save(d, q)
            shelf = a.Shelf(dict(advice=[d]), teacher_swings=True, seed=23)
            self.assertEqual(shelf.look()["advice"], 1)
            x = shelf.batch("advice", 48, 12, mirror=0)
            self.assertEqual(shelf.width(48, 7), 48)
        whole = (x.controls[:, :, 0, 6].numpy() == 43 + np.arange(12)[:, None]).all(axis=0)
        self.assertGreater(whole[::2].sum(), 4)
        self.assertGreater(whole[1::2].sum(), 4)
        self.assertFalse(whole.all())

    def test_ordinary_files_keep_the_same_deeds_and_window_draws(self):
        from research.brain import apprentice as a
        q = self.roll(guided=False)
        q.facts = dict(start=self.play.id, link=[])
        q.labels, _ = a.ending(q.s, 0)
        with TemporaryDirectory() as d:
            self.save(d, q)
            shelves = [a.Shelf(dict(advice=[d]), teacher_swings=arm, seed=14) for arm in (False, True)]
            for s in shelves:
                self.assertEqual(s.look(), dict(comments=0, advice=1, deeds=1))
            for kind in ("advice", "deeds"):
                left, right = [s.batch(kind, 3, 12) for s in shelves]
                for k in ("obs", "controls", "last", "who", "mask"):
                    self.assertTrue(torch.equal(getattr(left, k), getattr(right, k)))

    def test_paired_groups_stay_fixed_across_worker_counts_and_restarts(self):
        from research.brain import apprentice as a, swings
        for ways in (1, 2):
            groups = [swings.assigned(k, ways) for k in range(128 * ways)]
            self.assertEqual(sum(groups), len(groups) // 2)
            for k in range(0, len(groups), ways):
                self.assertEqual(len(set(groups[k:k + ways])), 1)
                if k // ways % a.CONTROL == a.CONTROL - 1:
                    self.assertFalse(groups[k])
        with TemporaryDirectory() as d:
            args = Record(folder=Path(d), part="play", seconds=1, seed=9, pond=True, smoke=False, teacher_swings=True, deeds=True, length=12)
            a.training_mode(args)
            a.training_mode(args)
            for k, v in (("seconds", 2), ("deeds", False), ("teacher_swings", False), ("pond", False), ("length", 11)):
                with patch.object(args, k, v), self.assertRaises(SystemExit):
                    a.training_mode(args)
        with TemporaryDirectory() as d:
            args.folder = Path(d)
            (args.folder / "clock.json").write_text("{}")
            with self.assertRaises(SystemExit):
                a.training_mode(args)

    def test_exam_is_unassisted_and_its_starts_never_get_a_listener(self):
        from research.brain import apprentice as a, exam, swings
        for start in ("D01", "D02", "EXAM-1", "EXAM-D-2"):
            with self.assertRaisesRegex(ValueError, "exam"):
                swings.Lesson(Record(id=start), 30, (Student(), None), True)
        with TemporaryDirectory() as d, patch.object(exam, "play", return_value=2) as play, patch.object(swings, "Lesson") as teach:
            args = Record(folder=Path(d), smoke=True, of=1, turn=0, seconds=2, minutes=1, pond=True, teacher_swings=True)
            self.assertEqual(a.last(args), 0)
            teach.assert_not_called()
            self.assertEqual(set(play.call_args.kwargs), {"seconds", "minutes", "game", "way"})

    def test_tables_keep_the_experiment_separate_even_without_a_swing(self):
        from research.brain import apprentice as a, tonight
        stats = dict(gf=1, shots=1, chance=.1, transfers=1, controlTicks=10, turns=0, jam=0)
        sample = dict(shift=1, round=1, lineup="2v2", way="teacher", ours="red", step=1,
                      moments=1, keys=.1, near=1, stick=.5, frames=30, teams=[stats, stats])
        reserved = dict(sample, shift=2, teams=[dict(stats, gf=8888)] * 2, **self.roll(events=()).facts)
        self.assertEqual(a.table([sample, reserved], "x"), a.table([sample], "x"))
        with TemporaryDirectory() as d:
            root = Path(d)
            for name in ("shifts", "rounds"):
                (root / name).mkdir()
            for r in (sample, reserved):
                tonight.write(root / "shifts" / f"{r['shift']:04}.json", r)
            args = Record(folder=root, shifts=2, deeds=True)
            self.assertEqual(a.rows(args), [sample])
            a.rounds(args, lambda line: None)
            result = tonight.read(root / "rounds" / "round-001.json")
            self.assertEqual(result["shifts"], [sample])
            self.assertEqual(result["demonstrations"], [reserved])
            self.assertIn("reserved", str(result["lines"]))
            self.assertNotIn("8888", str(result["lines"]))

    def test_native_worker_installs_and_removes_the_listener_and_resumes(self):
        """Replace the native rink with repeated frames, leaving the worker and its
        interception of the host intact. Only shift 3 is assigned to this worker."""
        from contextlib import redirect_stdout
        from io import StringIO
        from phl_brains.ctu import house as stock
        from research.brain import apprentice as a, net
        from research.teamplay import Shift, play as stage

        def leg(dest, play, seconds, red, blue):
            self.assertIsNone(red)
            n = seconds * 30
            team = stock.load()
            hook = Shift(play, n, red, blue)
            b = np.repeat(play.b[-1:], n, 0)
            f = np.repeat(play.f[-1:], n, 0)
            orders = np.zeros((n, 10, 12), "f")
            extra = np.zeros_like(orders)
            for t in range(n):
                f[t, 0] = t
                frame = Record(f=f[t], b=b[t])
                orders[t], _ = hook.step(frame, team.step(frame), {})
                if t:
                    extra[t, :, :2] = orders[t - 1, :, 6:8]
            dest.mkdir()
            np.savez(dest / "tape.npz", b=b, f=f, commands=orders, extra=extra, spin=np.repeat(play.spin[None], n, 0))
            return dict(duration=n, frames=n, goal=-1)      # no student totals in this shift

        with TemporaryDirectory() as d, patch.object(stock, "load", return_value=Host([(2, 5, 6)])) as load, \
                patch.object(stage, "leg", leg), patch.object(a, "watch", return_value=lambda: None), redirect_stdout(StringIO()) as said:
            root = Path(d)
            for name in ("advice", "shifts", "rounds"):
                (root / name).mkdir()
            net.save(net.Brain(d=32, layers=1, heads=2, wide=2, cells=16), root / "newest.npz")
            args = ["--folder", str(root), "--part", "play", "--teacher-swings", "--seconds", "1", "--shifts", "3", "--turn", "2", "--games", "4"]
            for _ in range(2):
                self.assertEqual(a.main(args), 0, said.getvalue())
                self.assertIs(stock.load, load)
                self.assertIs(stage.leg, leg)
            self.assertEqual(load.call_count, 1, said.getvalue())
            row = a.read(root / "shifts" / "0003.json")
            self.assertEqual(row["swings"]["shots"]["valid"], 1)
            for key in ("teams", "goal", "keys", "stick"):
                self.assertNotIn(key, row)
            with np.load(root / "advice" / "0003.npz", allow_pickle=False) as z:
                self.assertFalse(any(k in z for k in a.AFTER))
                np.testing.assert_array_equal(z["demo"][2:14, 1, 0], np.arange(1, 13))
            shelf = a.Shelf({"advice": [root / "advice"]}, teacher_swings=True)
            self.assertEqual(shelf.look(), dict(comments=0, advice=1, deeds=0))

    def test_pond_follows_both_kinds_at_30_hz(self):
        """Two fixtures from the training split where the house launches at t=0.
        This exercises the real policy interface with the pond's physics."""
        from phl_brains.ctu import assets
        from research.brain import apprentice as a, house, net, openings, player, swings
        try:
            assets.weights(None)
        except ValueError:
            self.skipTest("public house weights not installed")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(23)
            brain = net.Brain(d=32, layers=1, heads=2, wide=2, cells=16).eval()
        make = player.factory(brain, seed=23, style=a.style("teacher"), **a.NIGHT)
        for mode, uid, name in (("2v2", "2v2-G063-26650", "passes"), ("3v2", "3v2-G104-17025", "shots")):
            play = next(p for p in openings.openings(mode) if p.id == uid)
            trials = []
            for arm in (False, True):
                student = make()
                coach = swings.Lesson(play, 30, (student, None), arm)
                with TemporaryDirectory() as d, patch.object(student, "step", wraps=student.step) as step:
                    room = Path(d) / "one"
                    a.pond_leg(room, play, 1, *coach.players, listen=coach.hear)
                    with np.load(room / "tape.npz", allow_pickle=False) as tape, np.load(room / "house.npz", allow_pickle=False) as teacher:
                        s = house.sheet(tape, play, teacher["orders"], teacher["busy"], duration=30)
                    row, labels = coach.review(s)
                    if arm:
                        row.update(start=uid, link=[], pond=True)
                        self.save(d, Record(s=dict(s, ours=coach.seats), labels=labels, facts=row))
                        shelf = a.Shelf(dict(advice=[d]), pond=True, teacher_swings=True)
                        self.assertEqual(shelf.look()["advice"], 1)
                        x = shelf.batch("advice", 1, len(s["puck"]), mirror=0)
                        np.testing.assert_allclose(x.obs[:, 0].numpy(), np.stack([c.args[0] for c in step.call_args_list]), atol=2e-3)
                self.assertEqual(row["swings"][name]["valid"], int(arm))
                self.assertEqual(row["swings"][name]["usable"], 12 if arm else 1)
                self.assertEqual("demo" in labels, arm)
                trials.append(s)
            for key in ("puck", "body", "controls"):
                np.testing.assert_array_equal(trials[0][key][0], trials[1][key][0])
            self.assertFalse(np.array_equal(trials[0]["puck"][1:], trials[1]["puck"][1:]))
