"""Small paired controls, physical clock and lawful observation tests without a Puck install."""

from pathlib import Path
import tempfile
import unittest

try:
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest("Need NumPy") from exc
try:
    import torch
except ImportError:
    torch = None


class Competition(unittest.TestCase):
    def test_recoveries_have_a_physical_clock(self):
        from research.duel.review import disruptions

        ours = np.zeros(200, bool)
        theirs = ours.copy()
        impact = ours.copy()
        blocked = ours.copy()
        ahead = ours.copy()
        depth = np.ones(200)
        velocity = np.ones(200)
        theirs[2:12] = True
        ahead[11] = True
        impact[12] = True
        args = theirs, ours, impact, blocked, depth, velocity, ahead
        result = disruptions(*args)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["tick"], 12)
        self.assertTrue(result[0]["beaten"])
        self.assertFalse(result[0]["safe"])
        ours[15:64] = True
        self.assertFalse(disruptions(*args)[0]["held"])
        ours[64] = True
        self.assertTrue(disruptions(*args)[0]["held"])
        theirs[14] = True
        self.assertFalse(disruptions(*args))
        theirs[14] = False
        blocked[12] = True
        self.assertFalse(disruptions(*args))
        blocked[12] = False
        theirs[:12] = False
        theirs[5:12] = True
        self.assertFalse(disruptions(*args))

    def test_pair_and_interval(self):
        from research.duel.compare import compare

        def row(n, side, success):
            return dict(
                initial="match",
                meta=dict(
                    opening=f"1v1-G{n:03d}-22",
                    kind="close",
                    carrier=side,
                    seconds=6,
                    index=n,
                    seed=27,
                    players=["A", "B"],
                ),
                carrier={"hold": 0},
                defender={"hold": success},
            )

        a = {0: row(1, 0, 0), 1: row(1, 5, 0), 2: row(2, 5, 1), 3: row(2, 0, 1)}
        b = {0: row(1, 0, 1), 1: row(1, 5, 1), 2: row(2, 5, 0), 3: row(2, 0, 0)}
        result = compare(a, b)
        self.assertEqual(result["games"], 2)
        self.assertEqual(result["defender"]["hold"]["low"], -1)
        self.assertEqual(result["defender"]["hold"]["high"], 1)
        with self.assertRaises(ValueError):
            compare(a, b, True)
        b[0]["initial"] = "different"
        with self.assertRaises(ValueError):
            compare(a, b)
        b.pop(0)
        with self.assertRaises(ValueError):
            compare(a, b)

    def test_contacts_only_label_the_following_decision(self):
        from research.duel.data import collate, expand

        trace = np.zeros((20, 5), "f")
        trace[2, :2] = 1
        trace[16, :2] = 1
        sample = dict(
            trace=trace,
            obs=np.zeros((6, 152), "f"),
            cuts=np.array([0, 3, 6]),
            coord=np.array([[2, 51, 0], [2, 51, 5]]),
            tcuts=np.array([0, 10, 20]),
            ctrl=np.zeros((6, 3, 8), "f"),
        )
        q = collate(sample)
        np.testing.assert_array_equal(q["owner"][:, :3], [[0, 1, 2], [0, 2, 1]])
        self.assertFalse(q["touch"][0, 0, 1])
        self.assertTrue(q["touch"][0, 0, 2])
        self.assertTrue(q["touch"][0, 1, 1])
        self.assertEqual(q["valid"].sum(), 6)
        self.assertEqual(expand(q["view"]).shape, (2, 90, 92))
        sample["coord"][:, 0] = 59
        with self.assertRaises(ValueError):
            collate(sample)

    def test_geometry_is_symmetric_and_does_not_change_the_source(self):
        from research.duel import pool

        n = 4
        rng = np.random.default_rng(1)
        d = dict(
            focus=np.array([0, 5, 0, 5]),
            puck=np.ones((n, 2, 6), "i4"),
            people=rng.integers(1, 30, (n, 2, 10, 29)),
            roles=np.zeros((n, 10), "i1"),
            hand=rng.choice([-1, 1], (n, 10)),
        )
        e = pool.opposite(d, slice(None))
        self.assertEqual(e["focus"][0], 5)
        np.testing.assert_array_equal(e["hand"][:, 0], d["hand"][:, 5])
        self.assertEqual(d["puck"][0, 0, 0], 1)
        for k, a in pool.opposite(e, slice(None)).items():
            np.testing.assert_array_equal(a, d[k])

    def test_first_recovery_is_not_relabelled_by_a_later_poke(self):
        from research.duel.review import first_origin

        attack = np.zeros(200, bool)
        impact = attack.copy()
        event = {"long": 32, "hits": [{"tick": 108, "held": True}]}
        self.assertEqual(first_origin(event, attack, impact), ("pickup", None))
        attack[:17] = True
        self.assertEqual(first_origin(event, attack, impact), ("delayed", 17))
        impact[17] = True
        self.assertEqual(first_origin(event, attack, impact), ("other", 17))
        event["hits"].append({"tick": 17, "held": True})
        self.assertEqual(first_origin(event, attack, impact), ("takeaway", 17))
        event["long"] = None
        self.assertEqual(first_origin(event, attack, impact), ("none", None))

    def test_prefix_checks_skater_clock_and_hidden_drift(self):
        import json
        from phl_brains.ctu.protocol import timing
        from research.duel.prefix import check

        with tempfile.TemporaryDirectory() as directory:
            roots = [Path(directory) / x for x in "ab"]

            def create(which, seat, drift=None):
                path = roots[which] / "sample"
                path.mkdir(parents=True, exist_ok=True)
                m = dict(
                    opening="1v1-G059-231",
                    kind="trailing",
                    carrier=5,
                    seconds=6,
                    index=0,
                    seed=1,
                    players=["A", "B" if which else "A"],
                )
                (path / "duel.json").write_text(json.dumps(m))
                (path / "score.json").write_text(json.dumps(dict(initial="same")))
                x = np.zeros((3, 10, 8), "f")
                x[1, seat, 1] = which
                a = {k: np.zeros((4, 1), "f") for k in ("b", "f", "spin", "extra")}
                a.update({k: np.zeros((10, 1), "f") for k in ("ticks", "wrists")})
                if drift:
                    key, n = drift
                    a[key][n] = 1
                np.savez(path / "tape.npz", commands=x, **a)

            create(0, 0)
            create(1, 0, ("ticks", timing(0)))
            self.assertFalse(check(*roots)[0]["early"])
            create(1, 0, ("wrists", timing(0) - 1))
            self.assertEqual(check(*roots)[0]["reasons"], "wrists")
            create(1, 5)
            self.assertEqual(check(*roots)[0]["reasons"], "wrongSkater")
            create(1, 0, ("spin", 1))
            self.assertEqual(check(*roots)[0]["reasons"], "spin")

    def test_possession_reads_report_confusion_as_well_as_accuracy(self):
        from research.duel.insight import matrix

        p = matrix(np.array([0, 1, 1, 2]), np.eye(3)[[1, 1, 1, 2]])
        self.assertEqual(p["accuracy"], 0.75)
        self.assertEqual(p["ours"]["precision"], 2 / 3)
        self.assertIsNone(p["loose"]["precision"])
        self.assertEqual(p["loose"]["recall"], 0.0)
        self.assertIsNone(matrix(np.empty(0), np.empty((0, 3)))["accuracy"])
        with self.assertRaises(ValueError):
            matrix(np.ones(3), np.ones((4, 3)))

    def test_acute_loss_and_delayed_recovery_use_distinct_clocks(self):
        from research.duel.origin import provenance

        first = np.arange(180) == 37
        row = dict(priorLoss=17, long=37, origin="delayed")
        self.assertTrue(provenance(row, first)["delayedBeforeFirstHit"])
        row.update(origin="takeaway", priorLoss=37)
        self.assertTrue(provenance(row, first)["stripOnFirstHit"])
        self.assertFalse(provenance(row, first)["lossBeforeFirstHit"])
        row.update(long=36)
        with self.assertRaises(ValueError):
            provenance(row, first)

    def test_training_rotation_preserves_speed_hand_and_reach(self):
        from research.duel.flank import reposition

        x = np.zeros((34, 29), np.int32)
        x[:, 0] = np.arange(34) * 20
        x[:, 2] = 7000
        x[:, 4] = 1000
        x[:, 7] = x[:, 0] + 1710
        x[:, 8:10] = [80, 320]
        x[:, 16:] = np.arange(13)
        y = reposition(x, np.array([700, 1000]), np.array([0.0, 1.0]))
        np.testing.assert_array_equal(y[-1, :6], [700, 1000, 0, 7000, 0, 1000])
        np.testing.assert_array_equal(y[-1, 7:10], [380, 80, 2710])
        np.testing.assert_array_equal(y[:, 16:], x[:, 16:])
        self.assertEqual(int(x[-1, 0]), 660)

    def test_audit_never_silently_changes_a_score(self):
        from unittest.mock import patch
        from research.duel import recount

        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            key = "0041-blue"
            row = {"early": 1, "pair": key}
            args = (p, "A", "B", {"A": {key: {"ticks": 7}}}, [row])
            self.assertEqual(recount.verify_repeats(p, "A", "B", {}, [{"early": 0}], None), 0)
            with self.assertRaisesRegex(ValueError, "Physics"):
                recount.verify_repeats(*args, None)
            with self.assertRaisesRegex(ValueError, "Unresolved"):
                recount.verify_repeats(*args, p)
            (p / "A" / key).mkdir(parents=True)
            (p / "A" / key / "duel.json").touch()
            with (
                patch.object(recount, "audit"),
                patch.object(recount.review, "leg", return_value={"ticks": 6}),
            ):
                with self.assertRaisesRegex(ValueError, "Repeat changed"):
                    recount.verify_repeats(*args, p)
            with (
                patch.object(recount, "audit"),
                patch.object(recount.review, "leg", return_value={"ticks": 7}),
                patch.object(recount.prefix, "check", return_value=[row]),
            ):
                with self.assertRaisesRegex(ValueError, "Unresolved"):
                    recount.verify_repeats(*args, p)

    def test_roles_flip_and_cannot_overwrite_a_rival_hold(self):
        from research.duel.switches import ownership

        events = {"carrier": {"control": [[0, 2], [4, 5]]}, "defender": {"control": [[2, 3]]}}
        np.testing.assert_array_equal(ownership(events, "carrier", 5), [1, 1, 2, 0, 1])
        np.testing.assert_array_equal(ownership(events, "defender", 5), [2, 2, 1, 0, 2])
        events["defender"]["control"].append([4, 5])
        with self.assertRaises(ValueError):
            ownership(events, "carrier", 5)

    def test_pursuit_requires_unique_carrier_with_active_skater(self):
        from research.duel import pace

        p = np.zeros((4, 6), "f")
        b = np.zeros((4, 10, 13), "f")
        b[:, :, 5] = 1
        b[:, 0, 7] = 0.11
        b[:, [4, 9], 7] = 41
        b[:, 5, [0, 7]] = 5
        b[:, 5, 2] = 6
        roll = np.zeros((4, 10), "f")
        roll[2, 5] = 1
        a = pace.measure(p, b, roll * 0, roll, pace.DUEL)
        np.testing.assert_array_equal(a[:, 2:7], [[0, 0, 0, 1, 0], [0, 0, 0, 1, 1]])
        b[2, 5, 7] = 0.14
        b[3, 4, 7] = 0.02
        self.assertEqual(len(pace.measure(p, b, roll * 0, roll, pace.DUEL)), 0)

    def test_human_comparison_reweights_the_same_races(self):
        from research.duel import pace

        def samples(d):
            a = np.zeros((len(d), 8))
            a[:, 0] = a[:, 2] = d
            a[:, 1] = 6
            return a

        m = pace.compare(samples([4, 4, 4, 6]), samples([4, 6, 6, 6, 10]))
        self.assertEqual(m["matched"], 4)
        self.assertEqual(m["available"], 5)
        self.assertAlmostEqual(m["human"]["bodyRelativeBladeSpeed"], 5.5)
        self.assertAlmostEqual(m["bot"]["bodyRelativeBladeSpeed"], 5.5)


@unittest.skipIf(torch is None, "PyTorch needed")
class Controller(unittest.TestCase):
    def scene(self, n=4):
        from research.duel import mind, actor

        o = np.zeros((n, 152), "f")
        o[:, 10] = [1, -1] * (n // 2)
        o[:, 14] = 1
        o[:, 17] = o[:, 16] = 3
        o[:, 25] = 2.1
        o[:, 29] = 0.90
        o[:, 34] = -36
        o[:, 82] = 3.6
        o[:, 81] = 3.6
        o[:, 94] = 120
        reading = mind.perception(o, o, o)
        pred = np.zeros((n, 21), "f")
        last = np.zeros((n, 8), "f")
        x = actor.scene(o, o, o, pred, last)
        return o, reading, x

    def test_carrier_is_between_opponent_and_puck(self):
        from research.duel.curl import shield_line
        from research.duel.court import geometry

        z = torch.zeros(3, 2)
        a = z.clone()
        a[:, 0] = 1.0
        foe = torch.tensor([[-2.0, 0.0], [2.0, 0.0], [0.0, 1.0]])
        torch.testing.assert_close(shield_line(z, a, foe), torch.tensor([1.0, -1.0, 0.0]))
        torch.testing.assert_close(shield_line(z, a, foe), shield_line(z + 7, a + 7, foe + 7))
        x = geometry(z, a, z, z, z, foe, foe, z, torch.ones(3))
        self.assertTrue(torch.isfinite(x).all())
        self.assertFalse(torch.equal(x[0], x[1]))

    def test_explore_the_wrist_with_the_correct_hand(self):
        from research.duel.choice import intentions
        from research.mentor.student import LIMIT

        x = self.scene(2)[0]
        order = np.zeros((2, 8), "f")
        choices = intentions(x, order, order)
        np.testing.assert_array_equal(choices[:, 0], order)
        np.testing.assert_array_equal(choices[0, :, 7], -choices[1, :, 7])
        self.assertGreater(np.ptp(choices[0, :, 7]), 0)
        self.assertTrue((abs(choices[:, :, 6:8] - order[:, None, 6:8]) <= LIMIT[1:]).all())

    def test_branches_share_the_last_observation_before_intervention(self):
        from research.duel.forks import matched
        from phl_brains.ctu.protocol import timing

        def trace():
            return None, np.zeros((10, 5)), np.zeros((3, 10, 8)), np.zeros((2, 3, 152))

        a, b = trace(), trace()
        b[2][1] = 4.0
        b[1][timing(0)] = 1.0
        b[3][0, 2] = 3.0
        self.assertTrue(matched(a, b, 1))
        b[3][1, 1] = 1.0
        self.assertFalse(matched(a, b, 1))
        b[3][1, 1] = 0
        b[1][timing(0) - 1] = 1.0
        self.assertFalse(matched(a, b, 1))

    def test_causal_perception(self):
        from research.duel import mind

        torch.manual_seed(1)
        o, x, _ = self.scene()
        model = mind.Reader(x.shape[1]).eval()
        reader = mind.Memory((model, np.zeros_like(x[0]), np.ones_like(x[0]), {}))
        series = np.repeat(o[:1, None], 6, axis=1)
        series[0, :, 16] = np.arange(6) + 1
        expected = []
        for i in range(6):
            expected.append(reader.step(series[:, i])[0])
        features = mind.perception(series, mind.past(series, 1), mind.past(series, 3))
        with torch.inference_mode():
            all_at_once = mind.summary(model(torch.tensor(features.clip(-6, 6)))[0])
        np.testing.assert_allclose(expected, all_at_once[0].numpy(), atol=3.0e-6)
        series[0, :, 15] = 0
        route = mind.forecast(series)
        np.testing.assert_allclose(route[0, 0, 0], [0, 3], atol=1e-5)

    def test_clock_and_ids_cannot_steer_the_additional_heads(self):
        from research.duel import mind, actor

        o, x, y = self.scene()
        o[:, 0:2] = [110, 320]
        o[:, 43:80] = 499
        o[:, 92:] = 500
        np.testing.assert_array_equal(x, mind.perception(o, o, o))
        np.testing.assert_array_equal(
            y, actor.scene(o, o, o, np.zeros((4, 21), "f"), np.zeros((4, 8), "f"))
        )

    def test_targets_and_serialization(self):
        from research.duel import mind, actor, coach, intercept

        o, x, y = self.scene()
        r = mind.Reader(x.shape[1])
        m = actor.Advice(y.shape[1])
        z = torch.from_numpy(o)
        feet = coach.skating(z, torch.zeros(4), torch.zeros((4, 5, 2)))
        chase = intercept.route(z, torch.zeros(4), torch.zeros((4, 7, 2)))
        for a in (feet, chase):
            self.assertEqual(a.shape, (4, 18))
            torch.testing.assert_close(a.sum(1), torch.ones(4))
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "brain.npz"
            actor.save(p, (r, x[0] * 0, x[0] * 0 + 1, {}), m, y[0] * 0, y[0] * 0 + 1, {"trial": True})
            loaded = actor.load(p)
            self.assertTrue(loaded[4]["trial"])
            for a, b in zip(m.parameters(), loaded[1].parameters(), strict=True):
                torch.testing.assert_close(a, b)

    def test_practice_cannot_enter_draw_or_screen(self):
        from research.duel.run import schedule

        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "test.npz"
            np.savez(f, game=[49], tick=[140], focus=[5], kind=["constructed chase"])
            with self.assertRaisesRegex(ValueError, "Practice"):
                list(schedule(f, "screen", True))

    def test_sprint_memory_and_future_routes(self):
        from research.duel import stride, pursuit

        bar = torch.tensor([0.19, 0.19, 0.5, 0])
        zero = bar * 0
        state = stride.parameters(
            zero, zero, zero, bar, torch.tensor([0.0, 1.0, 0.0, 1.0]), zero, torch.zeros(4, 4, 5)
        )
        torch.testing.assert_close(state[:, 6], torch.tensor([0.0, 1.0, 1.0, 0.0]))
        self.assertEqual(state.shape[-1], 28)
        me = torch.as_tensor(self.scene()[0])
        puck = torch.zeros(4, pursuit.COUNT, 2)
        puck[:, :, 1] = torch.arange(pursuit.COUNT) + 1.7
        with torch.no_grad():
            out = pursuit.score_routes(stride.Stride().eval(), me, zero, puck, puck + 0.8)
        self.assertEqual(out.shape, (4, len(pursuit.ACTIONS)))
        self.assertTrue(torch.isfinite(out).all())

    def test_settle_only_after_uninterrupted_control(self):
        from research.duel.poise import teacher

        x = np.repeat(self.scene(2)[0][:, None, :], 52, axis=1)
        x[:, :, [32, 35, 36]] = 17.0
        owner = np.ones((2, 52), int)
        owner[0, 21] = 0
        owner[1] = 2
        q = dict(owner=owner, valid=owner >= 0, touch=np.zeros((2, 52, 4), bool))
        y = teacher(x, q)
        self.assertFalse(y[0, 13, 0])
        self.assertTrue(y[0, 14, 0])
        self.assertFalse(y[0, 35, 0])
        self.assertTrue(y[0, 36, 0])
        self.assertFalse(y[1, :, 0].any())
        x[0, 28, 36] = 0.5
        self.assertFalse(teacher(x, q)[0, 14, 0])

    def test_sweep_mirrors_hands_and_yields_on_recovery(self):
        from research.duel import parry

        x = np.repeat(self.scene(2)[0][:, None, :], 16, axis=1)
        x[:, :, 16] = 2.1
        x[:, :, 15] = x[:, :, 10] * 0.82
        cmd = np.zeros((2, 16, 2, 8), "f")
        cmd[..., 6] = 30
        old = cmd[:, :, 0]
        q = dict(
            owner=np.full((2, 16), 2),
            valid=np.ones((2, 16), bool),
            controls=cmd,
            touch=np.zeros((2, 16, 4), bool),
        )
        y = parry.target(x, old, q)
        np.testing.assert_allclose(y[0], y[1])
        self.assertTrue(y[0, 0, 4])
        x[1, 2:, :] = x[1, :1, :]
        x[1, 2:, 16] = 8
        q["owner"][1, 2:] = 1
        np.testing.assert_array_equal(y[0], parry.target(x, old, q)[0])
        model = parry.Sweep(4, 8).eval()
        for param in model.parameters():
            param.data.zero_()
        bundle = (model, np.zeros(4, "f"), np.ones(4, "f"), {"gain": 0.88})
        z = np.zeros((1, 4), "f")
        with torch.no_grad():

            def turn(opponent, ours, late=1.0):
                return parry.suggest(bundle, z, old[0, :, 5:], opponent, ours, late)[1]

            self.assertGreater(turn(0.9, 0.03), 0.5)
            self.assertEqual(turn(0.9, 0.98), 0.0)
            self.assertEqual(turn(0.9, 0.03, 0.0), 0.0)
            self.assertEqual(turn(0.1, 0.03), 0.0)

    def test_readiness_yields_on_approach(self):
        from research.duel import ready
        from research.mentor.student import LIMIT

        x = self.scene()[0][:1]
        o = np.zeros((1, 21), "f")
        prior = np.array([[1.0, 40.0, -10.0]], "f")
        aim = np.array([[1.0, 43.0, -6.03]], "f")
        size = ready.features(
            x[:, 10],
            x[:, 15:17],
            x[:, 19:21],
            x[:, 18],
            x[:, 3:5],
            x[:, 24:26],
            x[:, 27:29],
            x[:, 26],
            prior[:, 0],
        ).shape[1]
        model = ready.Ready(size, width=6).eval()
        for p in model.parameters():
            p.data.zero_()
        model.model[-1].bias.data[2] = -6
        net = model, np.zeros(size, "f"), np.ones(size, "f"), dict(roll=0.33)
        with torch.inference_mode():
            out, flags = ready.infer(net, x, prior, aim, o, 0.95)
            self.assertGreater(flags[1], 0.7)
            self.assertTrue((abs(out - prior) <= LIMIT).all())
            np.testing.assert_array_equal(ready.infer(net, x, prior, aim, o, 0.13)[0], aim)
            o[0, 6] = 0.76
            np.testing.assert_array_equal(ready.infer(net, x, prior, aim, o, 0.99)[0], aim)

    def test_ranking_has_an_unchanged_alternative(self):
        from research.duel import response, physical

        for n, run in ((len(response.STEPS), response.ranking), (len(physical.STEPS), physical.choose)):
            v = torch.full((3, 8, n), 3.0)
            self.assertTrue((run(v).argmax(-1) == 0).all())
            v[:, :, 1] = 5
            self.assertTrue((run(v).argmax(-1) == 1).all())
            torch.testing.assert_close(run(v + 17), run(v))

    def test_interventions_stop_at_input_limits(self):
        from research.duel import native
        from research.mentor import student

        q = dict(
            raw=self.scene()[0],
            keys=np.zeros((4, native.HORIZON, 2, 8), "f"),
            prior=np.tile([0.0, 31.0, 0.0], (4, 1)).astype("f"),
            seat=np.zeros(4, int),
        )
        q["keys"][:, :, :, 6] = 30.0
        cmd = native.commands(q, 0)
        mirror = native.commands(q, 1)
        np.testing.assert_array_equal(cmd, mirror * np.array([-1, 1, -1]))
        np.testing.assert_array_equal(cmd[0], q["keys"][0, :, 0, 5:8])
        self.assertTrue(np.all(abs(np.diff(cmd, axis=1)) <= student.LIMIT + 0.00001))
        self.assertTrue(np.all(abs(cmd[:, 0] - q["prior"][0]) <= student.LIMIT + 0.00001))
        self.assertTrue(np.isin(cmd[:, :, 0], np.arange(-4, 5)).all())

    def test_physics_teacher_stays_out_of_match_inputs(self):
        from research.duel import physical

        x = self.scene()[0]
        prior = np.zeros((4, 3), "f")
        req = np.zeros((4, 8), "f")
        bel = np.zeros((4, 21), "f")
        ref = physical.features(x, prior, req, bel)
        self.assertEqual(ref.shape, (4, len(physical.STEPS), 109))
        x[:, [0, 1, 11, 12, 102, 121]] = 5
        np.testing.assert_array_equal(ref, physical.features(x, prior, req, bel))
        x[:, 15] = 1
        self.assertFalse(np.array_equal(ref, physical.features(x, prior, req, bel)))
        labels = np.zeros((3, len(physical.fields)))
        labels[1, physical.fields.index("clear")] = 1
        labels[2, physical.fields.index("bad")] = 1
        risk = physical.utility(labels, 1.0)
        self.assertGreater(risk[1], physical.utility(labels, 0.0)[1])
        self.assertGreater(risk[0], risk[2])


if __name__ == "__main__":
    unittest.main()
