"""Off-puck strides are valued as displacements around the randomized policy."""

import unittest

try:
    import torch
except ImportError as exc:
    raise unittest.SkipTest("Requires PyTorch") from exc

from research.duel import catchup, stridepath as paths, stridevalue as v


class ResponseTest(unittest.TestCase):
    def test_two_categorical_axes_center_under_the_draw(self):
        motions = torch.arange(8 * 6, dtype=torch.float64).reshape(1, 8, 6).square()
        turns = torch.tensor([0.5, 0.2, 0.2, 0.1], dtype=motions.dtype)
        drives = torch.tensor([0.7, 0.1, 0.05, 0.10, 0.05], dtype=motions.dtype)
        axes = torch.cartesian_prod(torch.arange(4), torch.arange(5))
        probs = torch.cat([turns, drives, torch.ones(1)]).expand(20, -1)
        outcomes = v.surprise(motions.expand(20, -1, -1), axes, probs)
        self.assertEqual(outcomes.shape, (20, 6))
        torch.testing.assert_close(
            (turns[:, None] * drives[None, :]).flatten() @ outcomes,
            torch.zeros(6, dtype=motions.dtype),
            atol=1e-9,
            rtol=0,
        )
        d = motions[0] - motions[0, 0]
        torch.testing.assert_close(outcomes[2 * 5 + 3] - outcomes[0], d[2] + d[6])
        torch.testing.assert_close(outcomes[4] - outcomes[0], d[7])
        with self.assertRaises(ValueError):
            v.surprise(motions[:, :7], axes, probs)

    def test_credit_changes_only_control_and_proximity(self):
        data = torch.eye(len(paths.FIELDS))
        reference = torch.zeros(len(paths.FIELDS))
        for label, weight in [("payoff", 1), ("own", 0.6), ("separate", -0.10)]:
            reference[paths.FIELDS.index(label)] = weight
        torch.testing.assert_close(v.payoff(data), reference)

    def test_discount_is_on_predicted_gain_for_each_choice(self):
        # Extra disagreement in a direction with no movement must have no cost.
        first = torch.tensor([[1.0, 15.0, 0.0, 0.0, 0.0, 0.0]])
        last = torch.tensor([[3.0, -15.0, 0.0, 0.0, 0.0, 0.0]])
        models = [lambda z: (None, first), lambda z: (None, last)]
        motion = torch.zeros((1, 3, 6))
        motion[0, 1, 0] = 1
        motion[0, 2, 0] = -1
        torch.testing.assert_close(
            v.value_of_change(models, None, motion), torch.tensor([[0.0, 1.4, -2.6]])
        )

    def test_eligibility_and_version(self):
        meta = dict(
            mode="feet",
            votes=catchup.TRIALS,
            version=paths.VERSION,
            stepsFit=catchup.UPDATES,
            eligible=True,
            tasks=["late"],
            algorithm=v.VERSION,
            strideSeed=v.SEED,
            strideUpdates=v.STEPS,
        )
        self.assertEqual(v.restore(meta).tasks, ["late"])
        for change in (
            dict(tasks=[]),
            dict(tasks=["deflect"]),
            dict(tasks=["late", "late"]),
            dict(eligible=False),
            dict(strideSeed=v.SEED + 1),
            dict(mode="wrist"),
        ):
            with self.assertRaises(ValueError):
                v.restore(dict(meta, **change))

    def test_draw_and_update_identity(self):
        ref = dict(seeds=908021, source=["a", "b"], trained=144)
        configs = [
            dict(start=s, stop=t, config=dict(ref, trained=t))
            for s, t in [(18, 144), (144, 272), (272, 320)]
        ]
        draw = dict(
            ref,
            trained=96,
            batch=48,
            seeds=593447,
            warm=v.CHECKPOINT_40,
            source=[v.EXTRA_PRACTICE] * 2 + ref["source"],
        )
        extra = dict(start=0, stop=96, config=draw)
        v.validate(configs + [extra])
        for wrong in (
            dict(extra, start=1),
            dict(extra, config=dict(draw, seeds=ref["seeds"])),
            dict(extra, config=dict(draw, source=draw["source"][1:])),
        ):
            with self.assertRaises(ValueError):
                v.validate(configs + [wrong])
