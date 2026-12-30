"""Measured error reaches the policy without changing old checkpoints."""

import tempfile
import unittest
from pathlib import Path

import torch

from research.brain import learn, net


class GapTest(unittest.TestCase):
    def test_error_in_the_present_frame(self):
        o = torch.zeros(2, 152)
        o[:, 15:17] = torch.tensor([.15, 1.6])
        o[:, 24:26] = torch.tensor([.25, 1.6])
        o[:, 27] = torch.tensor([-2., 2.])
        o[:, 29] = .1
        a = net.blade_gap(o)
        self.assertEqual(a.shape, (2, 16))
        self.assertGreater(a[0, 13], a[1, 13])
        self.assertLess(a[0, 14], a[1, 14])
        self.assertTrue(torch.isfinite(a).all())
        o[:, 29] = 12.
        self.assertEqual(net.blade_gap(o).abs().max(), 0.)

    def test_transfer_learning_and_saved_weights(self):
        torch.manual_seed(125)
        old = net.Brain(d=64, layers=1, heads=4, cells=32).eval()
        self.assertNotIn("feedback", old.config)
        new = net.Brain(**old.config, feedback=True).eval()
        new.load_state_dict(net.grown(old.state_dict(), new.state_dict()))
        self.assertEqual(new.me.weight[:, -16:].abs().max(), 0.)
        o = torch.zeros(1, 4, 152)
        o[..., 10] = 1.
        o[..., 15:17] = torch.tensor([.25, 2.1])
        o[..., 24:26] = torch.tensor([.35, 1.95])
        o[..., 29] = .18
        roles = torch.tensor([[1, 0, 0, 0]])
        def act(p, x):
            return p.act(x, roles, p.start(1), hide=True, numb=True, heat=0.)[-1]
        with torch.no_grad():
            a = act(old, o)
            b = act(new, o)
            torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
            # Only the true velocity of the blade changes. The usual
            # masked observation gives the skater the same input.
            q = o.clone()
            q[0, 0, 27] = 5.
            torch.testing.assert_close(act(old, q), a)
            new.me.weight[0, -12] = 1.
            self.assertGreater((act(new, q) - act(new, o)).abs().max(), .00001)
            with tempfile.TemporaryDirectory() as d:
                file = Path(d) / 'player.npz'
                net.save(new, file)
                torch.testing.assert_close(act(new, q), act(net.load(file), q))

    def test_adam_carries_over(self):
        old = net.Brain(d=64, layers=1, heads=4, cells=32)
        new = net.Brain(**old.config, feedback=True)
        src, dst = [learn.pieces(b, .001) for b in (old, new)]
        old.me.weight.square().sum().backward()
        src.step()
        dst.load_state_dict(learn.carried(src.state_dict(), old.state_dict(), new, dst))
        new.me.weight.square().sum().backward()
        dst.step()
        self.assertEqual(dst.state[new.me.weight]['exp_avg'].shape, new.me.weight.shape)
