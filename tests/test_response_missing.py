"""The empty-rink adapter must be a no-op with even one other player visible."""

import tempfile
import unittest
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path


@unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "Needs the inference environment")
class Missing(unittest.TestCase):
    def test_mixed_batch_and_wrong_weights(self):
        import numpy as np
        import torch
        from torch import nn
        from types import SimpleNamespace
        from research.response import missing

        class Last(nn.Module):
            def forward(self, x, here, first=False):
                return x[:, :1]

        brain = SimpleNamespace(eyes=[Last()], me=nn.Linear(2, 3))
        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / "sample"
            source.write_bytes(b"sample")
            path = Path(d) / "correction.npz"
            z, o = np.zeros(3, "f"), np.ones(3, "f")
            state = {k: np.zeros_like(v.detach().numpy()) for k, v in missing.network(3).state_dict().items()}
            np.savez(path, mean=z, sd=o, offset=o, scale=o, base=np.frombuffer(sha256(b"sample").digest(), "u1"), **state)
            before = torch.random.get_rng_state()
            handle = missing.attach(brain, source, path)
            self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
            seen = torch.tensor([[True, False, False], [True, True, False], [True, False, True]])
            x = torch.zeros((3, 3, 3))
            y = brain.eyes[-1](x, seen, first=True)
            self.assertEqual(y[:, 0, 0].tolist(), [1, 0, 0])
            self.assertFalse(x.any())
            handle.remove()
            self.assertFalse(brain.eyes[-1](x, seen, first=True).any())
            source.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "another brain"):
                missing.attach(brain, source, path)
