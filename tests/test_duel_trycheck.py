"""The public chart shows one row per carrier option and one column per check."""

import unittest
import tempfile
from pathlib import Path
import numpy as np
from research.duel import contestice as ice, trycheck as view


class TestGrid(unittest.TestCase):
    def test_attack_first_then_defense(self):
        for k, index in enumerate(view.ORDER):
            attacker, defender = divmod(k, 3)
            self.assertEqual(ice.OPTIONS[index], (defender, attacker))
        self.assertEqual(len(set(view.ORDER)), 9)

    def test_first_carry_not_later_recovery(self):
        holds = [87, 15, 53, 92, 30, 85, 3, 87, 90]
        cells = [dict(carry=t, margin=200 if i == 2 else 0) for i, t in enumerate(holds)]
        self.assertEqual(view.useful(cells), [2, 1])

    def test_repeated_clear_over_single_win(self):
        a = [dict(carry=22, margin=0, clear=False) for _ in range(9)]
        b = [dict(v) for v in a]
        a[2]["clear"] = b[2]["clear"] = True
        a[5]["margin"] = 20
        self.assertEqual(view.emphasize(a, b), ([1, 2], "Clear from behind"))
        b[2]["clear"] = False
        a[5]["carry"] = 70
        b[5]["carry"] = 72
        # The first hold was longer both times, but one run failed to gain overall.
        self.assertEqual(view.emphasize(a, b), ([1, 2], "Different finish"))
        b[5]["margin"] = 1
        self.assertEqual(view.emphasize(a, b), ([1, 2], "Longer hold in both"))

    def test_require_learning_and_control(self):
        columns = len(ice.COLS)
        data = np.zeros((10, 2, columns), "f")
        changes = np.zeros_like(ice.ACTIONS)
        with tempfile.TemporaryDirectory() as p:
            root = Path(p)
            for i, (game, owner, roles) in enumerate(
                [(7, 1, [2, 1]), (1, 0, [2, 1]), (6, 1, [2, 2]), (6, 1, [2, 1])]
            ):
                data[:, :, ice.COLS.index("owner")] = [-owner, owner]
                with (root / "trial.npz").open("wb") as f:
                    np.savez(
                        f,
                        route=[game, 330, 5, 338],
                        changes=changes,
                        scores=data.reshape(10, -1),
                        drift=np.float32(0.003),
                        roles=roles,
                        step=4,
                    )
                if i < 3:
                    with self.assertRaises(ValueError):
                        view.load(root)
                else:
                    self.assertEqual(view.load(root)[3:5], ("0338-blue", 13))
