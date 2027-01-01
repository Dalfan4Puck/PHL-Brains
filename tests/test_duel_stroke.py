"""Round-trip an untrained, zero-output reference to check the wrist adapter."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from research.duel import deflect, motion, rating, run, strikepath, trajectory


def cfg(o):
    return np.frombuffer(json.dumps(o).encode(), "u1")


class Equipment(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        p = Path(tmp.name)
        self.base = p / "base.npz"
        self.net = p / "net.npz"
        self.forecaster = p / "forecast.npz"
        self.dest = p / "attached.npz"
        np.savez(self.base, settings=cfg(dict(reference=True)), other=np.ones(3, "f"))
        forecaster = motion.Motion(65, 15, 16)
        weights = {"motion." + k: a.detach().numpy() for k, a in forecaster.state_dict().items()}
        for key, shape in (("x", 65), ("u", 15), ("y", (3, 6))):
            weights["motion." + key + "mu"] = np.zeros(shape, "f")
            weights["motion." + key + "sd"] = np.ones(shape, "f")
        np.savez(self.forecaster, **weights, motioncfg=cfg({"model": forecaster.cfg}))
        size = dict(inputs=103, options=46, outputs=12 + len(trajectory.EVENTS), width=112)
        self.meta = dict(
            version=trajectory.VERSION,
            forecast=True,
            roles=["defender"],
            practice={"preview": False, "attempts": 7417},
            config=size,
            count=1,
            motion=run.digest(self.forecaster),
            actions=deflect.ACTIONS.tolist(),
            minimum=0.10,
            penalty=0.55,
        )
        self.weights = {
            "travel.0." + k: np.zeros(tuple(a.shape), "f")
            for k, a in rating.Rating(**size).state_dict().items()
        }
        for key, dim in (("x", 103), ("k", 46)):
            self.weights["travel." + key + "m"] = np.zeros(dim, "f")
            self.weights["travel." + key + "s"] = np.ones(dim, "f")

    def attach(self, **changes):
        np.savez(self.net, **self.weights, travelcfg=cfg({**self.meta, **changes}))
        strikepath.equip(self.base, self.net, self.forecaster, self.dest)

    def test_contested_reader_uses_the_same_base(self):
        from research.duel import crossing, tipcast
        from research.duel.mind import arrays

        o = np.zeros((1, 92), "f")
        o[0, 10] = o[0, 14] = 1
        dim = tipcast.signals(o, o, o).shape[-1]
        other = tipcast.Forecast(dim, 8)
        tip = self.base.parent / "tip.npz"
        np.savez(
            tip,
            **arrays(other, "other."),
            **{"other.mu": np.zeros(dim, "f"), "other.sd": np.ones(dim, "f")},
            othercfg=cfg(dict(version=tipcast.VERSION, accepted=True, model=other.cfg)),
        )
        size = {**self.meta["config"], "inputs": crossing.INPUTS, "options": crossing.OPTIONS}
        info = {
            **self.meta,
            "config": size,
            "version": crossing.VERSION,
            "roles": list(strikepath.ROLES),
            "other": run.digest(tip),
            "base": run.digest(self.base),
        }
        params = {
            "travel.0." + k: np.zeros(tuple(v.shape), "f")
            for k, v in rating.Rating(**size).state_dict().items()
        }
        for k, n in (("x", size["inputs"]), ("k", size["options"])):
            params["travel." + k + "m"] = np.zeros(n, "f")
            params["travel." + k + "s"] = np.ones(n, "f")
        np.savez(self.net, **params, travelcfg=cfg(info))
        with self.assertRaisesRegex(ValueError, "Missing other"):
            strikepath.equip(self.base, self.net, self.forecaster, self.dest)
        with self.assertRaisesRegex(ValueError, "same second"):
            strikepath.equip(self.base, self.net, self.forecaster, self.dest, self.forecaster)
        strikepath.equip(self.base, self.net, self.forecaster, self.dest, tip)
        with np.load(self.dest, allow_pickle=False) as f:
            settings = json.loads(f["settings"].tobytes())
            roles, predict, stroke = strikepath.read(f, settings["travel"])
        self.assertIs(stroke, crossing.Stroke)
        play = stroke(roles, predict)
        state = np.zeros((1, 21), "f")
        state[0, :3] = [0.2, 0.4, 0.4]
        u = np.zeros((1, 8), "f")
        for _ in range(4):
            np.testing.assert_array_equal(play.act(o, o, o, state, u, u), u)
        self.assertEqual(play.off, 2)

    def test_roundtrip_neutral_falls_back(self):
        self.attach()
        with np.load(self.dest, allow_pickle=False) as f:
            meta = json.loads(f["settings"].tobytes())
            self.assertTrue(meta["reference"])
            self.assertEqual(run.digest(self.net), meta["travel"]["file"])
            roles, propose, stroke = strikepath.read(f, meta["travel"])
        self.assertEqual(roles, ("defender",))
        self.assertIs(stroke, strikepath.Stroke)
        o = np.zeros((1, 92), "f")
        o[0, 10] = 1
        o[0, 14] = 1
        ask = np.zeros((1, 8), "f")
        ask[0, 7] = 7
        k, gain, plan = propose(o, np.zeros((1, 3), "f"), ask)
        self.assertEqual((k, gain), (0, 0.0))
        np.testing.assert_array_equal(plan, np.tile(ask[0, 5:8], (3, 1)))
        with self.assertRaises(FileExistsError):
            self.attach()

    def test_never_install_partial_or_ineligible_study(self):
        for changes in (
            dict(roles=[]),
            dict(roles=["goalie"]),
            dict(forecast=False),
            dict(practice={"attempts": 7417, "preview": True}),
            dict(practice={"attempts": 7416, "preview": False}),
        ):
            with self.assertRaisesRegex(ValueError, "eligible"):
                self.attach(**changes)
            self.assertFalse(self.dest.exists())
        with self.assertRaisesRegex(ValueError, "Unrelated"):
            self.attach(motion="unrelated")
        self.weights["travel.xs"][9] = 0
        with self.assertRaisesRegex(ValueError, "normalization"):
            self.attach()
        self.assertFalse(self.dest.exists())

    def test_conflict_with_other_wrist(self):
        np.savez(self.base, settings=cfg(dict(pull={})))
        with self.assertRaisesRegex(ValueError, "unmodified"):
            self.attach()
