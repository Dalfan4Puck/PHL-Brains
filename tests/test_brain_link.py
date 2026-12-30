"""The Link inside the compiled rink (research/brain/link.py) says what the Link in Python says, wherever it is his own word."""
import unittest

import numpy as np
import torch

from phl_brains import CONTROLS, FIELDS, compile_brain
from research.brain.fast import Unavailable
from research.brain.rink import Rink

BOTH = 1, 1, 0, 0, 3, 1, 1, 0, 0, 3


def moments(n, seed):
    """n rinks with two against two round a loose puck, a third of them near the boards. In the last four a red man comes at the goal with the puck."""
    from research.brain.imagine import small
    rng, rink = np.random.default_rng(seed), Rink(n, dtype=torch.float64, seed=seed)
    b, puck, aim, _ = small()
    b, puck = np.repeat(b[None], n, 0).astype(float), np.repeat(puck[None], n, 0).astype(float)
    move = np.stack((rng.uniform(-9, 9, n), rng.uniform(-34, 34, n)), 1)
    move[::3] = np.stack((rng.choice([-1, 1], n) * 11.6, rng.uniform(-30, 30, n)), 1)[::3]
    apart = rng.uniform(.2, 1, n)
    for i in (0, 1, 5, 6):
        b[:, i, [4, 6]] = b[:, i, [4, 6]] * apart[:, None] + move
        b[:, i, [22, 24]] += b[:, i, [4, 6]] - small()[0][i, [4, 6]]
    puck[:, [0, 2]] += move
    puck[:, [3, 5]] = rng.normal(0, 5, (n, 2)) * (rng.random((n, 1)) < .7)
    for r in range(n - 4, n):
        to = np.array([rng.uniform(-4, 4), rng.uniform(22, 30)])
        b[r, 0, [22, 24]] += to - b[r, 0, [4, 6]]
        b[r, 0, [4, 6]], b[r, 0, [11, 13]] = to, (0, 5)
        puck[r] = b[r, 0, 22] + .1, .05, to[1] + 1.4, 0, 0, 5
    t = lambda a: torch.as_tensor(np.asarray(a, "f4")).double()
    frame = np.zeros((n, 12), "f4")
    frame[:, 4:10] = puck
    rink.put(range(n), rink.tape(t(b), t(frame), t(np.repeat(aim[None], n, 0)), t(np.repeat(np.array(BOTH)[None], n, 0))))
    return rng, rink


class Player(unittest.TestCase):
    def test_the_translated_brain_reads_a_file_like_the_league(self):
        """A made-up brain with every operation, a network, rules that read each other and the house player's orders. Random numbers go in."""
        from research.brain import link
        words = ["+", "hand", ["*", ["min", "vr", 2], ["max", "vf", -1]]], ["/", "speed", ["-", "vr", "vf"]], ["if", [">=", "vr", 0], ["sqrt", "x"], ["cos", "z"]], ["hypot", "vr", ["tanh", "mem.1"]], ["clip", ["neg", "vf"], -1, 2]
        d = dict(format="phl.skater.v1", name="All", memory={"1": ["atan2", "vr", "vf"], "3": ["+", "mem.3", ["not", "out.sprint"]]},
                 network=dict(inputs=list(words), layers=[dict(weights=[[.3, -1, .2, .4, .5], [1, .1, -.6, .2, .3]], bias=[.1, -.2], activation="tanh"), dict(weights=[[1, 2], [-1, 1], [.5, .5]], bias=[0, .1, 0], activation="linear")]),
                 rules=[{"set": {"strafe": "net.0", "drive": ["*", "base.drive", ["<", "vr", 0]], "pitch": ["*", 30, "net.1"]}}, {"when": ["and", ["==", "out.strafe", 1], ["or", [">", "vf", 0], ["<=", "z", 0]]], "set": {"yaw": ["*", 57.3, ["sin", "vf"]], "roll": ["*", 3, "net.2"], "sprint": ["abs", "vr"]}},
                        {"when": "out.sprint", "set": {"pitch": ["+", "out.pitch", "base.yaw"], "brake": ["not", "base.brake"]}}])
        import ctypes, json
        from research.brain import fast
        brain = compile_brain(json.dumps(d))
        code = "#include <math.h>\ntypedef double real;\n#define DOUBLE\n#define R(a) ((real)(a))\n#define FN static inline\n" + link.Writer(brain).text() + 'extern "C" int ask(const double *x, const double *b, double *mem, double *c) { return coach(x, b, mem, c); }\n'
        try:
            ask = fast.library(code).ask
        except Unavailable as e:
            self.skipTest(str(e))
        rng, mine = np.random.default_rng(1), np.zeros(8, int)
        for _ in range(400):
            x, b, mem, c = rng.normal(0, 2, 152), rng.normal(0, 1, 8), rng.normal(0, 1, 8), np.zeros(8)
            new = mem.copy()
            said = [brain.step(dict(zip(FIELDS, map(float, np.r_[x, house]))), tuple(map(float, mem))) for house in (b, -b + .3)]
            own = ask(*(a.ctypes.data_as(ctypes.c_void_p) for a in (x, b, new, c)))
            u, other = (np.array([s.controls[k] for k in CONTROLS]) for s in said)
            np.testing.assert_allclose(c, u, atol=1e-9)
            np.testing.assert_allclose(new, said[0].memory, atol=1e-9)
            his = np.array([own >> k & 1 for k in range(8)]) > 0
            np.testing.assert_allclose(u[his], other[his], atol=1e-9)           # his own word does not change with the house player's
            mine += his
        self.assertTrue((mine[[0, 1, 2, 5, 7]] > 100).all() and mine[6] > 10 and mine[3] == 0, mine)

    def test_he_says_what_the_real_link_says(self):
        """Two men in each of 12 rinks for 40 decisions. What Python's Link orders is played, so both go on from the same moment."""
        from examples.flow.player import CARRY, SHOT, STEERING
        from research.brain.level import Guest
        from research.brain.link import Links, mind
        from research.teamplay.exit import ESCAPE
        try:
            rng, rink = moments(12, 3)
            men = Links(rink)
        except Unavailable as e:
            self.skipTest(str(e))
        seats = [(r, i) for r in range(12) for i in (0, 5)]
        link, minds, parts, words = Guest("link"), {}, np.zeros(5, int), np.zeros(8, int)
        base = np.zeros((12, 10, 8))
        for t in range(40):
            if t % 8 == 0:
                base[..., :2], base[..., 2:5], base[..., 5] = rng.integers(-1, 2, (12, 10, 2)), rng.random((12, 10, 3)) < .2, rng.integers(-2, 3, (12, 10))
                base[..., 6:] = rng.uniform((10, -60), (60, 60), (12, 10, 2))
            x, true, spoke = rink.look().reshape(12, 8, 152).numpy(), base.copy(), {}
            for r, i in seats:
                row = dict(zip(FIELDS, map(float, np.r_[x[r, i - i // 5], base[r, i]])))
                if t == 0:
                    link.sit(row, (*rink.s["aim"][r, i].tolist(), rink.s["keys"][r, 5, i].item()))
                    minds[r, i] = link.memory
                said = link.player.step(row, minds[r, i])
                begins = SHOT in said.fired and not minds[r, i][31] > 0
                minds[r, i], spoke[r, i] = said.memory, [k in said.fired for k in (CARRY, STEERING, ESCAPE, SHOT)]
                true[r, i] = [said.controls[k] if k in said.assigned else base[r, i, j] for j, k in enumerate(CONTROLS)]
                if begins:                                                      # he begins no shot himself
                    men.minds[r, i, 14] = 1
            his = np.zeros((12, 10), bool)
            his[tuple(np.array(seats).T)] = True
            orders, own = (a.numpy() for a in men.step(base, his, his & (t == 0)))
            for r, i in seats:
                k = own[r, i]
                np.testing.assert_allclose(orders[r, i, :8][k], true[r, i][k], atol=1e-6, err_msg=f"decision {t}, rink {r}, seat {i}")
                self.assertEqual([bool(men.said[r, i] & b) for b in (256, 512, 1024, 2048)], spoke[r, i], f"decision {t}, rink {r}, seat {i}")
                parts += [*spoke[r, i], not any(spoke[r, i])]
                words += k
            men.told(torch.as_tensor(true))
            for r, i in seats:                                                  # and he remembers the same
                np.testing.assert_allclose(men.minds[r, i], mind(minds[r, i]), atol=1e-6, err_msg=f"decision {t}, rink {r}, seat {i}")
            jump = torch.zeros(12, 10)
            jump[:, [0, 5]] = 1
            u = torch.as_tensor(true).view(12, 2, 5, 8)[:, :, :4]
            rink.step(u, jump=jump)
        print("wrist, route, escape, shot, alone:", parts)
        self.assertTrue((parts[[0, 4]] > 100).all() and parts[1] > 0 and parts[3] >= 14, parts)                 # all of this was really there
        self.assertTrue((words[:5] > 400).all() and (words[5:] > 30).all(), words)

    def test_remember(self):
        """A moment gets a past: the others are seen where they were three decisions ago."""
        from research.brain.imagine import small
        from research.brain.link import remember
        try:
            _, rink = moments(2, 0)
        except Unavailable as e:
            self.skipTest(str(e))
        late = small()[0]
        late[5, 4] += 7
        remember(rink, late)
        self.assertAlmostEqual(rink.s["film"][1, 0, 5, 0].item(), late[5, 4], places=5)
        middle = rink.s["film"][1, :, 5, 0].tolist() + [rink.s["now"][1, 5, 0].item()]
        np.testing.assert_allclose(np.diff(middle), np.full(3, (middle[-1] - middle[0]) / 3), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
