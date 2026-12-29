"""The house goalie without the game. Needs PyTorch, NumPy and the public house weights (python -m phl_brains match setup fetches them).

His brain is the real one, from phl_brains/ctu/roster. His body follows the small movement model that this brain uses itself to plan its
next steps. Paper answers like phl_brains.ctu.rink.Ice, so a script that plays in the game also runs here:

    team = house.load()
    ice = Paper(team.recovery.glide)
    frame = ice.begin(f, b, spin)                 # 34 frames of history go into team.begin(opening) first, see drill.follow
    frame, steps = ice.interval(n, team.step(frame))

On Codex's recorded films he stays close to the real goalie, see grade.py. What is missing: nobody touches the puck, no save stops it,
and the net has no posts. To place the puck by hand, write frame.f[4:10] and ice.f[4:10].
"""
import numpy as np

from examples.finish.goalie import BRAKES, FAST, G, SLOWS
from phl_brains.ctu.protocol import Frame, Protocol, angles, timing, validate

FLOOR, GOALIE = .076, 9


class Paper:
    """Without a net the goalie stands still. That is enough to test a script, and needs no PyTorch."""
    def __init__(self, net=None):
        self.net, self.total = net, 0

    def begin(self, f, b, spin, aim=None, focus=0):
        live = validate(b)                                          # refuses what the game would refuse
        self.slots = np.where(live[:, None], b[:, :3], 0)
        self.f, self.b, self.spin = np.zeros(12, "f"), b.copy(), np.asarray(spin, "f").copy()
        self.f[4:10] = f[4:10]
        self.b[:, 46:] = 0
        self.extra = np.zeros((10, 12), "f")
        self.extra[:, :2] = angles(b) if aim is None else aim
        if self.net is not None:
            from phl_brains.ctu.roster.team import crease_model
            self.model = crease_model
            self.now = crease_model.start(self.b[GOALIE][None], np.zeros(1, "f"))
        self.t, self.total = 0, self.total + 55                     # the game lets everybody settle for 55 steps first
        return self.frame()

    def frame(self):
        f = self.f.copy()
        f[0] = f[2] = self.t
        return Frame(f, self.spin.copy(), self.b.copy(), self.extra.copy())

    def interval(self, n, u, wrists=None):
        """The movement model makes steps of 0.1 s, three decisions. The brain also keeps its keys that long."""
        Protocol.pack(self, n, u)
        if any(np.shape(w) != (n, 3) or not self.slots[i, 0] for i, w in (wrists or {}).items()):
            raise ValueError("Bad wrist packet")
        k = self.t % 3
        if k == 0 and self.net is not None:
            self.before, self.keys = self.now, u[GOALIE].copy()
            self.now = self.model.step(self.net, *self.before, self.keys[[0, 1, 2, 3, 4, 10]].astype("f")[None])
        done, steps = sum(timing(self.t - k + j) for j in range(k)), np.zeros((n, 623), "f")
        for i in range(n):
            if self.net is not None:
                self.skate((done + i + 1) / 10, u[GOALIE])
            self.slide()
            steps[i, 4:12] = self.f[4:12]
            men = steps[i, 19:619].reshape(10, 60)
            men[:, :48], men[:, 48:] = self.b, self.extra
        self.t, self.total = self.t + 1, self.total + n
        return self.frame(), steps

    def skate(self, part, u):
        """He is this part of the way through his 0.1 s."""
        (at, yaw, _), (to, turned, state), g = self.before, self.now, self.b[GOALIE]
        place, half = at[0] + part * (to[0] - at[0]), (yaw[0] + part * (turned[0] - yaw[0])) / 2
        g[[22, 24]] += place - g[[4, 6]]                            # the stick goes with him
        g[[4, 6]] = place
        g[7:11] = 0, np.sin(half), 0, np.cos(half)
        g[[11, 13]] = (to[0] - at[0]) / .1
        g[15], g[17], g[19] = state[0, 2], state[0, 4], state[0, 5]
        g[20:22], g[36:38] = self.keys[3:5], u[:2]
        self.extra[GOALIE, :2], self.extra[GOALIE, 11] = u[6:8], state[0, 3]

    def slide(self):
        """A hundredth of a second of the puck: the air and the ice slow it, and it falls. It does not bounce."""
        p, v = self.f[4:7], self.f[7:10]
        pace = float(np.linalg.norm(v))
        v *= 1 - .01 * (SLOWS + BRAKES * max(pace - FAST, 0) / max(pace, 1e-6))
        if p[1] > FLOOR + .001 or v[1] > .05:
            v[1] -= .01 * G
        p += .01 * v
        if p[1] < FLOOR:
            p[1], v[1] = FLOOR, 0
