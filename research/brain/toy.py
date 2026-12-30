"""A toy rink and a small network with the same shapes as rink.py and net.py. They test the learning code, nothing else.

The toy knows no sticks, bumps or bounces: skaters are points that turn and push, a blade that touches the puck drags it
along, a blade that swings throws it. Nothing that is learned here is hockey, but every part of the learning loop is used.
"""

import math

import torch
from torch import nn

from research.brain.see import NET, SEATS
from research.teamplay import FEATURES

STATE = ("puck", "body", "flag", "hand", "roles", "body3", "flag3")
DT, MOUTH = 1 / 30, 1.75


def right(front):
    return torch.stack((front[..., 1], -front[..., 0]), -1)


class Rink:
    """n small games side by side. After a goal a row stands still until reset() gives it a new start."""

    def __init__(self, n, device="cpu", seed=0):
        self.n, self.device = n, torch.device(device)
        zeros = lambda *shape: torch.zeros(n, *shape, device=self.device)
        self.puck, self.body, self.flag, self.hand = zeros(6), zeros(10, 13), zeros(10, 7), zeros(10)
        self.roles, self.goal = zeros(10).long(), zeros().long()
        self.old = torch.zeros(3, n, 10, 20, device=self.device)         # the last three states, a ring
        self.reach = zeros(10, 2)                                        # the blade seen from the body: right, ahead
        self.turn = 0

    @property
    def body3(self):
        return self.old[self.turn, ..., :13]

    @property
    def flag3(self):
        return self.old[self.turn, ..., 13:]

    def reset(self, rows, starts):
        for k in ("puck", "body", "flag", "hand", "roles"):
            getattr(self, k)[rows] = starts[k].to(getattr(self, k))
        self.goal[rows] = 0
        now, was = (torch.cat((starts[a], starts[b]), -1).float() for a, b in (("body", "flag"), ("body3", "flag3")))
        for k in range(3):
            self.old[(self.turn + k) % 3, rows] = was + (now - was) * k / 3
        front, tip = starts["body"][..., 4:6], starts["body"][..., [7, 9]] - starts["body"][..., :2]
        self.reach[rows] = torch.stack(((tip * right(front)).sum(-1), (tip * front).sum(-1)), -1)

    def step(self, controls):
        u = torch.zeros(self.n, 10, 8, device=self.device)
        u[:, list(SEATS)] = controls.reshape(self.n, 8, 8).float()
        here, live = self.roles > 0, self.goal == 0
        self.old[self.turn] = torch.cat((self.body, self.flag), -1)
        self.turn = (self.turn + 1) % 3
        b, puck = self.body.clone(), self.puck.clone()
        at, v, front, tank = b[..., :2], b[..., 2:4], b[..., 4:6], b[..., 6]

        # skating: strafe turns, drive pushes, the skates hold sideways
        slide = u[..., 3] > .5
        sprint = (u[..., 2] > .5) & ~slide & (tank > torch.where(self.flag[..., 0] > .5, 0., .25))
        a = u[..., 0] * torch.where(slide, 3., 1.8) * DT
        front = front * a.cos()[..., None] + right(front) * a.sin()[..., None]
        ahead, side = (v * front).sum(-1), (v * right(front)).sum(-1)
        ahead = ahead + DT * (u[..., 1] * torch.where(sprint, 9., 5.) - (.5 + 3 * (u[..., 4] > .5)) * ahead)
        v = front * ahead[..., None] + right(front) * (side * torch.where(slide, .97, .7))[..., None]
        at = at + v * DT
        at = torch.stack((at[..., 0].clamp(-22, 22), at[..., 1].clamp(-46, 46)), -1)
        tank = (tank + DT * torch.where(sprint, -.7, .1)).clamp(0, 1)

        # the goalie is a post that follows the puck
        g = torch.stack((puck[:, 0].clamp(-1.2, 1.2), torch.full_like(puck[:, 0], NET - .8)), -1)
        for slot, way in ((4, -1.), (9, 1.)):
            aim = g * g.new_tensor((1., way))
            at[:, slot] = at[:, slot] + (aim - at[:, slot]).clamp(-2 * DT, 2 * DT)
            v[:, slot], front[:, slot] = 0, front.new_tensor((0., -way))

        # the blade follows its aim, at most 7 m/s
        pitch, yaw = u[..., 6].deg2rad(), u[..., 7].deg2rad()
        want = torch.stack((2.5 * pitch.cos() * yaw.sin() - .5 * self.hand, 2.5 * pitch.cos() * yaw.cos() + .3), -1)
        go = want - self.reach
        go = go * (7 * DT / go.norm(dim=-1, keepdim=True).clamp(min=1e-6)).clamp(max=1)
        self.reach = self.reach + go
        tip = at + right(front) * self.reach[..., :1] + front * self.reach[..., 1:]
        high = (1.5 - 2.5 * pitch.sin()).clamp(min=.076)
        swing = (tip - b[..., [7, 9]]) / DT

        # a blade on the ice drags the puck along, two blades share it
        p, w = puck[:, [0, 2]], puck[:, [3, 5]]
        near = here & (high < .3) & ((tip - p[:, None]).norm(dim=-1) < .6)
        near[:, [4, 9]] = False
        pull = .5 * (swing + 8 * (tip - p[:, None]) - w[:, None])
        w = .99 * w + (pull * near[..., None]).sum(1) / near.sum(1).clamp(min=1)[:, None]
        w = w * (30 / w.norm(dim=-1, keepdim=True).clamp(min=1e-6)).clamp(max=1)
        q = p + w * DT
        for slot in (4, 9):
            hit = here[:, slot] & ((at[:, slot] - q).norm(dim=-1) < .55)
            w = torch.where(hit[:, None], -.2 * w, w)
            q = torch.where(hit[:, None], p, q)
        over = (q[:, 1].abs() > NET) & (p[:, 1].abs() <= NET) & (q[:, 0].abs() < MOUTH)
        box = q.new_tensor((22.3, 46.3))
        w = torch.where(q.abs() > box, -.2 * w, w)
        q = q.clamp(-box, box)

        self.goal = torch.where(live & over, q[:, 1].sign().long(), self.goal)
        zero = torch.zeros_like(high)
        body = torch.cat((at, v, front, tank[..., None], torch.stack((tip[..., 0], high, tip[..., 1]), -1),
                          torch.stack((swing[..., 0], zero, swing[..., 1]), -1)), -1)
        flag = torch.stack((sprint, slide, u[..., 4] > .5, zero > 1, u[..., 0], u[..., 1], u[..., 5]), -1).float()
        there = (live[:, None] & here)[..., None]
        self.body, self.flag = torch.where(there, body, self.body), torch.where(there, flag, self.flag)
        new = torch.stack((q[:, 0], puck[:, 1] * 0 + .076, q[:, 1], w[:, 0], puck[:, 1] * 0, w[:, 1]), -1)
        self.puck = torch.where(live[:, None], new, puck)

    def state(self):
        return {k: getattr(self, k) for k in ("puck", "body", "flag", "hand", "roles", "goal", "old", "reach")} | {
            "turn": torch.tensor(self.turn)}

    def load(self, state):
        for k, v in state.items():
            setattr(self, k, int(v) if k == "turn" else v.to(self.device).clone())


def starts(line, goalie, rng, near=12., carry=.5):
    """Made up starts. line: n, 2, the skaters of red and blue. goalie: n, bool. The puck lies 3 m to `near` m in front of a
    net. In a share `carry` of them it is on the blade of a skater who comes towards that net, as fast as 6 m/s."""
    n, dev, rows = len(line), line.device, torch.arange(len(line), device=line.device)
    rand = lambda *shape: torch.rand(n, *shape, generator=rng, device=dev)
    seat = torch.arange(10, device=dev)
    roles = ((seat % 5 < 4) & (seat % 5 < line[:, seat // 5])).long()
    roles = torch.where(seat % 5 == 4, 3 * (goalie & (line.sum(-1) > 0))[:, None], roles)
    way = torch.where(seat < 5, 1., -1.)                                # red attacks +z
    who = torch.where(seat % 5 < 4, rand(10) * (roles > 0), -1.).argmax(-1)
    has = rand() < carry
    end = torch.where(has, way[who], torch.where(rand() < .5, -1., 1.))
    puck = torch.zeros(n, 6, device=dev)
    puck[:, 0], puck[:, 1], puck[:, 2] = 10 * rand() - 5, .076, end * (NET - 3 - (near - 3) * rand())
    at, turn = puck[:, None, [0, 2]] + 10 * rand(10, 2) - 5, 2 * math.pi * rand(10)
    net = torch.stack((-puck[:, 0], end * NET - puck[:, 2]), -1)
    turn[rows, who] = torch.where(has, torch.atan2(net[:, 0], net[:, 1]) + .4 * rand() - .2, turn[rows, who])
    front = torch.stack((turn.sin(), turn.cos()), -1)
    hand = torch.where(rand(10) < .5, -1., 1.)
    tip = right(front) * (-.5 * hand)[..., None] + front * 2.3
    at[rows, who] = torch.where(has[:, None], puck[:, [0, 2]] - tip[rows, who], at[rows, who])
    v = torch.zeros(n, 10, 2, device=dev)
    v[rows, who] = front[rows, who] * (6 * rand() * has)[:, None]
    puck[:, [3, 5]] = v[rows, who]
    keep = seat % 5 == 4
    at = torch.where(keep[:, None], torch.stack((0 * way, -way * (NET - .8)), -1), at)
    front = torch.where(keep[:, None], torch.stack((0 * way, way), -1), front)
    zero = torch.zeros(n, 10, device=dev)
    tip = at + tip
    body = torch.cat((at, v, front, 1 + zero[..., None], torch.stack((tip[..., 0], zero + .076, tip[..., 1]), -1),
                      torch.stack((v[..., 0], zero, v[..., 1]), -1)), -1)
    there = (roles > 0).float()
    body, flag = body * there[..., None], torch.zeros(n, 10, 7, device=dev)
    old = body.clone()
    old[..., :2] -= .1 * body[..., 2:4]
    old[..., [7, 9]] -= .1 * body[..., 2:4]
    return dict(puck=puck, body=body, flag=flag, hand=hand * there, roles=roles, body3=old, flag3=flag)


def scales():
    """One number for each of the 152 sensors that brings it near 1."""
    out = []
    for name in FEATURES:
        k = name.split(".")[-1]
        far = k in ("right", "ahead", "distance", "x", "z", "stick_right", "stick_ahead", "stick_gap", "puck_gap", "gap",
                    "pressure", "threat", "mate_gap", "time", "remaining")
        one = name in ("wall.right", "wall.ahead", "stamina", "hand", "attack_right", "attack_ahead", "close_control")
        fast = k in ("vr", "vf", "speed", "rise", "closing")
        out.append(1. if one else 10. if far else 5. if fast else 1.)
    return torch.tensor(out)


class Small(nn.Module):
    """A little network with the interface of net.py: start, act and evaluate, four tokens (feet, yaw, pitch, roll)."""

    YAW, PITCH = 15., (37., 55.)

    def __init__(self, width=64, seed=0):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.width, self.sizes = width, (72, 13, 2, 1)
            self.me, self.them = nn.Linear(88, width), nn.Linear(24, width // 2)
            self.mix = nn.Linear(width + 2 * (width // 2) + 9, width)
            self.memory = nn.GRUCell(width, width)
            self.team = nn.Linear(2 * width, width)
            self.word = nn.ModuleList(nn.Embedding(n, width) for n in self.sizes)
            self.pick = nn.ModuleList(nn.Linear(width, n) for n in self.sizes)
            self.good = nn.Sequential(nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))
            for h in (*self.pick, self.good[2]):
                nn.init.orthogonal_(h.weight, .01), nn.init.zeros_(h.bias)
        self.register_buffer("scale", scales(), persistent=False)

    def start(self, n, device=None):
        return torch.zeros(n, 4, self.width, device=device or self.scale.device)

    def read(self, obs):
        x = obs.clamp(-60, 60) / self.scale
        x = torch.cat((x, torch.tanh(4 * x)), -1)
        them = torch.cat((x[..., 44:152].unflatten(-1, (9, 12)), x[..., 196:].unflatten(-1, (9, 12))), -1)
        here = obs[..., 46::12] < 100                                    # the distance of each of the nine others
        e = torch.relu(self.them(them)) * here[..., None]
        x = torch.cat((torch.tanh(self.me(torch.cat((x[..., :44], x[..., 152:196]), -1))), e.amax(-2), e.sum(-2) / 3, here), -1)
        return torch.tanh(self.mix(x))

    def forward(self, obs, roles, memory, fresh=None):
        """Thoughts and value of the skaters who are there (T, S, ...), and who they are. Nobody computes empty places."""
        T, B = obs.shape[:2]
        there = (roles > 0).flatten(1)
        crew = there.any(0).nonzero()[:, 0]
        on, m, x, out = there[:, crew, None].float(), memory.flatten(0, 1)[crew], self.read(obs.flatten(1, 2)[:, crew]), []
        for t in range(T):
            if fresh is not None:
                m = m * ~fresh[t][crew // 4][:, None]
            m = self.memory(x[t], m) * on[t]
            out.append(m)
        x = torch.stack(out)
        team = torch.zeros(T, B, self.width + 1, device=x.device).index_add(1, crew // 4, torch.cat((x * on, on), -1))
        line = (team[..., :-1] / team[..., -1:].clamp(min=1))[:, crew // 4]
        x = torch.tanh(self.team(torch.cat((x, line), -1)))
        return x, self.good(x)[..., 0], crew, torch.zeros_like(memory).flatten(0, 1).index_copy(0, crew, m).view_as(memory)

    def scores(self, x, tokens):
        out = []
        for k, pick in enumerate(self.pick):
            out.append(pick(x).log_softmax(-1))
            x = x + self.word[k](tokens[..., k])
        return out

    @torch.no_grad()
    def act(self, obs, roles, memory, style=None, heat=1., generator=None, keep=None):
        x, good, crew, memory = self(obs[None], roles[None], memory)
        x, tokens, logp = x[0], [], []
        for k, pick in enumerate(self.pick):
            z = pick(x).log_softmax(-1)
            u = torch.rand(z.shape, generator=generator, device=z.device).clamp(1e-9, 1 - 1e-7)
            t = (z - heat * torch.log(-torch.log(u))).argmax(-1)
            if keep is not None:
                t = torch.where(keep[0].flatten(0, 1)[crew, k], keep[1].flatten(0, 1)[crew, k], t)
            tokens.append(t), logp.append(z.gather(-1, t[..., None])[..., 0])
            x = x + self.word[k](t)
        full = lambda a: torch.zeros(len(obs) * 4, *a.shape[1:], dtype=a.dtype, device=a.device).index_copy(0, crew, a).unflatten(0, (-1, 4))
        tokens = torch.stack(tokens, -1)
        return full(self.decode(tokens)), full(tokens), full(torch.stack(logp, -1)), full(good[0]), memory

    def decode(self, tokens):
        feet, yaw, pitch, roll = tokens.unbind(-1)
        return torch.stack((feet // 24 - 1., feet // 8 % 3 - 1, feet // 4 % 2, feet // 2 % 2, feet % 2, 0 * roll,
                            self.scale.new_tensor(self.PITCH)[pitch], yaw * self.YAW - 90), -1)

    def evaluate(self, obs, roles, memory, tokens, fresh=None, style=None, full=False):
        x, good, crew, memory = self(obs, roles, memory, fresh)
        tokens = tokens.flatten(1, 2)[:, crew]
        tables = self.scores(x, tokens)
        there = (roles > 0).flatten(1)[:, crew]
        logp = torch.cat([z.gather(-1, tokens[..., k:k + 1]) for k, z in enumerate(tables)], -1) * there[..., None]
        entropy = -sum((z.exp() * z).sum(-1) for z in tables) * there
        place = lambda a: a.new_zeros(len(obs), obs.shape[1] * 4, *a.shape[2:]).index_copy(1, crew, a).unflatten(1, (-1, 4))
        out = place(logp), place(entropy), place(good * there)
        return (*out, [place(z) for z in tables], memory) if full else out
