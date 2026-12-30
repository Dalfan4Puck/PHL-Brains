"""The house goalie for thousands of rinks at once: a small network that learned from the real one. PyTorch, on a processor or a graphics card.

    k = Keeper(4096, "cuda")                                      both goalies of every rink: slot 4 (red) and slot 9 (blue)
    k.reset(rows, puck, body, flag, hand, roles)                  rows: a mask of R. These rinks begin anew, the others keep their memory
    u = k.act(puck, body, flag, hand, roles, turn=, lateral=, dashed=, aim=)        R, 2, 12: his commands for the next decision

The arrays are those of README.md. His 12 commands: strafe (turn), drive, sprint, slide (down on his knees), brake, roll, pitch, yaw as for a
skater, then right pad, left pad, lean (turns his line of motion to the side) and dash (a push to the side on his knees).
turn, lateral and dashed (R, 10) are numbers of the rink that the contract lacks, aim (R, 10, 2) is where the wrists point now.
There is no loop over rinks and nothing waits for the card. BOXES says what stops a puck.
"""

import base64
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

NET, SLOTS, SEATS = 40.25924, (4, 9), (0, 1, 2, 3, 5, 6, 7, 8)
KEYS = ("strafe", "drive", "sprint", "slide", "brake", "roll", "pad one", "pad two", "lean", "dash")
PLACE = (0, 1, 2, 3, 4, 5, 8, 9, 10, 11)                        # where the ten keys stand among the twelve commands, 6 and 7 are the wrists
LOWEST, HIGHEST = (-1, -1, 0, 0, 0, 0, 0, 0, -1, -1), (1, 1, 1, 1, 1, 2, 1, 1, 1, 1)
STEP = 9., 14.                                                 # the most that he moves his wrists in one decision, in degrees
HIDDEN, PERSON, SIGHT, EACH = 64, 16, 48, 14
FILE = Path(__file__).with_name("keeper.json")
# What stops a puck. Right, up (from the ice) and front in his body frame: the middle and half the size of every box, first on his feet, then with the
# slide key down. A puck nearer than 0.152 m to a box is stopped. Both rows have four boxes, so the first repeats its own. Fitted on recorded swings at the
# real goalie, half of 484 starts. On the other half they miss 4 of 239 real stops on his feet and 39 of 699 with the slide key down.
BOXES = ((((0, .53, .10), (.51, .45, .25)), ((0, 1.16, .14), (.33, .45, .23)), ((0, .53, .10), (.51, .45, .25)), ((0, 1.16, .14), (.33, .45, .23))),
         (((0, .24, .26), (.65, .19, .30)), ((.80, .14, .22), (.27, .20, .14)), ((-.80, .14, .22), (.27, .20, .14)), ((0, 1.0, .13), (.38, .60, .24))))


class Copy(nn.Module):
    """Sight, a memory and one answer for every key."""

    def __init__(self, hidden=HIDDEN):
        super().__init__()
        self.person, self.enter = nn.Linear(EACH, PERSON), nn.Linear(SIGHT + 2 * PERSON, hidden)
        self.memory, self.out = nn.GRU(hidden, hidden), nn.Linear(2 * hidden, 3 * len(KEYS) + 2)
        # both goalies look at the rink as if they stood in the net at +z, and count metres out from the goal line
        end = torch.tensor([[-1.], [1.]])
        flip = lambda signs: torch.where(torch.tensor(signs) == 0, 1., end * torch.tensor([s if s else 1. for s in signs]))
        self.register_buffer("puck_by", flip([1, 0, -1, 1, 0, -1]), False)
        self.register_buffer("puck_to", torch.tensor([0, 0, NET, 0, 0, 0.]), False)
        self.register_buffer("body_by", flip([1, -1, 1, -1, 1, -1, 0, 1, 0, -1, 1, 0, -1]), False)
        self.register_buffer("body_to", torch.tensor([0, NET, 0, 0, 0, 0, 0, 0, 0, NET, 0, 0, 0]), False)
        red = torch.tensor([1.] * 4 + [0.] * 4)
        self.register_buffer("own", torch.stack((torch.stack((red, 1 - red), -1), torch.stack((1 - red, red), -1))), False)          # one of his own men, one of the others
        size = [8, 14, 1, 12, 12, 6, 14, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, .5, 1, 1, 1, 1] + [1, 4, 2, 1, 1, 1, 12] * 2 + [1, 1, 60, 60, 1, 1, 2]
        self.register_buffer("spin_by", 1 / torch.tensor(size, dtype=torch.float32), False)
        self.register_buffer("spin_mid", torch.tensor([1.4 if i == 12 else .1 if i == 22 else 0. for i in range(SIGHT)]), False)
        self.register_buffer("them_by", 1 / torch.tensor([8, 14, 6, 6, 1, 1, 3, 3, 1, 1, 1, 1, 1, 1.]), False)
        self.register_buffer("mine", torch.tensor(SLOTS), False)
        self.register_buffer("seats", torch.tensor(SEATS), False)

    def sight(self, puck, body, flag, hand, roles, turn, lateral, dashed, aim):
        """(..., 6), (..., 10, 13) and so on. Returns the numbers about puck and goalie (..., 2, SIGHT) and those of the skaters (..., 2, 8, EACH)."""
        P = torch.addcmul(self.puck_to, puck[..., None, :], self.puck_by)
        G, key = torch.addcmul(self.body_to, body.index_select(-2, self.mine), self.body_by), flag.index_select(-2, self.mine)
        x, y, o, vx, vy, vo = P.unbind(-1)
        hx, ho, hvx, hvo, fx, fo, bar, bx, by, bo, *_ = G.unbind(-1)
        side, turn, lateral, dashed = torch.stack((hand, turn, lateral, dashed), -1).index_select(-2, self.mine).unbind(-1)
        # where he wants to stand: between the net and the place where the puck will be in a moment
        speed, far, close = torch.hypot(vx, vo), torch.hypot(x, o), -vo
        lead = torch.minimum((far * (.28 / 6)).clamp(max=.28), 3.5 / speed.clamp(min=.01))
        ax, ao = torch.addcmul(x, vx, lead), torch.addcmul(o, vo, lead).clamp(min=.44)
        out = (1.17 + .021 * ao).clamp(1., 1.9)
        cx = (ax * out / ao.clamp(min=1.25)).clamp(-1.27, 1.27) * torch.where(ao > 20, (1.38 - ao / 46).clamp(.13, 1.), 1.)
        dx, do, qx, qo, gx, go = (torch.stack((cx, out, ax, ao, x, o), -1) - torch.stack((hx, ho, cx, out, hx, ho), -1)).unbind(-1)
        ex, eo = dx - .4 * hvx, do - .4 * hvo
        wide = torch.maximum(ex.abs(), .7 * eo.abs())
        q, near = torch.hypot(qx, qo).clamp(min=.05), 1 / (.3 + torch.hypot(gx, go))
        # a shot: when and where it reaches the goal line and him
        T = (torch.stack((o, go), -1) / torch.stack((close, close + hvo), -1).clamp(min=.5)).clamp(0., 1.8)
        H = (torch.addcmul(y[..., None], T, vy[..., None]) - 4.905 * T * T).clamp(min=.08)
        t, tb = T.unbind(-1)
        end, miss, eta = torch.addcmul(x, vx, t), torch.addcmul(gx, vx - hvx, tb), o / close.clamp(min=.1)
        shot = (close >= 4.5) & (go >= .34) & (o <= 27) & (eta <= 1.56) & (torch.addcmul(x, vx, eta).abs() <= 5.5)
        # ahead of him and to his side: the puck near by, the puck from his blade, his speed, the way to his place, the way left after 0.4 s, where to look, the puck's speed
        X = torch.stack((gx * near, x - bx, hvx, dx, ex, qx / q, vx), -1)
        O = torch.stack((go * near, o - bo, hvo, do, eo, qo / q, vo), -1)
        fx1, fo1 = fx[..., None], fo[..., None]
        ahead, across = torch.addcmul(X * fx1, O, fo1), torch.addcmul(X * fo1, O, fx1, value=-1)
        a, b = torch.exp(-miss * miss), torch.stack((shot, wide > .53), -1)
        spin = torch.cat((torch.stack((x, o, y, vx, vo, vy, speed, end, miss, a, near, hx, ho, fx, fo, turn, bar, lateral, dashed, cx, wide, side, by), -1), T, H, ahead, across, b,
                          aim.index_select(-2, self.mine), key[..., (0, 1, 6)]), -1)
        # the skaters, with their blades as seen from the puck
        K = torch.addcmul(self.body_to, body.index_select(-2, self.seats)[..., None, :, :], self.body_by[:, None])
        here = (roles.index_select(-1, self.seats) > 0).to(x)[..., None, :, None]
        blade, foot, net = K[..., (7, 9)] - P[..., None, (0, 2)], K[..., :2] - G[..., None, :2], K[..., :2]
        reach = torch.exp(-.5 * torch.stack((blade, foot, net), -2).square().sum(-1).sqrt())
        first = reach[..., :1] == reach[..., :1].amax(-2, True)
        them = torch.cat((K[..., :6], blade, reach, first, self.own.expand(*K.shape[:-1], 2)), -1)
        return ((spin - self.spin_mid) * self.spin_by).clamp(-5, 5), (them * self.them_by).clamp(-5, 5) * here

    def read(self, spin, them):
        own, others = them[..., -2:].unbind(-1)
        p = torch.relu(self.person(them)).mT @ torch.stack((own, others), -1)
        return torch.relu(self.enter(torch.cat((spin, p.flatten(-2)), -1)))

    def forward(self, spin, them, h=None):
        """Whole stretches for learning: time, goalies, numbers. Returns the scores of the ten keys (..., 10, 3), the wrists and the memory."""
        x = self.read(spin, them)
        y, h = self.memory(x, h)
        z = self.out(torch.cat((x, y), -1))
        return z[..., :-2].unflatten(-1, (len(KEYS), 3)), z[..., -2:], h


class Keeper:
    def __init__(self, n, device="cpu", file=FILE):
        self.n, self.device = n, torch.device(device)
        self.net = (file if isinstance(file, Copy) else load(file)).to(self.device).eval()
        t = lambda a: torch.tensor(a, device=self.device, dtype=torch.float32)
        self.lowest, self.highest, self.step, self.low, self.high = t(LOWEST), t(HIGHEST), t(STEP), t((-25., -92.5)), t((80., 92.5))
        self.h, self.aim = torch.zeros(1, 2 * n, self.net.memory.hidden_size, device=self.device), torch.zeros(n, 10, 2, device=self.device)
        self.aim[..., 0] = 48

    def reset(self, rows, *_, **__):
        """rows: a mask of R."""
        rows = torch.as_tensor(rows, device=self.device)
        if rows.dtype != torch.bool:
            rows = torch.zeros(self.n, dtype=torch.bool, device=self.device).index_fill(0, rows.long(), True)
        self.h = self.h * ~rows[:, None].expand(self.n, 2).reshape(1, -1, 1)

    @torch.no_grad()
    def act(self, puck, body, flag, hand, roles, turn=None, lateral=None, dashed=None, aim=None):
        turn, lateral, dashed = (torch.full_like(hand, k) if a is None else a for a, k in ((turn, 0.), (lateral, 0.), (dashed, 9.)))
        spin, them = self.net.sight(puck.float(), body.float(), flag.float(), hand.float(), roles, turn.float(), lateral.float(), dashed.float(), self.aim if aim is None else aim.float())
        key, wrist, self.h = self.net(spin.flatten(0, 1)[None], them.flatten(0, 1)[None], self.h)
        u = torch.minimum(key[0].argmax(-1) + self.lowest, self.highest)
        now = (self.aim if aim is None else aim.float()).index_select(-2, self.net.mine).flatten(0, 1)
        to = torch.minimum(torch.maximum(now + wrist[0].clamp(-1, 1) * self.step, self.low), self.high)
        if aim is None:
            self.aim = self.aim.index_copy(1, self.net.mine, to.view(self.n, 2, 2))
        return torch.cat((u[:, :6], to, u[:, 6:]), -1).view(self.n, 2, 12)


# ------------------------------------------------------------------ the numbers of the network as a text file

def save(net, file=FILE, **about):
    pack = {k: [list(v.shape), base64.b64encode(v.detach().cpu().numpy().astype("<f2").tobytes()).decode()] for k, v in net.state_dict().items()}
    Path(file).write_text(json.dumps(dict(about, hidden=net.memory.hidden_size, numbers=pack), indent=1) + "\n", encoding="utf-8", newline="\n")


def load(file=FILE):
    doc = json.loads(Path(file).read_text(encoding="utf-8"))
    net = Copy(doc["hidden"])
    net.load_state_dict({k: torch.from_numpy(np.frombuffer(base64.b64decode(b), "<f2").astype("f4").reshape(shape)) for k, (shape, b) in doc["numbers"].items()})
    return net.requires_grad_(False)
