"""What a brain sees: the 152 sensors of the whole-line hook for all skaters of many rinks at once. PyTorch, any device.

    obs = look(rink)                                                              # R, 2, 4, 152
    obs = look(puck, body, flag, hand, roles, body3, flag3, time, remaining)      # the same from arrays

The arrays are those of point 1 in README.md. body3 and flag3 are the same arrays three decisions earlier, because
a skater sees everybody else 0.1 s late. time and remaining are in seconds, one number or one for each rink.
[side, skater] are red 0 to 3 and blue 5 to 8. The order of the sensors is research.teamplay.FEATURES.
tests/test_brain.py compares every number with the frozen code of the hook on 240 made-up moments. In half of them the puck is near a blade.
"""

import torch

NET, FAR = 40.25924, 120.0
SEATS = (0, 1, 2, 3, 5, 6, 7, 8)
SELF, OTHERS, EACH = 44, 9, 12                  # the 152: 44 about me, the puck and the rink, then 9 others with 12 each
BLANK = (0., 0., FAR, 0., 0., 0., 0., 0., FAR, FAR, 0., 0.)


def board(p):
    """Distance to the rounded boards and the direction to them. p: ..., 2"""
    box = p.new_tensor((9., 33.))
    out = p - p.clamp(-box, box)
    far = out.norm(dim=-1)
    h = p.abs() - box
    side = h[..., 0] > h[..., 1]
    sign = torch.where(p < 0, -1., 1.)
    flat = torch.stack((side * sign[..., 0], ~side * sign[..., 1]), -1)
    n = torch.where((far == 0)[..., None], flat, out / far.clamp(min=1e-4)[..., None])
    return 13.5 - h.amax(-1).clamp(max=0) - far, n


def look(puck, body=None, flag=None, hand=None, roles=None, body3=None, flag3=None, time=None, remaining=None):
    if body is None:
        return puck.look() if hasattr(puck, "look") else look(*(getattr(puck, k) for k in "puck body flag hand roles body3 flag3 time remaining".split()))
    R, seats = len(puck), list(SEATS)
    side = puck.new_tensor((1., 1., 1., 1., -1., -1., -1., -1.))
    me, sign, there = body[:, seats], flag[:, seats].to(puck), roles[:, seats] > 0
    at, v, front = me[..., 0:2], me[..., 2:4], me[..., 4:6]
    front = front / front.norm(dim=-1, keepdim=True).clamp(min=1e-4)
    right = torch.stack((front[..., 1], -front[..., 0]), -1)

    def turn(a, more=0):
        """A direction in the axes of the skater: right and ahead."""
        r, f = (right, front) if not more else (right[:, :, None], front[:, :, None])
        return (a * r).sum(-1), (a * f).sum(-1)

    disk, move = puck[:, None, [0, 2]], puck[:, None, [3, 5]]
    height, rise = puck[:, 1:2].expand(R, 8), puck[:, 4:5].expand(R, 8)
    tip, swing = me[..., 7:10], me[..., 10:13]
    vr, vf = turn(v)
    d = disk - at
    pr, pf = turn(d)
    far = d.norm(dim=-1)
    pvr, pvf = turn(move.expand(R, 8, 2))
    sr, sf = turn(tip[..., [0, 2]] - at)
    svr, svf = turn(swing[..., [0, 2]])
    gap = (puck[:, None, :3] - tip).norm(dim=-1)
    clock = [torch.as_tensor(t, dtype=puck.dtype, device=puck.device).reshape(-1, 1).expand(R, 8) for t in (time, remaining)]
    nets = []
    for way in (1, -1):
        g = torch.stack((-at[..., 0], way * side * NET - at[..., 1]), -1)
        nets += [*turn(g), g.norm(dim=-1)]
    wall, n = board(at)
    wr, wf = turn(n)

    # everybody else, three decisions ago
    p3, v3, tip3 = body3[..., 0:2], body3[..., 2:4], body3[..., 7:10]
    g = p3[:, None] - at[:, :, None]                                   # R, 8, 10, 2
    dist = g.norm(dim=-1)
    a, b = turn(g, 1)
    c, e = turn(v3[:, None].expand(R, 8, 10, 2), 1)
    s, u = turn(tip3[:, None][..., [0, 2]] - at[:, :, None], 1)
    reach = (tip3 - puck[:, None, :3]).norm(dim=-1)
    away = (p3 - puck[:, None, [0, 2]]).norm(dim=-1)
    wide = lambda z: z[:, None].expand(R, 8, 10)
    them = torch.stack((a, b, dist, wide(v3.norm(dim=-1)), c, e, s, u, wide(reach), wide(away),
                        wide(flag3[..., 3].to(puck)), wide((roles == 1).to(puck))), -1)
    here = (roles > 0)[:, None].expand(R, 8, 10)
    blank = puck.new_tensor(BLANK)
    them = torch.where(here[..., None], them, blank)
    team = torch.arange(10, device=puck.device) // 5
    mine = team[seats][:, None] == team
    skater = (torch.arange(10, device=puck.device) % 5 != 4) & here
    own = torch.arange(10, device=puck.device) == torch.tensor(seats, device=puck.device)[:, None]
    people, near, stick = [], [], []
    for who, k in ((mine & ~own, 3), (~mine, 4)):
        ok = who & skater
        order = torch.where(ok, dist, torch.inf).sort(dim=-1, stable=True)
        pick = order.indices[..., :k]
        rows = them.gather(2, pick[..., None].expand(*pick.shape, EACH))
        people.append(torch.where(torch.isfinite(order.values[..., :k])[..., None], rows, blank))
        near.append(order.values[..., 0].clamp(max=FAR))
        stick.append(torch.where(ok, wide(reach), FAR).amin(-1))
    keep = torch.tensor([9] * 4 + [4] * 4, device=puck.device), torch.tensor([4] * 4 + [9] * 4, device=puck.device)
    people += [them[:, torch.arange(8, device=puck.device), k][:, :, None] for k in keep]

    slip = (v - move).norm(dim=-1)
    first = torch.stack((*clock, v.norm(dim=-1), vr, vf, me[..., 6], sign[..., 0], sign[..., 1], sign[..., 2], sign[..., 3],
                         hand[:, seats].to(puck), at[..., 0] * side, at[..., 1] * side, right[..., 1] * side, front[..., 1] * side,
                         pr, pf, far, height, pvr, pvf, rise, move.norm(dim=-1).expand(R, 8), (d * (v - move)).sum(-1) / far.clamp(min=.05),
                         sr, sf, tip[..., 1], svr, svf, gap, *nets, wall, wr, wf, (v * n).sum(-1),
                         ((gap < .88) & (slip < 8) & (height < .5)).to(puck), near[1], stick[1], stick[0]), -1)
    out = torch.cat((first, torch.cat(people, 2).flatten(2)), -1)
    return (out * there[..., None]).view(R, 2, 4, SELF + OTHERS * EACH)


def compact(b):
    """The 48 numbers of each player in a match tape (T, 10, 48) as body, flag and hand. NumPy in and out."""
    import numpy as np
    from phl_brains.ctu.geometry import blade, body_axes
    there = b[..., 0:1] != 0
    front, (tip, move) = body_axes(b)[1], blade(b)
    body = np.concatenate((b[..., [4, 6, 11, 13]], front, b[..., [17]], tip, move), -1) * there
    return body.astype("f4"), (b[..., [19, 20, 21, 3, 36, 37, 35]] * there).astype("f4"), b[..., 1].astype("f4")
