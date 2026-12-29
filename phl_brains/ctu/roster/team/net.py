from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def norm(x):
    return x.square().sum(-1, keepdim=True).clamp_min(1e-08).sqrt()


def pressure_lanes(s, valid):
    """Gaps between current puck-to-receiver segments and opposing bodies and sticks.

    The moving variant extrapolates only visible motion for a short time.
    It is an input to the network, never a rule selecting a receiver.
    """
    pos, vel, tip = (s[..., 3:5], s[..., 5:7], s[..., 9:11])
    puck = s[..., 14:17:2]
    away = valid[:, None, :] & (s[:, :, None, 0] != s[:, None, :, 0])
    far = torch.full_like(away, 30.0, dtype=s.dtype)

    def closest(ray, body, motion, seconds):
        origin = puck[:, :, None]
        direction = ray[:, :, None]
        offset = body[:, None] - origin
        ratio = (
            (direction * offset).sum(-1, keepdim=True)
            / direction.square().sum(-1, keepdim=True).clamp_min(0.05)
        ).clamp(0.0, 1.0)
        delta = offset + motion[:, None] * ratio * seconds[:, :, None] - ratio * direction
        return torch.where(away, norm(delta).squeeze(-1), far).amin(-1, keepdim=True)

    ray = pos - puck
    eta = (norm(ray) / 16 + 0.12).clamp_max(1.5)
    course = ray + vel * eta.clamp_max(1.0)
    free = torch.zeros_like(eta)
    gaps = torch.cat(
        (
            closest(ray, pos, vel, free),
            closest(ray, tip, vel, free),
            closest(course, pos, vel, eta),
            closest(course, tip, vel, eta),
            closest(torch.zeros_like(ray), pos, vel, free),
            closest(torch.zeros_like(ray), tip, vel, free),
        ),
        dim=-1,
    )
    marking = norm(pos[:, :, None] - pos[:, None, :]).squeeze(-1)
    nearest = torch.where(away, marking, far).amin(-1, keepdim=True)
    return torch.cat((gaps, nearest), -1)


def geometry(s, valid):
    """Pair features in the attacking axes of the observing node."""
    team, role = (s[..., 0], s[..., 13].long())
    pos, v, front, tip = (s[..., i : i + 2] for i in (3, 5, 7, 9))
    sign = team[:, :, None, None]

    def gap(v):
        return sign * (v[:, None] - v[:, :, None])

    eq = team[:, :, None] == team[:, None, :]
    ally = eq & valid[:, None, :]
    own = torch.eye(s.shape[1], dtype=torch.bool, device=s.device)[None]
    rival = ~eq & valid[:, None, :]
    partner = ally & ~own & (role[:, None, :] != 3)
    defender = rival & (role[:, None, :] != 3)
    change = gap(pos)
    d = norm(change)
    rv = gap(v)
    drift = change + rv * 0.45
    blade = gap(tip)
    category = torch.stack(
        (
            eq,
            rival,
            own.expand_as(eq),
            role[:, None, :].expand_as(eq) == 1,
            role[:, None, :].expand_as(eq) == 2,
            role[:, None, :].expand_as(eq) == 3,
        ),
        -1,
    )
    edges = torch.cat(
        (
            change / 14.0,
            rv / 10.0,
            d / 18.0,
            1 / (d + 1),
            change / (d + 0.12),
            blade / 12.0,
            1 / (norm(blade) + 1),
            drift / 12.0,
            1 / (norm(drift) + 1),
            sign * front[:, None],
            category.float(),
        ),
        dim=-1,
    )
    lane = pressure_lanes(s, valid)
    counts = torch.stack(
        (
            partner.sum(-1),
            defender.sum(-1),
            (rival & (role[:, None, :] == 3)).sum(-1),
            (ally & (role[:, None, :] == 3)).sum(-1),
        ),
        -1,
    ).float()
    people = F.one_hot(role.clamp(0, 3), num_classes=4).float()[..., 1:]
    desc = torch.cat((people, lane.clamp_max(12) / 6.0, counts / 4.0), -1)
    return (desc, edges.clamp(-5, 5), partner, defender, lane)


class Interaction(nn.Module):
    """Self-attention with relative player geometry in each attention head."""

    def forward(self, x, relation, valid):
        b, n, w = x.shape
        q, k, v = self.keys(self.pre(x)).reshape(b, n, 3, self.h, self.size).permute(2, 0, 3, 1, 4)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.size)
        features = self.relative(relation)
        scores = scores + features[..., : self.h].permute(0, 3, 1, 2)
        a = scores.masked_fill(~valid[:, None, None, :], -10000.0).softmax(-1)
        extra = torch.einsum("bhij,bijd->bhid", a, features[..., self.h :])
        x = x + self.mix((torch.matmul(a, v) + extra).transpose(1, 2).reshape(b, n, w))
        return (x + self.ff(x)) * valid[..., None]


class Unit(nn.Module):
    def forward(self, x, s, valid=None):
        if valid is None:
            valid = s[..., 0] != 0
        b, n = valid.shape
        s = torch.where(valid[..., None], s, 0.0)
        head, g, partners, threats, lanes = geometry(s, valid)
        if not self.cfg["geometry_inputs"]:
            head = torch.cat((head[..., :3], torch.zeros_like(head[..., 3:10]), head[..., 10:]), -1)
        z = x.transpose(1, 2).reshape(b, n, -1)
        body = (self.temporal(z) + self.formation(head)) * valid[..., None]
        rel = self.edges(g)
        for layer in self.exchange:
            body = layer(body, rel, valid)
        h = self.out(body)
        feet = self.keyboard(h).reshape(b, n, 2, 23)
        shot = self.event(h)
        read = self.give(h)[:, :, None] + self.take(h)[:, None, :]
        choices = self.opts(torch.cat((read, rel), -1))
        return dict(
            future=self.direction(h).reshape(b, n, 3, 2),
            trend=self.trend(h).reshape(b, n, 3, 4),
            drive=feet[..., :9],
            buttons=feet[..., 9:14],
            face=feet[..., 14:],
            zone=shot[..., :4],
            soon=shot[..., 4:],
            recipient=choices[..., 0].masked_fill(~partners, -10000.0),
            threat=choices[..., 1].masked_fill(~threats, -10000.0),
            retain=choices[..., 2],
            flight=choices[..., 3:],
            players=valid,
            mates=partners,
            rivals=threats,
            room=lanes,
        )
