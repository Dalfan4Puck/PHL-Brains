from __future__ import annotations

from dataclasses import dataclass

import torch

import phl_brains.ctu.roster.response as response
import phl_brains.ctu.roster.vocabulary as vocabulary
from phl_brains.ctu.roster.actions import discretize
from phl_brains.ctu.roster.adjust import grade
from phl_brains.ctu.roster.controller import commands
from phl_brains.ctu.roster.starts import estimate


@dataclass(frozen=True)
class Selection:
    strength: float = 0.91
    prior: float = 0.14
    echo: float = 0.16
    transition: float = 0.52
    span: float = 0.66
    magnitude: float = 0.0
    plan: float = 0.0
    candidates: int = 6


class Motion:
    def reset(self):
        self.overlap = None

    def resolve(self, actor, moves):
        if not actor.forecasts:
            raise ValueError("Contact forecasts needed")
        x = actor.hist[-1]
        phi = actor.angles if actor.angles is not None else estimate(x[12:14])
        state = torch.from_numpy(x)
        plans = torch.from_numpy(commands(moves.numpy(), 1))
        inputs = response.inputs(state[None], torch.tensor(phi, dtype=torch.float32)[None], plans[None])
        ratings = torch.stack(
            [grade(net(*inputs)[0], state, False, 0, None, actor.profile) for net in actor.forecasts]
        )
        return ratings.mean(0) - actor.profile.spread * ratings.std(0, unbiased=False)

    @torch.inference_mode()
    def apply(self, actor, h, ref):
        d = actor.decisions[-1]
        if d["request"] not in ("retain", "exit"):
            self.reset()
            return actor.last
        c = self.cfg
        net = self.net
        context, z, logit, size, roll = net.encode(h, ref)
        trust = logit.sigmoid()[0]
        weight = c.strength * min(1.0, 1.88 * float(trust))
        if weight < 0.07:
            self.reset()
            return actor.last
        prior = z[0] - c.prior * net.frequency.log()
        values, idx = prior.topk(c.candidates)
        n = len(idx)
        clips = net.decode(h, ref, context, idx)
        first = vocabulary.origin(h, ref)
        path = torch.cat([first[:, None].expand(n, -1, -1), clips], 1)
        width = vocabulary.excursion(path[:, :, 0]) * 2.0
        turns = vocabulary.excursion(path[:, :, 3]) * 4.0
        odds = values - c.span * ((width - size).abs() + 0.12 * (turns - roll).abs())
        odds = odds + c.magnitude * torch.minimum(width, 1.25 * size)
        if self.overlap is not None:
            cost = (clips[:, :4] - self.overlap[:4]).abs() / net.scale
            odds = odds - c.transition * cost.mean((1, 2))
            clips[:, :8] = torch.lerp(clips[:, :8], self.overlap, c.echo)
        base = torch.from_numpy(actor.last.copy())
        plans = base[None].expand(n, -1, -1).clone()
        plans[:, :, net.pos] = torch.lerp(base[:, net.pos][None], clips, weight)
        plans = discretize(plans)
        if c.plan > 0:
            grades = self.resolve(actor, plans)
            odds = odds + c.plan * grades
        best = int(odds.argmax())
        self.overlap = clips[best, 4:].clone()
        d.update(carryStyle="gesture-" + str(int(idx[best])), styleWeight=round(weight, 5))
        return plans[best].numpy()
