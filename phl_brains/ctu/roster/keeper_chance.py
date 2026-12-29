from __future__ import annotations

import torch
import torch.nn as nn

import phl_brains.ctu.roster.goal_window as original
import phl_brains.ctu.roster.keeper_track as track

MODES = ("geometry", "goalie", "shift", "context")


def extrapolated(x, path):
    if x.shape[-1] != 13 or path.shape[-1] != 9 or x.shape[:-1] != path.shape[:-1]:
        raise ValueError("Unmatched shot proposal and path estimate")
    ox, depth, w, h, speed, fwd, delay, gx, gd, vx, vz, slide, extension = x.unbind(-1)
    px, pd, pvx, pvz, low, reach, sx, sd, eta = path.unbind(-1)
    offset = (pd / depth.clamp(2.9, 27.0)).clamp(0.0, 1.0)
    at = w + (ox - w) * offset
    d = at - px
    sigma = sx.square() + sd.square() * ((ox - w) / depth.clamp_min(2.9)).square()
    scale = torch.sqrt(0.63**2 + sigma)
    within = torch.exp(-0.5 * (d / scale).square()) * 0.63 / scale
    return torch.stack(
        [
            px.abs(),
            (pd - 0.9) * 0.5,
            pvx.abs() / 4.0,
            pvz / 4.0,
            low,
            reach,
            d.abs(),
            sx,
            w * px,
            pvx * d / 4.0,
            within,
            torch.exp(-0.5 * (d / 0.63).square()),
            (px - ox).abs() / 7.0,
            eta - 0.55,
        ],
        -1,
    ).clamp(-4.0, 4.0)


def representation(x, path, mode):
    if mode not in MODES:
        raise ValueError("Unknown pose features")
    v = original.geometry(x, mode != "geometry")
    if mode in ("geometry", "goalie"):
        return v
    move = extrapolated(x, path)
    if mode == "shift":
        return torch.cat([v[..., :13], move], -1)
    q = v.clone()
    q[..., [19, 20, 23, 24]] = move[..., [6, 7, 10, 11]]
    q[..., [17, 18]] = (q[..., [17, 18]] + move[..., [4, 5]]) * 0.5
    return q


def path_query(forecasts, x):
    single = x.ndim == 2
    if single:
        x = x[:, None]
    pose, t = track.condition(forecasts, x)
    result = torch.cat([pose, t[..., None]], -1)
    return result[:, 0] if single else result


class Estimate(nn.Module):
    def forward(self, x, path):
        q = representation(x, path, self.mode)
        return (self.net.direct(q) + self.net.model(q)).squeeze(-1)


class Committee(nn.Module):
    def forward(self, x, path):
        return torch.stack([model(x, path).sigmoid() for model in self.models]).mean(0)


class Lookahead(nn.Module):
    def forward(self, history, x):
        if x.ndim != 3 or history.shape != (len(x), track.HISTORY, 108):
            raise ValueError("Need a recent history for every sequence of shots")
        h = track.features(history)
        projected = track.predict(self.forecast, h)
        return self.scorer(x, path_query(projected, x))
