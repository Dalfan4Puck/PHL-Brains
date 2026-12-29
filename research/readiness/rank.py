"""Compare early recognition at a fixed decision budget on public training games."""

import numpy as np
from pathlib import Path
import json
from phl_brains import FIELDS
from research.windup.run import compare
from .observations import signals


def logit(x, mean, scale, beta):
    return np.clip((x - mean) / scale, -4, 4) @ beta[1:] + beta[0]


def fit(x, y):
    # One preselected penalty. An unpenalised intercept keeps the fitted base rate.
    mean = x.mean(0)
    scale = np.maximum(x.std(0), 0.015)
    a = np.column_stack([np.ones(len(x)), np.clip((x - mean) / scale, -4, 4)])
    reg = np.diag([0] + [16] * x.shape[1])
    beta = np.zeros(a.shape[1])
    beta[0] = np.log(y.mean() / (1.0 - y.mean()))
    for _ in range(20):
        p = 1.0 / (1.0 + np.exp(-np.clip(a @ beta, -35, 35)))
        h = (a.T * (p * (1 - p))) @ a + reg
        delta = np.linalg.solve(h, a.T @ (p - y) + reg @ beta)
        beta -= delta / max(1.0, np.abs(delta).max())
    return mean, scale, beta


def top(q, n):
    if not 0 <= n <= len(q):
        raise ValueError("Invalid count")
    order = np.argsort(-q, kind="stable")
    mask = np.zeros(len(q), bool)
    mask[order[:n]] = True
    return mask


def threshold(q, n):
    if n <= 0 or n >= len(q):
        raise ValueError("Need a partial set")
    s = np.sort(q)
    return 0.5 * (s[-n] + s[-n - 1])


def count(d, mask):
    follow = mask & (d[:, 2] > 0)
    ids = np.unique(d[follow][:, [0, 2]], axis=0)
    fast = np.unique(d[follow & (d[:, 3] > 0)][:, [0, 2]], axis=0)
    return dict(frames=int(mask.sum()), positive=int(follow.sum()), releases=len(ids), hard=len(fast))


def ap(q, y):
    order = np.argsort(-q, kind="stable")
    a = y[order]
    # Ties share the precision at the end of their group.
    end = np.r_[q[order][1:] != q[order][:-1], True]
    cumulative = np.cumsum(a)[end]
    return float(
        np.sum(np.diff(np.r_[0, cumulative]) * cumulative / (np.flatnonzero(end) + 1)) / max(1, y.sum())
    )


def read():
    """Small fitted ranker. Never re-fit on the games you want to judge."""
    values = json.loads(Path(__file__).with_name("model.json").read_bytes())
    model = tuple(np.array(values[key], float) for key in ("mean", "scale", "beta"))
    if (
        tuple(a.shape for a in model) != ((49,), (49,), (50,))
        or not all(np.isfinite(a).all() for a in model)
        or np.min(model[1]) <= 0
    ):
        raise ValueError("Invalid ranker")
    return model, values["cutoff"]


def assess(x, ranker):
    """One observation. None is outside the fitted domain. Return a score and a flag."""
    if not compare(x)[1]:
        return None
    model, cutoff = ranker
    z = np.array([[x[k] for k in FIELDS[:41]]], float)
    v = float(logit(signals(z), *model)[0])
    return 1.0 / (1.0 + np.exp(-v)), v > cutoff
