from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

import phl_brains.ctu.roster.aim_net as api
import phl_brains.ctu.roster.goal_window as goal_window
import phl_brains.ctu.roster.keeper_chance as keeper_chance
import phl_brains.ctu.roster.setup_control as setup_control
import phl_brains.ctu.roster.through as through
from phl_brains.ctu.roster.starts import estimate

k = "allFour"

q = 6.0


@dataclass(frozen=True)
class Preference:
    goal: float = 0.38
    distance: float = 0.085
    placement: float = 0.15
    raised: float = 0.21
    wide: float = 0.07
    centre: float = 0.18
    quick: float = 0.055
    quality: float = 0.12
    doubt: float = 0.24
    penalty: float = 0.005
    margin: float = 0.024
    full: bool = True
    complete: bool = False
    preparation: str = ""
    screening: str = ""
    allowance: float = 0.0
    contrast: float = 0.0


PROFILES = {
    "place": Preference(
        goal=0.38,
        distance=0.085,
        placement=0.15,
        raised=0.21,
        wide=0.07,
        centre=0.18,
        quick=0.055,
        quality=0.12,
        doubt=0.24,
        penalty=0.005,
        margin=0.024,
        full=True,
        complete=False,
        preparation="",
        screening="",
        allowance=0.0,
        contrast=0.0,
    ),
    "lift": Preference(
        goal=0.25,
        distance=0.065,
        placement=0.16,
        raised=0.44,
        wide=0.068,
        centre=0.22,
        quick=0.07,
        quality=0.08,
        doubt=0.13,
        penalty=0.002,
        margin=0.012,
        full=True,
        complete=False,
        preparation="",
        screening="",
        allowance=0.0,
        contrast=0.0,
    ),
    "passage": Preference(
        goal=0.34,
        distance=0.085,
        placement=0.18,
        raised=0.28,
        wide=0.12,
        centre=0.26,
        quick=0.074,
        quality=0.22,
        doubt=0.13,
        penalty=0.002,
        margin=0.008,
        full=True,
        complete=False,
        preparation="",
        screening="",
        allowance=0.0,
        contrast=0.0,
    ),
    "corners": Preference(
        goal=0.32,
        distance=0.065,
        placement=0.22,
        raised=0.19,
        wide=0.24,
        centre=0.25,
        quick=0.075,
        quality=0.12,
        doubt=0.13,
        penalty=0.003,
        margin=0.013,
        full=True,
        complete=False,
        preparation="",
        screening="",
        allowance=0.0,
        contrast=0.0,
    ),
    "secure": Preference(
        goal=0.55,
        distance=0.13,
        placement=0.1,
        raised=0.14,
        wide=0.06,
        centre=0.11,
        quick=0.05,
        quality=0.09,
        doubt=0.34,
        penalty=0.006,
        margin=0.045,
        full=True,
        complete=False,
        preparation="",
        screening="",
        allowance=0.0,
        contrast=0.0,
    ),
    "power": Preference(
        goal=0.4,
        distance=0.1,
        placement=0.11,
        raised=0.13,
        wide=0.065,
        centre=0.14,
        quick=0.23,
        quality=0.09,
        doubt=0.16,
        penalty=0.002,
        margin=0.01,
        full=True,
        complete=False,
        preparation="",
        screening="",
        allowance=0.0,
        contrast=0.0,
    ),
    "physical": Preference(
        goal=0.38,
        distance=0.085,
        placement=0.15,
        raised=0.21,
        wide=0.07,
        centre=0.18,
        quick=0.055,
        quality=0.0,
        doubt=0.24,
        penalty=0.005,
        margin=0.024,
        full=True,
        complete=False,
        preparation="",
        screening="",
        allowance=0.0,
        contrast=0.0,
    ),
    "open": Preference(
        goal=0.26,
        distance=0.06,
        placement=0.1,
        raised=0.16,
        wide=0.08,
        centre=0.2,
        quick=0.05,
        quality=0.47,
        doubt=0.19,
        penalty=0.004,
        margin=0.013,
        full=True,
        complete=False,
        preparation="",
        screening="",
        allowance=0.0,
        contrast=0.0,
    ),
    "near": Preference(
        goal=0.38,
        distance=0.085,
        placement=0.15,
        raised=0.21,
        wide=0.07,
        centre=0.18,
        quick=0.055,
        quality=0.12,
        doubt=0.15,
        penalty=0.005,
        margin=0.009,
        full=False,
        complete=False,
        preparation="",
        screening="",
        allowance=0.0,
        contrast=0.0,
    ),
    "finish": Preference(
        goal=0.38,
        distance=0.085,
        placement=0.15,
        raised=0.21,
        wide=0.07,
        centre=0.18,
        quick=0.055,
        quality=0.12,
        doubt=0.24,
        penalty=0.005,
        margin=0.024,
        full=True,
        complete=True,
        preparation="",
        screening="",
        allowance=0.0,
        contrast=0.0,
    ),
    "direct1": Preference(
        goal=0.26,
        distance=0.06,
        placement=0.1,
        raised=0.16,
        wide=0.08,
        centre=0.2,
        quick=0.05,
        quality=1.0,
        doubt=0.19,
        penalty=0.004,
        margin=0.013,
        full=True,
        complete=False,
        preparation="",
        screening="",
        allowance=0.0,
        contrast=0.0,
    ),
    "direct2": Preference(
        goal=0.26,
        distance=0.06,
        placement=0.1,
        raised=0.16,
        wide=0.08,
        centre=0.2,
        quick=0.05,
        quality=2.0,
        doubt=0.19,
        penalty=0.004,
        margin=0.013,
        full=True,
        complete=False,
        preparation="",
        screening="",
        allowance=0.0,
        contrast=0.0,
    ),
    "direct4": Preference(
        goal=0.26,
        distance=0.06,
        placement=0.1,
        raised=0.16,
        wide=0.08,
        centre=0.2,
        quick=0.05,
        quality=4.0,
        doubt=0.19,
        penalty=0.004,
        margin=0.013,
        full=True,
        complete=False,
        preparation="",
        screening="",
        allowance=0.0,
        contrast=0.0,
    ),
    "direct8": Preference(
        goal=0.26,
        distance=0.06,
        placement=0.1,
        raised=0.16,
        wide=0.08,
        centre=0.2,
        quick=0.05,
        quality=8.0,
        doubt=0.19,
        penalty=0.004,
        margin=0.013,
        full=True,
        complete=False,
        preparation="",
        screening="",
        allowance=0.0,
        contrast=0.0,
    ),
    "arc": Preference(
        goal=0.26,
        distance=0.06,
        placement=0.1,
        raised=0.56,
        wide=0.08,
        centre=0.35,
        quick=0.05,
        quality=2.0,
        doubt=0.19,
        penalty=0.004,
        margin=0.013,
        full=True,
        complete=False,
        preparation="",
        screening="",
        allowance=0.0,
        contrast=0.0,
    ),
    "lifted": Preference(
        goal=0.26,
        distance=0.06,
        placement=0.1,
        raised=0.8,
        wide=0.08,
        centre=0.5,
        quick=0.05,
        quality=4.0,
        doubt=0.19,
        penalty=0.004,
        margin=0.013,
        full=True,
        complete=False,
        preparation="",
        screening="",
        allowance=0.0,
        contrast=0.0,
    ),
    "angled": Preference(
        goal=0.26,
        distance=0.06,
        placement=0.1,
        raised=0.54,
        wide=0.08,
        centre=0.3,
        quick=0.05,
        quality=4.0,
        doubt=0.19,
        penalty=0.004,
        margin=0.013,
        full=True,
        complete=False,
        preparation="",
        screening="",
        allowance=0.0,
        contrast=0.0,
    ),
    "high": Preference(
        goal=0.26,
        distance=0.06,
        placement=0.1,
        raised=0.87,
        wide=0.08,
        centre=0.57,
        quick=0.05,
        quality=2.0,
        doubt=0.19,
        penalty=0.004,
        margin=0.013,
        full=True,
        complete=False,
        preparation="",
        screening="",
        allowance=0.0,
        contrast=0.0,
    ),
    "loose": Preference(
        goal=0.26,
        distance=0.06,
        placement=0.1,
        raised=0.49,
        wide=0.08,
        centre=0.12,
        quick=0.05,
        quality=3.0,
        doubt=0.19,
        penalty=0.004,
        margin=0.013,
        full=True,
        complete=False,
        preparation="",
        screening="",
        allowance=0.0,
        contrast=0.0,
    ),
    "upside": Preference(
        goal=0.26,
        distance=0.06,
        placement=0.1,
        raised=1.26,
        wide=0.08,
        centre=0.72,
        quick=0.05,
        quality=6.0,
        doubt=0.19,
        penalty=0.004,
        margin=0.013,
        full=True,
        complete=False,
        preparation="",
        screening="",
        allowance=0.0,
        contrast=0.0,
    ),
    "bounded": Preference(
        goal=0.26,
        distance=0.06,
        placement=0.1,
        raised=0.16,
        wide=0.08,
        centre=0.2,
        quick=0.05,
        quality=1.0,
        doubt=0.19,
        penalty=0.004,
        margin=0.013,
        full=True,
        complete=False,
        preparation="",
        screening="bounded",
        allowance=0.0,
        contrast=0.0,
    ),
    "reserve": Preference(
        goal=0.26,
        distance=0.06,
        placement=0.1,
        raised=0.16,
        wide=0.08,
        centre=0.2,
        quick=0.05,
        quality=1.0,
        doubt=0.19,
        penalty=0.004,
        margin=0.013,
        full=True,
        complete=False,
        preparation="",
        screening="reserve",
        allowance=0.0,
        contrast=0.0,
    ),
    "height": Preference(
        goal=0.26,
        distance=0.06,
        placement=0.1,
        raised=0.16,
        wide=0.08,
        centre=0.2,
        quick=0.05,
        quality=1.0,
        doubt=0.19,
        penalty=0.004,
        margin=0.013,
        full=True,
        complete=False,
        preparation="",
        screening="height",
        allowance=0.0,
        contrast=0.0,
    ),
    "range": Preference(
        goal=0.26,
        distance=0.06,
        placement=0.1,
        raised=0.16,
        wide=0.08,
        centre=0.2,
        quick=0.05,
        quality=1.0,
        doubt=0.19,
        penalty=0.004,
        margin=0.013,
        full=True,
        complete=False,
        preparation="",
        screening="range",
        allowance=0.0,
        contrast=0.0,
    ),
    "spread": Preference(
        goal=0.26,
        distance=0.06,
        placement=0.1,
        raised=0.16,
        wide=0.08,
        centre=0.2,
        quick=0.05,
        quality=1.0,
        doubt=0.19,
        penalty=0.004,
        margin=0.013,
        full=True,
        complete=False,
        preparation="",
        screening="spread",
        allowance=0.0,
        contrast=0.0,
    ),
    "readout": Preference(
        goal=0.38,
        distance=0.085,
        placement=0.15,
        raised=0.21,
        wide=0.07,
        centre=0.18,
        quick=0.055,
        quality=1.0,
        doubt=0.24,
        penalty=0.005,
        margin=0.024,
        full=True,
        complete=False,
        preparation="",
        screening="",
        allowance=0.0,
        contrast=4.0,
    ),
    "field": Preference(
        goal=0.38,
        distance=0.085,
        placement=0.15,
        raised=0.21,
        wide=0.07,
        centre=0.18,
        quick=0.055,
        quality=1.0,
        doubt=0.24,
        penalty=0.005,
        margin=0.024,
        full=True,
        complete=False,
        preparation="",
        screening="",
        allowance=0.12,
        contrast=4.0,
    ),
    "channel": Preference(
        goal=0.38,
        distance=0.085,
        placement=0.15,
        raised=0.34,
        wide=0.07,
        centre=0.18,
        quick=0.055,
        quality=1.0,
        doubt=0.24,
        penalty=0.005,
        margin=0.024,
        full=True,
        complete=False,
        preparation="",
        screening="",
        allowance=0.19,
        contrast=3.0,
    ),
    "upright": Preference(
        goal=0.38,
        distance=0.085,
        placement=0.15,
        raised=0.48,
        wide=0.07,
        centre=0.18,
        quick=0.055,
        quality=1.0,
        doubt=0.24,
        penalty=0.005,
        margin=0.024,
        full=True,
        complete=False,
        preparation="",
        screening="",
        allowance=0.11,
        contrast=4.0,
    ),
    "rangeWide": Preference(
        goal=0.38,
        distance=0.085,
        placement=0.15,
        raised=0.27,
        wide=0.07,
        centre=0.18,
        quick=0.055,
        quality=1.0,
        doubt=0.24,
        penalty=0.005,
        margin=0.024,
        full=True,
        complete=False,
        preparation="",
        screening="",
        allowance=0.27,
        contrast=5.0,
    ),
    "limited": Preference(
        goal=0.38,
        distance=0.085,
        placement=0.15,
        raised=0.21,
        wide=0.07,
        centre=0.18,
        quick=0.055,
        quality=1.0,
        doubt=0.24,
        penalty=0.005,
        margin=0.024,
        full=True,
        complete=False,
        preparation="",
        screening="",
        allowance=0.18,
        contrast=6.0,
    ),
    "allFour": Preference(
        goal=0.38,
        distance=0.085,
        placement=0.15,
        raised=0.21,
        wide=0.07,
        centre=0.18,
        quick=0.055,
        quality=4.0,
        doubt=0.24,
        penalty=0.005,
        margin=0.024,
        full=True,
        complete=False,
        preparation="",
        screening="",
        allowance=0.15,
        contrast=0.0,
    ),
}


@dataclass(frozen=True)
class Screen:
    alternatives: tuple
    height: float
    centre: float
    goal: float
    caution: float = 0.12


SCREENS = {
    "bounded": Screen(alternatives=("direct4",), height=0.026, centre=0.022, goal=0.03, caution=0.12),
    "reserve": Screen(alternatives=("direct4",), height=0.065, centre=0.045, goal=0.05, caution=0.12),
    "height": Screen(
        alternatives=("direct4", "lifted", "high"), height=0.025, centre=0.019, goal=0.05, caution=0.12
    ),
    "range": Screen(
        alternatives=("direct2", "direct4", "lifted", "high"),
        height=0.056,
        centre=0.038,
        goal=0.045,
        caution=0.12,
    ),
    "spread": Screen(
        alternatives=("direct4", "lifted", "angled", "high", "upside"),
        height=0.075,
        centre=0.045,
        goal=0.06,
        caution=0.35,
    ),
}


def response(p, x, model, history=None):
    """Map the conditional crossing distribution to a secondary estimate.

    Location frequencies are learned from real physical shots. The model
    of human games accepts trajectory estimates, so these bins are a
    proxy. It is ignored outside the observed range of goalie poses.
    """
    keeper = goal_window.visible(x[None])[0]
    if torch.count_nonzero(x[-8:-6]) == 0 or keeper[1] < 0 or keeper[1] > 6.5 or (keeper[0].abs() > 5.0):
        return None
    z = p[..., api.N :]
    xs = p.new_tensor(api.X).repeat(api.NY)
    ys = p.new_tensor(api.Y).repeat_interleave(api.NX)

    def predict(k):
        return p[..., api.ix(k)].mean(0)[..., None].expand(-1, api.GRID)

    q = torch.stack(
        [
            predict("origin"),
            predict("depth"),
            xs.expand(len(p[0]), -1),
            ys.expand(len(p[0]), -1),
            predict("speed"),
            predict("forward"),
            predict("timing"),
        ],
        -1,
    )
    query = torch.cat([q, keeper[None, None].expand(*q.shape[:-1], -1)], -1)
    if isinstance(model, keeper_chance.Lookahead):
        if history is None or history.shape != (16, 108) or (not torch.equal(x, history[-1])):
            raise ValueError("The goalie estimate needs a continuous history")
        score = model(history[None], query.reshape(1, -1, 13)).reshape(query.shape[:2])
    else:
        score = model(query)
    return (z * score).sum(-1) * p[..., api.ix("goal")]


def imagine(x, side=None, offset=0.85):
    """Change the goalie channels actually read by the trajectory estimator."""
    if x.shape != (16, 108) or side not in (None, -1, 1):
        raise ValueError("Unknown goalie treatment")
    k = goal_window.visible(x)
    out = x.clone()
    if side is None:
        k[:, [0, 2]] *= -1.0
    else:
        k = k[-1:].expand(len(k), -1).clone()
        k[:, 0] = side * offset
        k[:, 2:4] = 0.0
    a, b = x[:, 52:54].T
    scale = a * a + b * b
    if (scale < 0.8).any():
        raise ValueError("Missing local frame")
    for i, j, w, h, unit in [(96, 97, k[:, 0], -k[:, 1], 2.0), (98, 99, k[:, 2], k[:, 3], 5.0)]:
        out[:, i] = (b * w + a * h) / (scale * unit)
        out[:, j] = (b * h - a * w) / (scale * unit)
    out[:, 106:] = k[:, 4:]
    out[:, 96:100].clamp_(-3.0, 3.0)
    return out


def condition(p, observed, model, history, preference):
    """Contrast the same trajectories under two views of a single goalie."""
    if observed is None or not preference.contrast or (not preference.quality):
        return observed
    if history is None:
        raise ValueError("Goalie comparison needs visible motion")
    mirrored = imagine(history)
    other = response(p, mirrored[-1], model, mirrored)
    if other is None:
        return observed
    return observed + preference.contrast * (observed - other) * 0.5


def criterion(p, quality, c):
    val = lambda key: p[..., api.ix(key)]
    cells = p[..., api.N :].reshape(*p.shape[:-1], api.NY, api.NX)
    hard = val("goal")
    lateral = hard * (cells[..., 0] + cells[..., -1]).sum(-1)
    up = hard * cells[..., 1:, :].sum((-2, -1))
    low = hard * cells[..., 0, 2]
    anywhere = hard * (1.0 - cells[..., 0, 1:-1].sum(-1))
    q = 0.0 if quality is None else quality
    return (
        c.goal * hard
        + c.distance * val("longGoal")
        + c.quality * q
        + c.placement * (0.63 * val("away") + 0.37 * anywhere)
        + c.raised * (0.58 * val("raised") + 0.42 * up)
        + c.wide * (0.58 * val("edge") + 0.42 * lateral)
        - c.centre * (0.63 * val("lowCentre") + 0.37 * low)
        + c.quick * val("quick")
        + 0.048 * val("aimed")
        + 0.025 * val("online").clamp(0.0, 1.0)
        + 0.017 * val("released")
    )


def guard(p, proposed, quality, c):
    ref, change = select(p, proposed, None, PROFILES["physical"])
    if quality is None:
        return (ref, change)
    rule = SCREENS[c.screening]
    plans = [select(p, proposed, quality, PROFILES[k]) for k in rule.alternatives]
    cells = p[..., api.N :].reshape(*p.shape[:2], api.NY, api.NX)
    goal = p[..., api.ix("goal")]
    upper = 0.58 * p[..., api.ix("raised")] + 0.42 * goal * cells[..., 1:, :].sum((-2, -1))
    low = 0.63 * p[..., api.ix("lowCentre")] + 0.37 * goal * cells[..., 0, 2]

    def lower(v):
        delta = v - v[:, ref : ref + 1]
        return delta.mean(0) - rule.caution * delta.std(0, unbiased=False)

    eligible = (lower(upper) >= -rule.height) & (lower(-low) >= -rule.centre) & (lower(goal) >= -rule.goal)
    score = lower(quality)
    best = (ref, change)
    for j, value in plans:
        if eligible[j] and score[j] > score[best[0]]:
            best = (j, value)
    return best


def select(p, proposed, quality, c):
    if (
        p.ndim != 3
        or p.shape[1:] != (through.COUNT, api.N + api.GRID)
        or (not torch.isfinite(p).all())
        or (quality is not None and (quality.shape != p.shape[:2] or not torch.isfinite(quality).all()))
    ):
        raise ValueError("Incomplete shot forecast")
    if c.complete:
        return (1, 0.0)
    if c.screening:
        return guard(p, proposed, quality, c)
    values = criterion(p, quality, c)
    gain = values - values[:, :1]
    movement = through.scale(proposed[:, :8, 5:] - proposed[0, :8, 5:])
    cost = torch.from_numpy(np.sqrt(np.mean(movement**2, axis=1).sum(-1))).to(gain)
    benefit = gain.mean(0) - c.doubt * gain.std(0, unbiased=False) - c.penalty * cost
    if not c.full:
        benefit[cost > 1.1] = -torch.inf
    if c.allowance:
        ref, baseline = select(p, proposed, None, PROFILES["physical"])
        if quality is None:
            return (ref, baseline)
        cells = p[..., api.N :].reshape(*p.shape[:2], api.NY, api.NX)
        hard = p[..., api.ix("goal")]
        upper = 0.58 * p[..., api.ix("raised")] + 0.42 * hard * cells[..., 1:, :].sum((-2, -1))
        low = 0.63 * p[..., api.ix("lowCentre")] + 0.37 * hard * cells[..., 0, 2]

        def lower(v):
            change = v - v[:, ref : ref + 1]
            return change.mean(0) - 0.15 * change.std(0, unbiased=False)

        ok = (
            (lower(upper) >= -c.allowance)
            & (lower(hard) >= -0.75 * c.allowance)
            & (lower(-low) >= -0.43 * c.allowance)
        )
        benefit[~ok] = -torch.inf
        j = int(benefit.argmax())
        if benefit[j] < c.margin and (not ok[0]):
            return (ref, baseline)
    j = int(benefit.argmax())
    delta = float(benefit[j])
    return (j if delta >= c.margin else 0, delta)


class Finisher:
    def __getattr__(self, key):
        return getattr(self.player, key)

    def reset(self, *args, **kwargs):
        self.suffix = None
        return self.player.reset(*args, **kwargs)

    @torch.inference_mode()
    def predict(self, history, phi, u, eta):
        candidates = through.choices(u, self.bank)
        mask = torch.arange(len(candidates))[None] > 0
        pieces = api.features(
            torch.from_numpy(history[None]),
            torch.as_tensor(phi, dtype=torch.float32)[None],
            torch.from_numpy(candidates[None]),
            torch.tensor([eta]),
            self.body.forecasts,
            mask,
        )
        y = torch.stack([net(*pieces)[0] for net in self.aim_models])
        weighted = None
        if self.config.quality:
            context = None
            if isinstance(self.quality, keeper_chance.Lookahead) or self.config.contrast:
                context = torch.from_numpy(np.stack(list(self.body.hist)[-31::2]))
            weighted = response(y, torch.from_numpy(history[-1]), self.quality, context)
            weighted = condition(y, weighted, self.quality, context, self.config)
        j, change = select(y, candidates, weighted, self.config)
        return (candidates[j], j, change)

    @torch.inference_mode()
    def decide(self):
        a = self.body
        if a.queue:
            return self.player.decide()
        phi = None if a.angles is None else a.angles.copy()
        if self.config.preparation and self.suffix is None:
            issued = setup_control.choose(self.player, self.preparation, self.config.preparation)
        else:
            issued = self.player.decide()
        state = a.decisions[-1]
        if self.suffix is not None:
            wrist, self.suffix = (self.suffix, None)
            if state["request"] != "shoot":
                state["follows"] = True
                return through.amend(a, wrist)
        if "swing" not in state:
            return issued
        if state["request"] != "shoot" or not 1 <= state["eta"] <= 4:
            raise ValueError("Invalid shooting plan")
        x = np.stack(list(a.hist)[-7:])
        if phi is None:
            phi = estimate(x[-1, 12:14])
        u = through.initial(a, issued)
        q, j, gain = self.predict(x, phi, u, state["eta"])
        state.update(ending=j, endingKind=through.NAMES[j], estimatedGain=round(gain, 6))
        if not j:
            return issued
        self.suffix = q[4:8, 5:].copy()
        if np.array_equal(q[:4], u[:4]):
            return issued
        return through.amend(a, q[:4, 5:])
