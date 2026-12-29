from __future__ import annotations

import numpy as np
import torch

import phl_brains.ctu.roster.team.tactics as tactics
import phl_brains.ctu.roster.team.value_data as data
import phl_brains.ctu.roster.team.value_fit as fit
import phl_brains.ctu.roster.team.value_inputs as vi
import phl_brains.ctu.roster.team.value_nets as nets
import phl_brains.ctu.roster.team.value_outcomes as evidence
import phl_brains.ctu.roster.team.value_pass as outlets
import phl_brains.ctu.roster.team.value_release as releases

ACTIONS = ("carry", "hold", "handle", "pass", "shoot")


def human(models, observation):
    ensemble, calibration = models
    a = [torch.from_numpy(observation[k]) for k in ("x", "tokens", "valid", "mates")]
    raw = fit.average([m(*a) for m in ensemble])
    intent, to, future = fit.adjusted(raw, calibration)
    return (intent.softmax(-1).numpy(), nets.attention(to, a[-1]).numpy(), future.sigmoid().numpy())


def weights(style, values, temperature=0.009):
    """Map private action odds multipliers to the available alternatives."""
    factors = {} if style is None else dict(style)
    if not set(factors) <= set(ACTIONS):
        raise ValueError("Unknown action preference")
    if not all((np.isfinite(v) and v >= 0 for v in factors.values())):
        raise ValueError("Action preferences must be finite and nonnegative")
    adjusted = {
        name: float(score + temperature * np.log(factors.get(name, 1.0)))
        for name, score in values.items()
        if factors.get(name, 1.0) > 0.0
    }
    if not adjusted or not all((np.isfinite(v) for v in adjusted.values())):
        raise ValueError("No valid tactical choice")
    order = list(adjusted)
    z = np.asarray(list(adjusted.values()))
    odds = np.exp((z - z.max()) / temperature)
    p = odds / odds.sum()
    return (adjusted, {k: float(v) for k, v in zip(order, p)}, order[int(z.argmax())])


def _ranked_options(pass_models, menu, i, scores, receiver, mates):
    if menu.moves.shape != (len(menu.options), 34) or menu.state.shape != (32,):
        raise ValueError("Pass state and candidates must come from options.evaluate")
    recipient = np.array([opt.receiver for opt in menu.options], int)
    if (
        any((p.actor != i for p in menu.options))
        or (recipient < 0).any()
        or (recipient >= len(mates)).any()
        or (not mates[recipient].all())
    ):
        raise ValueError("An offer cannot reach that teammate")
    state = torch.as_tensor(menu.state[None], dtype=torch.float32)
    moves = torch.as_tensor(menu.moves[None], dtype=torch.float32)
    predicted = outlets.predict(pass_models, state, moves)
    _, native = outlets.decide(predicted)
    expected = predicted.mean(0)[0].numpy()
    remain = float(evidence.utility(expected[0]))
    result = []
    for j, (value, who) in enumerate(zip(native[0].numpy(), recipient)):
        est = dict(zip(evidence.METRICS, expected[j + 1].tolist()))
        quality = np.log((0.22 + est["secure"]) / 0.68)
        offer = np.log((0.18 + receiver[who] * mates.sum()) / 1.18)
        intent = np.log((0.012 + scores["pass"]) / 0.038)
        advantage = value + 0.005 * quality + 0.0022 * offer + 0.0023 * np.clip(intent, -1.5, 1.5)
        result.append(
            dict(
                receiver=int(who),
                value=float(advantage),
                paired=float(value),
                human=float(receiver[who]),
                delivery=est["delivered"],
                secure=est["secure"],
                continued=est["continued"],
                stolen=est["stolen"],
                mistake=est["mistake"],
                nextShot=est["shot"],
                futureGoal=est["futureGoal"],
                progress=est["advance"],
            )
        )
    return (result, remain)


def _carry(future):
    return (
        future["goalFor"]
        - future["goalAgainst"]
        + 0.026 * (future["shotFor"] - future["shotAgainst"])
        + 0.021 * future["control"]
        - 0.025 * future["stolen"]
        + 0.013 * future["advance"]
        + 0.014 * future["entry"]
        - 0.045 * future["breach"]
    )


def _ranked_launches(model, shots, puck, scene, i, age, scores, future, keep):
    records = np.stack([p.record(puck) for p in shots])
    n = len(records)
    s = np.broadcast_to(scene, (n, *scene.shape))
    result = releases.offers(model, records, np.full(n, scene[i, 0]), s, np.full(n, i), age)
    ranked = []
    intent = 0.003 * np.log((scores["shoot"] + 0.006) / 0.022).clip(-1.5, 2.0)
    for j, q in enumerate(records[:, 0]):
        goal, threat, blocked, keeper, regain = result["conditional"][j]
        outcome = goal + 0.026 * threat + 0.016 * regain - 0.022 * blocked
        fallback = 0.32 * keep - 0.017 * (0.5 + future["stolen"])
        expected = q * outcome + (1.0 - q) * fallback
        relative = expected - keep + intent
        ranked.append(
            dict(
                value=float(relative),
                quality=float(q),
                goalIfReleased=float(goal),
                xg=float(result["shotValue"][j]),
                onNet=float(result["onNet"][j]),
                threat=float(threat),
                blocked=float(blocked),
                keeper=float(keeper),
                regain=float(regain),
                eta=float(result["eta"][j]),
                clearance=float(result["clear"][j]),
                width=float(result["x"][j]),
                height=float(result["height"][j]),
            )
        )
    return ranked


class Policy:
    @torch.inference_mode()
    def choose(self, frame, y, i, menu, shots, style, age):
        i = int(i)
        if not 0 <= i < 10 or not np.isfinite(age) or age < 0:
            raise ValueError("Invalid actor or observation age")
        scene = np.asarray(y["s"], "f")
        observed = vi.local(frame.f[None], frame.b[None, i], scene[None], [i], [age])
        action, recipient, forecast = human(self.read, observed)
        if getattr(self, "adaptive", None) is not None:
            return self.adaptive.choose(
                frame, scene, i, menu, shots, style, age, observed, action, recipient, forecast
            )
        intent = dict(zip(ACTIONS, action[0].tolist()))
        future = dict(zip(data.FUTURE, forecast[0].tolist()))
        keep = _carry(future)
        opportunities = []
        mates = observed["mates"][0]
        if menu is not None and len(menu.options):
            opportunities, native = _ranked_options(self.passing, menu, i, intent, recipient[0], mates)
            keep = 0.52 * native + 0.48 * keep
        hypotheses = (
            _ranked_launches(self.launch, shots, frame.f[4:7], scene, i, age, intent, future, keep)
            if shots
            else []
        )
        values = {
            a: float(0.005 * np.log((intent[a] + 0.01) / (intent["carry"] + 0.01)))
            for a in ("carry", "hold", "handle")
        }
        indices = {}
        for name, options in (("pass", opportunities), ("shoot", hypotheses)):
            if options:
                best = int(np.argmax([p["value"] for p in options]))
                indices[name] = best
                values[name] = options[best]["value"]
        values, probs, chosen = weights(style, values)
        details = dict(
            intent=intent,
            future=future,
            carry=float(keep),
            passes=opportunities,
            shots=hypotheses,
            recipients=recipient[0].tolist(),
            indices=indices,
        )
        return tactics.Decision(chosen, indices.get(chosen, -1), values, probs, details)
