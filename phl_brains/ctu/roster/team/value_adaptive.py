from __future__ import annotations

import numpy as np
import torch

import phl_brains.ctu.roster.team.tactics as tactics
import phl_brains.ctu.roster.team.value_actions as actions
import phl_brains.ctu.roster.team.value_arm_data as examples
import phl_brains.ctu.roster.team.value_credit as credit
import phl_brains.ctu.roster.team.value_data as data
import phl_brains.ctu.roster.team.value_outcomes as outcomes
import phl_brains.ctu.roster.team.value_release as releases


def _tensor(a):
    return torch.from_numpy(np.asarray(a, dtype="f"))


def _grip(model, frame, scene, i, age, style, merit, view):
    """A locked grip can reorder the retention choices without displacing
    the best pass or shot. Account for unequal player preference weights.
    """
    old = merit[:3].numpy()
    new = model.adjust(frame, scene, i, age, old, view)
    if model.locked and style is not None:
        factors = np.array([style.get(k, 1.0) for k in data.ACTIONS[:3]])
        eligible = factors > 0.0
        if eligible.any() and (not eligible.all() or np.ptp(factors) > 0):
            bonus = 0.009 * np.log(factors[eligible])
            offset = (old[eligible] + bonus).max() - (new[eligible] + bonus).max()
            new = new + offset
    return _tensor(new)


def _pass_inputs(i, menu, observed, pointer):
    if menu is None or not len(menu.options):
        return (np.zeros((1, 0, 49), "f"), np.zeros((1, 32), "f"), np.zeros((1, 0, 34), "f"), [])
    target = np.array([o.receiver for o in menu.options], int)
    if (
        any((p.actor != i for p in menu.options))
        or (target < 0).any()
        or (target >= 10).any()
        or (not observed["mates"][0, target].all())
        or (menu.moves.shape != (len(target), 34))
        or (menu.state.shape != (32,))
    ):
        raise ValueError("Unknown pass opportunity")
    state = np.repeat(menu.state[None], len(target), 0)
    x = examples.pass_features(menu.moves, state, pointer[0, target])
    return (x[None], menu.state[None], menu.moves[None], target)


def _flight_inputs(model, shots, frame, scene, i, age):
    if not shots:
        return (np.zeros((1, 0, 60), "f"), None, None)
    rows = np.stack([p.record(frame.f[4:7]) for p in shots])
    count = len(rows)
    own = np.repeat(frame.b[None, i], count, 0)
    puck = np.repeat(frame.f[None, 4:10], count, 0)
    scene = np.broadcast_to(scene, (count, *scene.shape))
    forecast = releases.offers(model, rows, own[:, 0], scene, np.full(count, i), age)
    x = examples.shot_features(rows, own, puck, forecast)
    return (x[None], rows, forecast)


def _passes(stats, rank, recipients, targets):
    result = []
    for j, who in enumerate(targets):
        item = dict(zip(outcomes.METRICS, stats["pass"][0, j].tolist()))
        info = rank[3 + j]
        result.append(
            dict(
                receiver=int(who),
                value=info["value"],
                paired=float(stats["transfer"][0, j]),
                human=float(recipients[0, who]),
                delivery=item["delivered"],
                secure=item["secure"],
                continued=item["continued"],
                stolen=item["stolen"],
                mistake=item["mistake"],
                nextShot=info["shot"],
                futureGoal=info["futureGoal"],
                progress=item["advance"],
                branchSecure=info["secure"],
                uncertainty=info["uncertainty"],
            )
        )
    return result


def _shots(records, forecast, rank):
    if records is None:
        return []
    options = []
    for j, info in enumerate(rank):
        goal, threat, blocked, keeper, regain = forecast["conditional"][j]
        options.append(
            dict(
                value=info["value"],
                quality=float(records[j, 0]),
                goalIfReleased=float(goal),
                xg=float(forecast["shotValue"][j]),
                onNet=float(forecast["onNet"][j]),
                threat=float(threat),
                blocked=float(blocked),
                keeper=float(keeper),
                regain=float(regain),
                eta=float(forecast["eta"][j]),
                clearance=float(forecast["clear"][j]),
                width=float(forecast["x"][j]),
                height=float(forecast["height"][j]),
                strong=info["strong"],
                nativeOnNet=info["onNet"],
                nativeThreat=info["threat"],
                nativeGoal=info["scored"],
                uncertainty=info["uncertainty"],
            )
        )
    return options


class Adaptive:
    @torch.inference_mode()
    def choose(self, frame, scene, i, menu, shots, style, age, observed, intent, pointer, future):
        from . import value_policy as policy

        ports, state, moves, targets = _pass_inputs(i, menu, observed, pointer)
        flights, proposal, projection = _flight_inputs(self.launch, shots, frame, scene, i, age)
        features = examples.context(observed["x"], intent, future)
        v = dict(
            view=_tensor(features),
            passes=_tensor(ports),
            shots=_tensor(flights),
            intent=_tensor(intent),
            future=_tensor(future),
            state=_tensor(state),
            moves=_tensor(moves),
        )
        stats = credit.compare(self.models, self.outlets, v)
        base, refs, code = credit.layer(stats, v)
        merit = credit.integrate(base, refs, code, self.calibration)[0]
        continuation = []
        if self.link is not None and len(targets):
            assigned, continuation = self.link.select(frame, scene, i, menu, targets, age, v, stats, base)
            merit[3 : 3 + len(targets)] = assigned
        calibrated = []
        if self.finish is not None and proposal is not None:
            selected = slice(3 + len(targets), None)
            scores, calibrated = self.finish.select(
                frame, scene, i, proposal, age, v, stats, base, merit[selected]
            )
            merit[selected] = scores
        if self.grip is not None:
            merit[:3] = _grip(self.grip, frame, scene, i, age, style, merit, features[0])
        estimates = stats["expected"][0]
        rank = [
            dict(zip(actions.LABELS, row), value=float(merit[j]), uncertainty=float(stats["noise"][0, j]))
            for j, row in enumerate(estimates.tolist())
        ]
        passing = _passes(stats, rank, pointer, targets)
        for option, details in zip(passing, continuation):
            option.update(details)
        shooting = _shots(proposal, projection, rank[3 + len(targets) :])
        for option, details in zip(shooting, calibrated):
            option.update(details)
        values = {name: rank[j]["value"] for j, name in enumerate(data.ACTIONS[:3])}
        indices = {}
        for name, options in (("pass", passing), ("shoot", shooting)):
            if options:
                choice = int(np.argmax([r["value"] for r in options]))
                indices[name] = choice
                values[name] = options[choice]["value"]
        values, probs, chosen = policy.weights(style, values)
        detail = dict(
            intent=dict(zip(data.ACTIONS, intent[0].tolist())),
            future=dict(zip(data.FUTURE, future[0].tolist())),
            recipients=pointer[0].tolist(),
            indices=indices,
            passes=passing,
            shots=shooting,
            carry=float(actions.rating(estimates[:1])[0]),
            retention=dict(zip(data.ACTIONS[:3], rank[:3])),
        )
        return tactics.Decision(chosen, indices.get(chosen, -1), values, probs, detail)
