from __future__ import annotations

import numpy as np
import torch

import phl_brains.ctu.roster.team.value_contact as contact
import phl_brains.ctu.roster.team.value_mixed as mixed
import phl_brains.ctu.roster.team.value_outcomes as outcomes
import phl_brains.ctu.roster.team.value_receiver as receiver
import phl_brains.ctu.roster.team.value_space as space

FEATURES = (
    "action",
    "legacy",
    "paired",
    "robust",
    "risk",
    "space",
    "opportunity",
    "cut",
    "control",
    "after",
    "turnover",
    "signedGain",
    "pressure",
    "support",
    "spacing",
    "quick",
    "frontal",
    "back",
    "timing",
    "aim",
    "bias",
)


def route(raw, high, base, stats, estimates, intent):
    """Rank stationary and moving recipients on a common goal-equivalent scale."""
    n = raw.shape[1]
    idx = slice(3, 3 + n)
    branch = base[:, idx]
    native = stats["native"][:, idx]
    legacy = stats["transfer"]
    direct = estimates["paired"]
    robust = estimates["robust"]
    uncertainty = estimates["uncertainty"]
    p = estimates["probability"]
    secure = p[:, :, receiver.C]
    held = p[:, :, receiver.R]
    chain = p[:, :, receiver.R + 2]
    possession = 0.48 * held + 0.52 * chain
    mistake = p[:, :, receiver.LABELS.index("mistake")] + p[:, :, receiver.R + 3]
    direction = torch.tanh(raw[:, :, 12])
    threat = estimates["route"]
    projection = raw[:, :, mixed.BASE : mixed.BASE + mixed.EXTRA]
    danger = projection[:, :, 6] / 8.0
    lift = projection[:, :, 0] / 9.0
    closing = projection[:, :, 15]
    room = projection[:, :, 16]
    pointer = torch.log((0.2 + raw[:, :, 34] * 3.0) / 1.2).clamp(-1.5, 1.5)
    timing = torch.log((intent[:, 3:4] + 0.012) / 0.038).clamp(-1.4, 1.7).expand_as(secure)
    prior = 0.0025 * timing + 0.0024 * pointer
    share = 0.64 + 0.22 * high
    value = (1.0 - share) * branch + share * estimates["value"] + prior
    scale = torch.stack(
        [
            0.22 * native,
            0.17 * legacy,
            0.27 * direct,
            0.21 * robust,
            0.25 * uncertainty,
            0.17 * threat,
            0.14 * lift * chain,
            0.14 * danger * mistake,
            0.015 * (secure - 0.45),
            0.024 * (possession - 0.26),
            0.016 * (mistake - 0.16),
            0.005 * direction,
            0.009 * closing,
            0.013 * room,
            0.013 * direction * closing,
            0.004 * high,
            0.005 * high * direction.clamp_min(0.0),
            0.005 * high * (-direction).clamp_min(0.0),
            0.0025 * timing,
            0.0025 * pointer,
            torch.full_like(secure, 0.004),
        ],
        -1,
    )
    if scale.shape[-1] != len(FEATURES):
        raise ValueError("Changed outlet calibration features")
    return (value, scale)


def adjust(prior, features, coefficient):
    return prior + (features * coefficient).sum(-1)


class Link:
    @torch.inference_mode()
    def select(self, frame, scene, i, menu, targets, age, v, stats, base):
        n = len(targets)
        if n == 0:
            raise ValueError("Missing teammates")
        stage = menu.state[None]
        high = np.array([hasattr(x, "high") for x in menu.options], dtype="f")
        carrier = mixed.context(stage, v["intent"].numpy(), v["future"].numpy())
        u = np.repeat(frame.b[None, i], n, 0)
        p = np.repeat(frame.f[None, 4:10], n, 0)
        s = np.broadcast_to(scene, (n, *scene.shape))
        moves = menu.moves
        projection = space.proposed(self.space, p, u, s, np.full(n, i), targets, moves, age)
        mechanics = contact.descriptors(p, u, s, targets, moves, age)
        cues = mixed.descriptors(
            np.repeat(stage, n, 0), moves, v["passes"][0, :, -1].numpy(), high, projection
        )
        raw = torch.from_numpy(np.concatenate([cues, mechanics], -1)[None])
        marked = torch.from_numpy(high[None])
        z = receiver.predict(self.models, torch.from_numpy(carrier), raw, marked)
        prior, features = route(raw, marked, base, stats, z, v["intent"])
        merit = adjust(prior, features, self.coefficient)[0]
        stats["pass"] = z["probability"][:, :, : len(outcomes.METRICS)]
        stats["transfer"] = z["paired"]
        details = []
        for j, row in enumerate(z["probability"][0].tolist()):
            details.append(
                dict(
                    high=bool(high[j]),
                    retained=row[receiver.R],
                    nextPlay=row[receiver.R + 1],
                    chain=row[receiver.R + 2],
                    counter=row[receiver.R + 3],
                    gained=row[receiver.R + 4],
                    route=float(z["route"][0, j]),
                    receiptNoise=float(z["uncertainty"][0, j]),
                )
            )
        return (merit, details)
