from __future__ import annotations

import numpy as np

import phl_brains.ctu.roster.team.value_lawly_reflex as reflex


class Review:
    """One accumulator per goalie slot. Use reset() once per shift."""

    def reset(self):
        self.pending = reflex.Delay(recheck=self.profile != "direct")
        self.quick = reflex.Early()
        self.tick = 0
        self.slot = None
        self.rows = []

    def command(self, frame, k, base, saving, elapsed):
        if self.slot is None:
            self.slot = k
        if k != self.slot or self.tick != elapsed or k not in (4, 9):
            raise ValueError("Expected each 30 Hz keeper packet from the same end")
        self.tick += {0: 3, 3: 4, 7: 3}[elapsed % 10]
        prior = self.pending.accepted
        loss = self.pending.dropped
        act = base
        if self.profile != "review":
            act = self.quick.issue(elapsed, frame, k, base, (0, int(saving)), self.models, self.threshold)
        intent = bool(act[11] and frame.b[k, 20] < 0.5 and (act[3] > 0.5))
        candidate = self.pending.offer(
            act, frame.b[k], elapsed, lambda: reflex.forecast(self.models, frame, k)
        )
        self.sent = self.pending.accepted > prior
        self.declined = self.pending.dropped > loss
        self.early = self.quick.action is not None
        self.changed = not np.array_equal(candidate, base)
        if self.log and (self.changed or self.sent or self.declined or self.early or intent):
            self.rows.append(
                (
                    elapsed,
                    k,
                    int(saving),
                    int(intent),
                    int(self.pending.pending is not None),
                    int(self.sent),
                    int(self.declined),
                    int(self.early),
                    int(self.changed),
                    float(base[11]),
                    float(candidate[11]),
                    self.quick.action[1] if self.early else -1,
                )
            )
        return candidate
