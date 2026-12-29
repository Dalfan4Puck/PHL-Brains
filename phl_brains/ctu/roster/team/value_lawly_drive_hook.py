from __future__ import annotations

import numpy as np

import phl_brains.ctu.roster.team.value_lawly_attach as shared
import phl_brains.ctu.roster.team.value_lawly_legal as host

DRIVE = (
    "lowExposure",
    "lowChange",
    "upperExposure",
    "upperPlan",
    "upperChange",
    "wireChange",
    "adjustment",
    "newDash",
    "margin",
    "plannedMode",
    "ordinary",
    "protected",
)


class Trial(shared.Trial):
    def begin(self, crew, play):
        super().begin(crew, play)
        self.moves = []
        self.ref.recovery.run = {}
        for k in self.keep:
            self.players[k].begin(play)

    def step(self, crew, frame, base):
        if (
            not self.enabled
            or int(frame.f[0]) != self.n
            or base.shape != (10, 12)
            or (not hasattr(crew, "recovery"))
            or (not hasattr(crew.recovery, "run"))
        ):
            raise ValueError("Use this shift's 30 Hz command and recovery availability")
        self.ref.recovery.run = crew.recovery.run
        elapsed = (10 * self.n + 1) // 3
        result = base
        for k, side in self.keep.items():
            if frame.b[k, 0] != side or frame.b[k, 2] != 1:
                raise ValueError("Shift roster changed")
            before = base[k]
            allowed = self.selected in (side, 0)
            observe = self.shadow or allowed
            saving = bool(crew.plan[k, 10] == 4)
            player = self.players[k]
            offer = player.step(frame, before, saving, elapsed) if observe else before
            changed = not np.array_equal(offer, before)
            if allowed and changed:
                if result is base:
                    result = base.copy()
                result[k] = offer
            if self.log:
                mode = -1
                consult = merit = used = early = postponed = repeated = 0.0
                if observe:
                    status = player.flags
                    lower = player.low
                    mode = lower.mode
                    consult = lower.consulted
                    merit = lower.score
                    used = lower.active is not None
                    early = lower.early
                    postponed = lower.fallback.pending.pending is not None
                    repeated = lower.read and bool(getattr(lower.fallback, "sent", False))
                else:
                    status = np.zeros(len(DRIVE), "f")
                actual = result[k]
                wire = host.legal(actual) != host.legal(before)
                row = (
                    self.n,
                    elapsed,
                    k,
                    side,
                    self.first,
                    self.selected,
                    allowed,
                    observe,
                    changed,
                    wire.any(),
                    saving,
                    k in crew.recovery.run,
                    consult,
                    mode,
                    merit,
                    used,
                    early,
                    postponed,
                    repeated,
                    status[3],
                    status[4],
                    status[8],
                )
                self.data.append((row, before.copy(), offer.copy(), actual != before, wire))
                self.moves.append(status.copy())
        self.n += 1
        return result
