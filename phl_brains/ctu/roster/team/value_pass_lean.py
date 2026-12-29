from __future__ import annotations

import numpy as np

import phl_brains.ctu.roster.team.game as game
import phl_brains.ctu.roster.team.runner as runner


class Handle(runner.Handle):
    def reset(self):
        self._unread = []
        self._flushes = 0
        self._deferred = 0
        self._switches = 0
        super().reset()

    def command(self, i, f, b):
        actor = self.actor
        if i != self.last:
            self._unread.clear()
            self._switches += 1
            return super().command(i, f, b)
        queue = actor.body.queue
        if not queue and (not self._unread):
            return super().command(i, f, b)
        self._unread.append((f[-1].copy(), b[-1][i].copy(), np.delete(b[-1 - game.DELAY], i, axis=0)))
        if queue:
            self._deferred += 1
        else:
            if len(self._unread) > 4:
                raise ValueError("The handling interval is longer than a packet")
            actor.observe_many(*(np.stack(rows) for rows in zip(*self._unread)))
            self._unread.clear()
            self._flushes += 1
        result = actor.decide()
        if len(actor.decisions) > 60:
            del actor.decisions[:-60]
        return result
