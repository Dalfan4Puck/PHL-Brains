from __future__ import annotations

import phl_brains.ctu.roster.team.pressure as pressure


class Collective(pressure.Pressure):
    def predict(self):
        prediction = super().predict()
        if self.guide is not None:
            self.guide.help(prediction)
        return prediction
