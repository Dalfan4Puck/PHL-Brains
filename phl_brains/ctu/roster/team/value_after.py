from __future__ import annotations

import numpy as np

import phl_brains.ctu.roster.team.value_drive as drive

DELAY = 1


def prior(frame, scene, i, menu, shots, models, age=0.0):
    root, choices = drive.prospects(models, frame, scene, i, menu, age)
    n = 3 + len(choices) + len(shots)
    movements = np.zeros((n, 3, len(drive.FIELDS)), "f")
    movements[3 : 3 + len(choices)] = choices
    return (root, movements)
