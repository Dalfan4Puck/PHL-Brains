"""Reproduce the frozen skating coefficients. Only for auditing the rink."""

from phl_brains.challenge.data import HZ, clips
from phl_brains.challenge.motion import features, rotate, yaw_rate, boards
from .regression import fit


def rows():
    for clip in clips("train"):
        bodies = [f.players[clip.focus] for f in clip.frames()]
        for a, b, c in zip(bodies, bodies[1:], bodies[2:]):
            if a.fallen or b.fallen or c.fallen or boards(b.x, b.z)[0] < .8:
                continue
            r, f = rotate(b.fx, b.fz, (c.vx-b.vx)*HZ, (c.vz-b.vz)*HZ)
            if r*r+f*f > 22**2:
                continue
            x = features(b, yaw_rate(a, b), b.strafe, b.drive, b.sprint, b.pivot, b.brake)
            yield x, (r, f, yaw_rate(b, c))


if __name__ == "__main__":
    print(fit(rows(), 20.))
