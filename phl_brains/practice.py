"""Five moments from a 5v5 shift, to try policy branches without a game install."""
from math import hypot

from .challenge.data import Puck, Skater
from .challenge.observe import observe

STILL = Skater(*[0.] * len(Skater._fields))
# Rink positions in metres. Three mates and our goalie, then three rivals and theirs.
MATES = (8, 25), (-10, 8), (8, -2), (0, -39)
RIVALS = (1, 30), (-6, 18), (10, 6), (0, 39)


def player(x, z, puck):
    """Face the far goal and reach 1.5 m toward the puck."""
    reach = 1.5 / hypot(puck.x - x, puck.z - z)
    return STILL._replace(x=x, z=z, fz=1., bx=x + reach*(puck.x - x), by=puck.y,
                          bz=z + reach*(puck.z - z))


def samples():
    """Place the skater, puck and nearest rival. The drill's observe() fills in all other fields."""
    for name, (x, z), (vx, vz), stamina, (right, ahead), (side, front), sprint in (
        ("loose puck", (13.5, 22), (0, 5), .84, (0, 4.5), (-3, 0), 0.),
        ("low energy", (13.5, 22), (0, 5), .17, (0, 4.5), (-3, 0), 1.),
        ("fast wall", (6, 44.5), (0, 5), .84, (3, 1.5), (-3, 0), 1.),
        ("stuck", (22, 22), (.3, .12), .84, (0, 4.5), (-3, 0), 0.),
        ("stick pressure", (13.5, 22), (0, 5), .84, (0, 1.65), (1.2, 3.5), 0.),
    ):
        puck = Puck(x + right, .08, z + ahead, 0., 0., 0.)
        players = [player(*spot, puck) for spot in ((x, z), *MATES, (x + side, z + front), *RIVALS)]
        me = players[0]._replace(vx=vx, vz=vz, stamina=stamina)
        view = observe(me, players, puck, 0, 1, {0, 1, 5, 6}, 0, 900)
        yield name, {**view, "base.strafe": 0., "base.drive": 1., "base.sprint": sprint,
                     "base.pitch": 42., "base.yaw": 10.}
