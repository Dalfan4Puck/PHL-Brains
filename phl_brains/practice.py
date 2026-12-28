"""Synthetic observations to exercise policy branches without a game install."""
from .sensors import blank


def samples():
    start = blank()
    start.update({
        "remaining": 30., "speed": 5., "vf": 5., "stamina": .84, "hand": 1.,
        "attack_ahead": 1., "wall.distance": 9., "wall.right": 1.,
        "goal.ahead": 18., "goal.distance": 18., "puck.ahead": 4.5, "puck.distance": 4.5,
        "puck.height": .08, "stick.gap": 3., "puck.closing": 5., "pressure": 3.,
        "threat": 4., "mate_gap": 4., "base.drive": 1., "base.pitch": 42.,
        "base.yaw": 10.,
    })
    for name, updates in [
        ("loose puck", {}),
        ("low energy", {"stamina": .17, "base.sprint": 1.}),
        ("fast wall", {"wall.distance": 2., "wall.ahead": 1., "wall.right": 0.,
                       "wall.closing": 6., "base.sprint": 1.}),
        ("stuck", {"wall.distance": .5, "wall.closing": .3, "speed": .45, "vf": .12}),
        ("stick pressure", {"stick.gap": .15, "rival1.stick_right": .4, "puck.distance": 1.5,
                            "puck.ahead": 1.5, "threat": .73, "close_control": 1.}),
    ]:
        yield name, {**start, **updates}
