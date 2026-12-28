"""Versioned, public contract for one forward. No engine imports."""

FORMAT = "phl.skater.v1"
LIMIT = 65_536
MEMORY = 8
BUTTONS = ("sprint", "pivot", "brake")
CONTROLS = ("strafe", "drive", *BUTTONS, "roll", "pitch", "yaw")
# All relative vectors use the skater's physical right and forward axes.
PEOPLE = ("mate1", "mate2", "mate3", "rival1", "rival2", "rival3", "rival4",
          "goalie", "our_goalie")
PERSON = ("right", "ahead", "distance", "speed", "vr", "vf", "stick_right",
          "stick_ahead", "stick_gap", "puck_gap", "fallen", "forward")
FIELDS = (
    "time", "remaining", "speed", "vr", "vf", "stamina", "sprinting", "sliding",
    "stopping", "fallen", "hand", "x", "z", "attack_right", "attack_ahead",
    "puck.right", "puck.ahead", "puck.distance", "puck.height", "puck.vr",
    "puck.vf", "puck.rise", "puck.speed", "puck.closing", "stick.right",
    "stick.ahead", "stick.height", "stick.vr", "stick.vf", "stick.gap",
    "goal.right", "goal.ahead", "goal.distance", "own_goal.right", "own_goal.ahead",
    "own_goal.distance", "wall.distance", "wall.right", "wall.ahead", "wall.closing",
    "close_control", "pressure", "threat", "mate_gap",
    *(f"{p}.{key}" for p in PEOPLE for key in PERSON),
    *("base." + name for name in CONTROLS),
)


def blank():
    """An empty observation for local tests. Use a scenario for a realistic situation."""
    return dict.fromkeys(FIELDS, 0.0)
