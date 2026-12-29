"""Three numeric CTU calibration tables. No PyTorch, game or network needed to read them."""

import hashlib
from pathlib import Path

FREE, CONTACT, HOLDS = "free", "contact", "holds"
RANDOM, SWEEP, RECEPTION, HOUSE, STILL, GUIDED = range(6)
STYLES = ("random", "sweep", "reception", "house", "still", "guided")
ACTIVE = 36
# Rigid-body values and velocities use the rink frame, not skater-local axes.
HEADER = """episode check style hand tick decision substep steps tail
strafe drive sprint pivot brake roll pitch yaw
body_x body_y body_z body_qx body_qy body_qz body_qw body_vx body_vy body_vz body_wx body_wy body_wz
stamina sprinting sliding stopping fallen
stick_x stick_y stick_z stick_qx stick_qy stick_qz stick_qw stick_vx stick_vy stick_vz stick_wx stick_wy stick_wz
actual_roll actual_pitch actual_yaw
blade_x blade_y blade_z blade_vx blade_vy blade_vz
puck_x puck_y puck_z puck_vx puck_vy puck_vz puck_qx puck_qy puck_qz puck_qw puck_wx puck_wy puck_wz
touch impulse back fore body_hit enter exit""".split()
COL = {v: i for i, v in enumerate(HEADER)}


TABLES = {
    "holds": (29422, "9c6e5188495656b4968ad4bc3ae4804863e26a9af53a52b75518121a8be14e4b"),
    "contact": (79571, "907f4e736df668433c9d63557313c84ae7f27eccb30f3d083ca71b445cc79d34"),
    "free": (38720, "2d0488a9d65afb97de9d1b15307a6ed8a1aaf4e55fb519ae6aaaafdb3eea277f"),
}


def load(kind, folder=None):
    """Use a new folder for your own generated data. Hash-check the public rows."""
    import numpy as np

    if kind not in TABLES:
        raise ValueError("Expected free, contact or holds")
    directory = Path(folder) if folder else Path(__file__).parent
    with np.load(directory / (kind + ".npz"), allow_pickle=False) as file:
        if file.files != ["rows"]:
            raise ValueError("Expected one numeric matrix")
        data = file["rows"]
    if (
        data.dtype != np.dtype("<f4")
        or data.ndim != 2
        or data.shape[1] != len(HEADER)
        or not len(data)
        or not np.isfinite(data).all()
    ):
        raise ValueError("Bad table")
    if folder is None:
        expected, digest = TABLES[kind]
        if len(data) != expected or hashlib.sha256(data.tobytes()).hexdigest() != digest:
            raise ValueError("Rows differ from released calibration")
    return data
