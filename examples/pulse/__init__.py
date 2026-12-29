"""Pulse. Learn when to move a puck sideways and when to release it."""

from pathlib import Path
from examples.release import _read

ROOT = Path(__file__).resolve().parent
HANDLES = "bee693a09901eb3a0c69227cf08f962875ad179fff3763883e2cc366fafef384"
SWINGS = "81349a99c9e5eab7c7e5c6aa83477a6e86a4c9f9a126ed987a78adf3d0123a51"
TIMING = "042f6781577055f293ce8ee98a5a6478ef7e5f2fc0f6df8c0b05ad706fbb439d"
POWER = "e2ad954450abcb1f66cd7fbebe488d13f46b01be0a91d67218c498841f48db45"


def handles():
    return _read(
        ROOT / "handles.npz",
        HANDLES,
        {
            "obs": ("<f4", (2400, 160)),
            "game": ("<i4", (2400,)),
            "outcomes": ("<f4", (2400, 7, 22)),
        },
    )


def swings():
    return _read(
        ROOT / "swings.npz",
        SWINGS,
        {
            "obs": ("<f4", (8172, 160)),
            "arms": ("<f4", (8172, 13, 3)),
            "outcomes": ("<f4", (8172, 13)),
            "spin": ("<f4", (8172,)),
            "game": ("<i4", (8172,)),
            "drift": ("<f4", (8172, 3)),
            "group": ("<i4", (8172, 3)),
            "choice": ("<i4", (8172,)),
        },
    )


def signature(dimensions, batch=(), prefix=""):
    keys = {prefix + k: ("<f4", batch + (dimensions[0],)) for k in ("mu", "sd")}
    for i, (left, right) in enumerate(zip(dimensions, dimensions[1:])):
        keys[f"{prefix}{2 * i}.weight"] = ("<f4", batch + (right, left))
        keys[f"{prefix}{2 * i}.bias"] = ("<f4", batch + (right,))
    return keys


def timing():
    schema = {}
    for i in range(9):
        width = (96, 128, 144)[(803 + i) % 3]
        schema.update(signature((57, width, width, width, 154), prefix=f"{i}."))
    return members(_read(ROOT / "timing.npz", TIMING, schema))


def members(data):
    return [
        {k.split(".", 1)[1]: v for k, v in data.items() if k.startswith(f"{i}.")}
        for i in range(len(data) // 10)
    ]


def power():
    return _read(ROOT / "power.npz", POWER, signature((151, 192, 192, 192, 29), (6,)))
