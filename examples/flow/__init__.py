"""Flow. Learn when to turn and how far to take the blade around the puck."""

from pathlib import Path
from examples.release import _read
from examples.pulse import signature

ROOT = Path(__file__).resolve().parent
# File digest, input features, output features, hidden layer width per network.
MODELS = {
    "wrist": [
        "8371bb824d11ac59f0f8af7222acf61a03be11e8d3a2f25567d4581ef344e99e",
        86,
        984,
        [192, 224, 256, 208, 192],
    ],
    "control": [
        "843b6a5f5f3d40d47c2c7409eda7a6f756a7342ab07eebc7aeef29f70e0d5b87",
        105,
        30,
        [192, 224, 176, 192, 208],
    ],
    "carry": ["dd9cf43f7e2be21d036ee293dee3ace228bfb0acd78892dcd671fd730885044b", 106, 20, [192, 192, 224]],
    "paths": ["b5971da8ef6d88697e24c74c927b12714496f204bd85e848973a88589ce4be24", 56, 84, [132]],
    "skate": ["7d73199f8d2956e1cc8b8e5bdf1b8f0ef664f22d194d32145a39480e8c2312a7", 58, 7, [128]],
}


def schema(name):
    _, d, m, widths = MODELS[name]
    fields = {}
    for i, w in enumerate(widths):
        short = name in ("paths", "skate")
        dims = (d, w, w, m) if short else (d, w, w, w, m)
        fields.update(signature(dims, prefix="" if name == "paths" else f"{i}."))
    if name == "paths":
        fields["menu"] = ("<f4", (84, 32, 5))
    if name == "skate":
        fields["0.scale"] = ("<f4", (7,))
    return fields


def weights(name):
    digest, _, _, widths = MODELS[name]
    data = _read(ROOT / (name + ".npz"), digest, schema(name))
    if name == "paths":
        return data
    return [
        {k.split(".", 1)[1]: v for k, v in data.items() if k.startswith(f"{i}.")} for i in range(len(widths))
    ]
