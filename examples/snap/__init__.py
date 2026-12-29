"""Snap. A research skater for the moving-release test. NumPy inference only."""

from pathlib import Path
from examples.release import _read
from examples.pulse import signature, members

ROOT = Path(__file__).resolve().parent
MODELS = {
    "load": (
        "38f2e50e36cf5133eb80b0c85b39fc2c5c0e8d15535742aefee2e0634310ac85",
        115,
        34,
        (224, 192, 256, 224, 192),
    ),
    "release": (
        "f9c38036cceb79b84fe140f7b6dcf09deb918118081b9c98bcef62ef10bf7dbc",
        460,
        52,
        (224, 192, 256, 224, 224, 192),
    ),
}


def weights(kind):
    digest, features, outputs, sizes = MODELS[kind]
    schema = {}
    for i, w in enumerate(sizes):
        schema.update(signature((features, w, w, w, outputs), prefix=f"{i}."))
    return members(_read(ROOT / (kind + ".npz"), digest, schema))
