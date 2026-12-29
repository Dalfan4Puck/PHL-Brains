"""Neural wrist motors for a skater in Puck. No game or training dependencies."""

from pathlib import Path

from examples.pulse import members, signature
from examples.release import _read

ROOT = Path(__file__).resolve().parent
REACH = "a5e68b04b62fb00cad3d17681ce44bf4a5eacfa79f521c856d2097673f2a66d2"
CONTACT = "1eb61169f70131a6de23fac2a59131687029f5286d1d6ae7502b7695b1ffdf20"


def weights(kind):
    if kind == "reach":
        digest, inputs, outputs, widths = REACH, 67, 220, (192, 224, 160, 192)
    elif kind == "contact":
        digest, inputs, outputs, widths = CONTACT, 105, 23, (192, 192, 244, 224, 192)
    else:
        raise ValueError("Unknown wrist model")
    schema = {}
    for i, w in enumerate(widths):
        schema.update(signature((inputs, w, w, w, outputs), prefix=f"{i}."))
    return members(_read(ROOT / f"{kind}.npz", digest, schema))
