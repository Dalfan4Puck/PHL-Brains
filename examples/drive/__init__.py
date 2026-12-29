"""A forward who can prepare for a shot on the move. Practice only."""

from pathlib import Path
from examples.release import _read
from examples.pulse import signature, members

ROOT = Path(__file__).resolve().parent
# SHA-256, inputs, outputs and hidden widths per member
MODELS = {
    "strike": (
        "beca8cedb7e54774de756a32a7896fbaa0bfad2ec0be50b46bf25ced2025d8fb",
        388,
        32,
        (192, 256, 224, 192, 192, 256),
    ),
    "draw": (
        "7e3bf8e1c6342cbabd5135da26660bf20b64d3f9fb819cbd3269d7053a7e398e",
        67,
        400,
        (224, 256, 192, 224, 256),
    ),
}


def weights(kind):
    digest, features, outputs, sizes = MODELS[kind]
    schema = {}
    for i, w in enumerate(sizes):
        schema.update(signature((features, w, w, w, outputs), prefix=f"{i}."))
    return members(_read(ROOT / (kind + ".npz"), digest, schema))
