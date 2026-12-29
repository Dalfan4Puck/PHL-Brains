"""Known entry names are resolved by brain digest, independent of working directory."""

from pathlib import Path

from phl_brains.ctu.cli import entry

ROOT = Path(__file__).resolve().parent.parent
ROSTER = {
    "Edge": "edge",
    "Rush": "rush",
    "House": "house",
    "Stride": "examples/stride.brain.json",
    "Glide": "examples/glide.brain.json",
    "Gather": "examples/gather.brain.json",
    "Route": "examples/route.brain.json",
    "Bend": "examples/bend.brain.json",
    "Tempo": "examples/tempo.brain.json",
    "Advance": "examples/advance.brain.json",
    "Patient": "examples/patient.brain.json",
    "Gather Lines": "examples/gather-lines.brain.json",
    "Cradle": "examples/cradle.brain.json",
    "Cradle Lines": "examples/cradle-lines.brain.json",
}


def digest_of(player):
    return entry(str(ROOT / player) if player.endswith(".json") else player).digest


def labels():
    names = {digest_of(player): name for name, player in ROSTER.items()}
    # Experimental player in examples.release.duels, outside the v1 entry format.
    names["2c3297905b6df697062c0b331f1c186a3a8d4c45054b89e8fdfe44162c868681"] = "Film"
    return names
