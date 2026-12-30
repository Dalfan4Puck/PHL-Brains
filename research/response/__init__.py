"""Response. One practice skater with a predictive wrist, skating and shot controllers."""

from hashlib import sha256
from pathlib import Path

CHECKSUMS = {
    "movement1.npz": "42019f19f186661ffba91be54c18a226928cd67b14b196a4a9cf8f2fd5a329df",
    "grip1.npz": "7136036f1d4fbedb9141e0b5babd7304dff13764f3eaea4793b010326ac61f78",
    "desired1.npz": "c4d7903cb4f64b7cca2032eb9e48dc7a6eb4af30591cfc49801f7f8b92b41207",
    "pupil-b-brain.npz": "74ba4275d2f20f182eef5a447e64297e83aabb84bdcfe8ccca6bc20d01d16cb0",
}


RECOVERY = {"grip2.npz": "1c2f171b9138097ff42cc81a5658504c3383f3c5a0fa1895b59e3cc30636b8fe"}


JOINT = {"turn0.npz": "388e7b2c13f53992b485036672e567e5f2c6b5a20087d1bef46534e539dbc4d7"}


def verify(folder, recovery=False, joint=False):
    folder = Path(folder)
    files = CHECKSUMS | RECOVERY if recovery or joint else CHECKSUMS
    if joint:
        files = files | JOINT
    for name, expected in files.items():
        path = folder / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. See research/response/README.md")
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Wrong version of {name}")
    return folder


def skater(folder, style="teacher", seed=900, variant="full"):
    """One seat on one side, with the same underlying brain for all variants."""
    from research.brain import apprentice, player

    from .course import Cover
    from .finish import Finish
    from .hands import Guide

    if variant not in ("full", "carry", "pupil", "recovery", "joint", "wrist"):
        raise ValueError("Expected full, carry, recovery, joint, wrist or pupil")
    root = verify(folder, variant == "recovery", variant in ("joint", "wrist"))
    base = player.Player(
        root / "pupil-b-brain.npz",
        seed=seed,
        style=apprentice.style(style),
        numb=True,
        hide=True,
        heat=[0.3, 0.0, 0.0, 0.5],
    )
    if variant == "pupil":
        return base
    if variant in ("joint", "wrist"):
        from .together import Join

        return Finish(Join(Cover(base), root, coupled=variant == "joint"), root)
    if variant == "recovery":
        from .recovery import Gather

        return Finish(Gather(Cover(base), root), root)
    control = Guide(Cover(base), root)
    return Finish(control, root) if variant == "full" else control
